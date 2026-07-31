from dataclasses import dataclass, field
from typing import Any

import pytest

from conftest import FakeMessage, FakeUsage
from fanout.batch import chunked, run_batch
from fanout.errors import FanoutError, InputError
from fanout.records import Record, ResultLog, read_results
from fanout.request import RequestSpec

SPEC = RequestSpec(system="shared prefix", max_tokens=512, fallbacks=True)


def make_records(n: int) -> list[Record]:
    return [Record(id=f"rec-{i}", index=i, data={"text": f"item {i}"}) for i in range(n)]


def render(record: Record) -> str:
    return record.data["text"]


@dataclass
class FakeResult:
    type: str
    message: Any = None
    error: Any = None


@dataclass
class FakeEntry:
    custom_id: str
    result: FakeResult


@dataclass
class FakeBatch:
    id: str
    processing_status: str


@dataclass
class FakeBatches:
    """Minimal stand-in for client.messages.batches."""

    submitted: list[list[dict]] = field(default_factory=list)
    polls_before_end: int = 1
    outcome: Any = None
    _polls: int = 0

    def create(self, requests):
        self.submitted.append(list(requests))
        self._polls = 0
        return FakeBatch(id=f"batch-{len(self.submitted)}", processing_status="in_progress")

    def retrieve(self, batch_id):
        self._polls += 1
        status = "ended" if self._polls >= self.polls_before_end else "in_progress"
        return FakeBatch(id=batch_id, processing_status=status)

    def results(self, batch_id):
        requests = self.submitted[int(batch_id.split("-")[1]) - 1]
        for request in requests:
            yield self._entry(request["custom_id"])

    def _entry(self, custom_id: str) -> FakeEntry:
        if self.outcome is not None:
            return self.outcome(custom_id)
        return FakeEntry(
            custom_id,
            FakeResult("succeeded", message=FakeMessage.text(f"answer for {custom_id}",
                                                             usage=FakeUsage(input_tokens=20, output_tokens=5))),
        )


@dataclass
class FakeClient:
    messages: Any


def client_with(batches: FakeBatches) -> FakeClient:
    return FakeClient(messages=type("M", (), {"batches": batches})())


def test_chunking_splits_and_clamps():
    assert [len(c) for c in chunked(list(range(25)), 10)] == [10, 10, 5]
    assert len(chunked(list(range(5)), 0)) == 5  # size 0 clamps to 1


def test_every_record_is_submitted_and_recorded(tmp_path):
    batches = FakeBatches()
    out = tmp_path / "out.jsonl"
    with ResultLog(out) as log:
        stats = run_batch(
            make_records(3), SPEC, client_with(batches), log, render=render, sleep=lambda d: None
        )
    assert stats.succeeded == 3
    assert sorted(row["id"] for row in read_results(out)) == ["rec-0", "rec-1", "rec-2"]


def test_results_are_matched_by_custom_id_not_position(tmp_path):
    # The Batch API returns results in arbitrary order.
    batches = FakeBatches()
    original_results = batches.results
    batches.results = lambda batch_id: list(original_results(batch_id))[::-1]

    with ResultLog(tmp_path / "out.jsonl") as log:
        run_batch(
            make_records(3), SPEC, client_with(batches), log, render=render, sleep=lambda d: None
        )
    rows = {row["id"]: row["output"] for row in read_results(tmp_path / "out.jsonl")}
    assert rows["rec-0"] == "answer for item-0"
    assert rows["rec-2"] == "answer for item-2"


def test_batch_requests_never_carry_the_fallbacks_parameter(tmp_path):
    # The Batch API rejects it, so the spec is forced into batch mode.
    batches = FakeBatches()
    with ResultLog(tmp_path / "out.jsonl") as log:
        run_batch(make_records(2), SPEC, client_with(batches), log, render=render, sleep=lambda d: None)
    for request in batches.submitted[0]:
        assert "fallbacks" not in request["params"]
        assert "betas" not in request["params"]


def test_batch_requests_keep_the_cached_prefix(tmp_path):
    batches = FakeBatches()
    with ResultLog(tmp_path / "out.jsonl") as log:
        run_batch(make_records(2), SPEC, client_with(batches), log, render=render, sleep=lambda d: None)
    system = batches.submitted[0][0]["params"]["system"]
    assert system[0]["cache_control"] == {"type": "ephemeral"}


def test_batch_cost_is_halved(tmp_path):
    batches = FakeBatches()
    out = tmp_path / "out.jsonl"
    with ResultLog(out) as log:
        run_batch(make_records(1), SPEC, client_with(batches), log, render=render, sleep=lambda d: None)

    from fanout.models import Usage, estimate_cost

    row = read_results(out)[0]
    usage = Usage.from_sdk(row["usage"])
    assert row["cost_usd"] == pytest.approx(
        estimate_cost(usage, "claude-opus-5", batch=True)
    )


def test_polling_continues_until_the_batch_ends(tmp_path):
    batches = FakeBatches(polls_before_end=4)
    slept: list[float] = []
    with ResultLog(tmp_path / "out.jsonl") as log:
        run_batch(
            make_records(1), SPEC, client_with(batches), log, render=render,
            poll_interval=5.0, sleep=slept.append,
        )
    assert slept == [5.0, 5.0, 5.0]


def test_a_batch_that_never_ends_raises_rather_than_hanging(tmp_path):
    batches = FakeBatches(polls_before_end=10_000)
    clock = iter([0.0] + [i * 100.0 for i in range(1, 100)])
    with ResultLog(tmp_path / "out.jsonl") as log:
        with pytest.raises(FanoutError, match="did not finish"):
            run_batch(
                make_records(1), SPEC, client_with(batches), log, render=render,
                max_wait_s=50, sleep=lambda d: None, now=lambda: next(clock),
            )


def test_errored_entries_become_failed_rows(tmp_path):
    batches = FakeBatches(
        outcome=lambda cid: FakeEntry(
            cid, FakeResult("errored", error=type("E", (), {"message": "bad request", "type": "invalid_request"})())
        )
    )
    out = tmp_path / "out.jsonl"
    with ResultLog(out) as log:
        stats = run_batch(
            make_records(2), SPEC, client_with(batches), log, render=render, sleep=lambda d: None
        )
    assert stats.failed == 2
    assert read_results(out)[0]["error"] == "errored"


def test_render_failures_are_recorded_and_not_submitted(tmp_path):
    def bad_render(record):
        if record.index == 1:
            raise InputError("missing field")
        return record.data["text"]

    batches = FakeBatches()
    out = tmp_path / "out.jsonl"
    with ResultLog(out) as log:
        stats = run_batch(
            make_records(3), SPEC, client_with(batches), log, render=bad_render, sleep=lambda d: None
        )
    assert stats.failed == 1 and stats.succeeded == 2
    assert len(batches.submitted[0]) == 2


def test_large_input_is_split_across_batches(tmp_path):
    batches = FakeBatches()
    with ResultLog(tmp_path / "out.jsonl") as log:
        stats = run_batch(
            make_records(25), SPEC, client_with(batches), log, render=render,
            chunk_size=10, sleep=lambda d: None,
        )
    assert [len(chunk) for chunk in batches.submitted] == [10, 10, 5]
    assert stats.succeeded == 25


def test_empty_input_submits_nothing(tmp_path):
    batches = FakeBatches()
    with ResultLog(tmp_path / "out.jsonl") as log:
        stats = run_batch([], SPEC, client_with(batches), log, render=render, sleep=lambda d: None)
    assert stats.total == 0 and batches.submitted == []
