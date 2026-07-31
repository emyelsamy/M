import asyncio

import anthropic
import httpx
import pytest

from conftest import FakeMessage, FakeStopDetails, FakeTransport, FakeUsage
from fanout.records import Record, ResultLog, read_results
from fanout.request import RequestSpec
from fanout.runner import RunStats, error_row, parse_response, run_records
from fanout.errors import ConfigError
from fanout.transport import (
    TransportFailure,
    backoff_delay,
    call_with_retry,
    is_fatal,
    is_retryable,
    retry_after_seconds,
)

SPEC = RequestSpec(system="shared prefix", max_tokens=1024, fallbacks=False)


def make_records(n: int) -> list[Record]:
    return [Record(id=str(i), index=i, data={"text": f"item {i}"}) for i in range(n)]


def render(record: Record) -> str:
    return record.data["text"]


# --- response parsing -----------------------------------------------------


def test_successful_response_becomes_an_ok_row():
    message = FakeMessage.text("hello", usage=FakeUsage(input_tokens=10, output_tokens=2))
    row = parse_response(message, record_id="a", spec=SPEC, attempts=1, latency_ms=5)
    assert row["ok"] is True
    assert row["output"] == "hello"
    assert row["usage"]["input_tokens"] == 10
    assert row["cost_usd"] > 0


def test_multiple_text_blocks_are_concatenated():
    message = FakeMessage.text("a")
    message.content.append(type(message.content[0])("text", "b"))
    row = parse_response(message, record_id="a", spec=SPEC, attempts=1, latency_ms=0)
    assert row["output"] == "ab"


def test_non_text_blocks_are_skipped():
    message = FakeMessage.text("answer")
    message.content.insert(0, type(message.content[0])("thinking", ""))
    row = parse_response(message, record_id="a", spec=SPEC, attempts=1, latency_ms=0)
    assert row["output"] == "answer"


def test_refusal_is_a_failure_and_never_reads_content():
    # A refusal is HTTP 200 with empty content; treating it as success would
    # write an empty answer into the results file as though it were real.
    message = FakeMessage(
        content=[], stop_reason="refusal", stop_details=FakeStopDetails(category="cyber")
    )
    row = parse_response(message, record_id="a", spec=SPEC, attempts=1, latency_ms=0)
    assert row["ok"] is False
    assert row["error"] == "refusal"
    assert row["error_detail"] == "cyber"


def test_truncated_output_is_a_failure_but_keeps_the_partial_text():
    message = FakeMessage.text("half an ans", stop_reason="max_tokens")
    row = parse_response(message, record_id="a", spec=SPEC, attempts=1, latency_ms=0)
    assert row["ok"] is False
    assert row["error"] == "max_tokens"
    assert row["output"] == "half an ans"


def test_structured_output_is_parsed_into_json():
    spec = RequestSpec(system="s", json_schema={"type": "object"}, fallbacks=False)
    message = FakeMessage.text('{"label": "spam"}')
    row = parse_response(message, record_id="a", spec=spec, attempts=1, latency_ms=0)
    assert row["ok"] is True
    assert row["output"] == {"label": "spam"}


def test_unparseable_structured_output_fails_and_keeps_the_raw_text():
    spec = RequestSpec(system="s", json_schema={"type": "object"}, fallbacks=False)
    row = parse_response(
        FakeMessage.text("not json"), record_id="a", spec=spec, attempts=1, latency_ms=0
    )
    assert row["ok"] is False
    assert row["error"] == "json_decode"
    assert row["output"] == "not json"


def test_row_records_the_model_that_actually_served_the_request():
    # With fallbacks enabled this can differ from the requested model.
    message = FakeMessage.text("ok", model="claude-opus-4-8")
    row = parse_response(message, record_id="a", spec=SPEC, attempts=1, latency_ms=0)
    assert row["model"] == "claude-opus-4-8"


# --- retry policy ---------------------------------------------------------


_STATUS_CLASSES = {
    400: anthropic.BadRequestError,
    401: anthropic.AuthenticationError,
    403: anthropic.PermissionDeniedError,
    404: anthropic.NotFoundError,
    429: anthropic.RateLimitError,
    500: anthropic.InternalServerError,
}


def _status_error(status: int) -> anthropic.APIStatusError:
    """Build the same exception subclass the SDK would raise for this status."""
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(status, request=request, json={"error": {}})
    cls = _STATUS_CLASSES.get(status, anthropic.APIStatusError)
    return cls("boom", response=response, body=None)


def test_transient_failures_are_retryable():
    assert is_retryable(_status_error(500)) is True
    assert is_retryable(_status_error(429)) is True
    assert is_retryable(_status_error(529)) is True


def test_client_errors_are_not_retryable():
    # Retrying a 400 just multiplies the same failure across every record.
    assert is_retryable(_status_error(400)) is False
    assert is_retryable(_status_error(401)) is False
    assert is_retryable(ValueError("nope")) is False


def test_connection_errors_are_retryable():
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    assert is_retryable(anthropic.APIConnectionError(request=request)) is True


def test_retry_after_header_is_honoured():
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(429, request=request, headers={"retry-after": "7"}, json={})
    exc = anthropic.RateLimitError("slow down", response=response, body=None)
    assert retry_after_seconds(exc) == 7.0


def test_backoff_grows_and_is_bounded():
    assert all(0 <= backoff_delay(0) <= 1.0 for _ in range(20))
    assert all(0 <= backoff_delay(10, cap=30.0) <= 30.0 for _ in range(20))


async def test_call_with_retry_recovers_from_a_transient_failure():
    attempts = {"n": 0}

    def responder(params, index):
        attempts["n"] += 1
        if attempts["n"] < 3:
            return _status_error(500)
        return FakeMessage.text("finally")

    transport = FakeTransport(responder)
    slept: list[float] = []

    response, count = await call_with_retry(
        transport, {"max_tokens": 1}, max_retries=5, sleep=lambda d: slept.append(d) or asyncio.sleep(0)
    )
    assert response.content[0].text == "finally"
    assert count == 3
    assert len(slept) == 2


async def test_call_with_retry_gives_up_after_max_retries():
    transport = FakeTransport(lambda params, index: _status_error(500))
    with pytest.raises(TransportFailure) as excinfo:
        await call_with_retry(
            transport, {"max_tokens": 1}, max_retries=2, sleep=lambda d: asyncio.sleep(0)
        )
    assert len(transport.calls) == 3
    assert excinfo.value.attempts == 3
    assert isinstance(excinfo.value.cause, anthropic.APIStatusError)


async def test_call_with_retry_does_not_retry_client_errors():
    transport = FakeTransport(lambda params, index: _status_error(400))
    with pytest.raises(TransportFailure) as excinfo:
        await call_with_retry(
            transport, {"max_tokens": 1}, max_retries=5, sleep=lambda d: asyncio.sleep(0)
        )
    assert len(transport.calls) == 1
    # Attempts must reflect what actually happened, not the configured ceiling.
    assert excinfo.value.attempts == 1


# --- fan-out --------------------------------------------------------------


async def test_every_record_produces_exactly_one_row(tmp_path):
    out = tmp_path / "out.jsonl"
    transport = FakeTransport()
    with ResultLog(out) as log:
        stats = await run_records(
            make_records(5), SPEC, transport, log, render=render, concurrency=3
        )
    rows = read_results(out)
    assert stats.succeeded == 5 and stats.failed == 0
    assert sorted(row["id"] for row in rows) == ["0", "1", "2", "3", "4"]


async def test_concurrency_limit_is_respected(tmp_path):
    transport = FakeTransport()
    with ResultLog(tmp_path / "out.jsonl") as log:
        await run_records(
            make_records(20), SPEC, transport, log, render=render, concurrency=4, prewarm=False
        )
    assert transport.max_in_flight <= 4


async def test_cache_is_prewarmed_once_before_the_fan_out(tmp_path):
    # Without this, every concurrent worker races against a cold cache and each
    # one pays the full uncached prefix.
    transport = FakeTransport()
    with ResultLog(tmp_path / "out.jsonl") as log:
        await run_records(make_records(6), SPEC, transport, log, render=render, concurrency=6)
    assert len(transport.prewarm_calls) == 1
    assert len(transport.create_calls) == 6
    assert transport.calls[0]["max_tokens"] == 0


async def test_only_fanout_retries_so_attempts_are_truthful(monkeypatch):
    # Two retry layers multiply instead of capping: an SDK default of 2 under
    # --max-retries 3 is up to 12 attempts, and the SDK's are invisible to the
    # `attempts` field. Assert the SDK layer is off.
    from fanout.transport import AnthropicTransport

    captured: dict = {}

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(anthropic, "AsyncAnthropic", FakeAsyncClient)
    AnthropicTransport()
    assert captured["max_retries"] == 0


async def test_prewarm_cost_is_tracked_not_swallowed(tmp_path):
    # The pre-warm writes the prefix to cache and is billed for it, but produces
    # no result row — so it has to be accounted for separately.
    def responder(params, index):
        if params.get("max_tokens") == 0:
            return FakeMessage(content=[], usage=FakeUsage(cache_creation_input_tokens=5000))
        return FakeMessage.text("ok")

    with ResultLog(tmp_path / "out.jsonl") as log:
        stats = await run_records(
            make_records(2), SPEC, FakeTransport(responder), log, render=render
        )
    assert stats.prewarm_usage is not None
    assert stats.prewarm_usage.cache_creation_input_tokens == 5000
    assert stats.prewarm_cost_usd is not None and stats.prewarm_cost_usd > 0


async def test_no_prewarm_cost_when_prewarm_is_skipped(tmp_path):
    with ResultLog(tmp_path / "out.jsonl") as log:
        stats = await run_records(
            make_records(1), SPEC, FakeTransport(), log, render=render, prewarm=False
        )
    assert stats.prewarm_usage is None


async def test_prewarm_can_be_disabled(tmp_path):
    transport = FakeTransport()
    with ResultLog(tmp_path / "out.jsonl") as log:
        await run_records(make_records(2), SPEC, transport, log, render=render, prewarm=False)
    assert transport.prewarm_calls == []


async def test_a_failing_prewarm_does_not_abort_the_run(tmp_path):
    def responder(params, index):
        if params.get("max_tokens") == 0:
            return _status_error(400)
        return FakeMessage.text("ok")

    transport = FakeTransport(responder)
    with ResultLog(tmp_path / "out.jsonl") as log:
        stats = await run_records(make_records(3), SPEC, transport, log, render=render)
    assert stats.succeeded == 3
    assert any("pre-warm" in w for w in stats.warnings)


async def test_one_failing_record_does_not_sink_the_others(tmp_path):
    out = tmp_path / "out.jsonl"

    def responder(params, index):
        if params["messages"][0]["content"] == "item 1":
            return _status_error(400)
        return FakeMessage.text("ok")

    with ResultLog(out) as log:
        stats = await run_records(
            make_records(4), SPEC, FakeTransport(responder), log, render=render, prewarm=False
        )
    assert stats.succeeded == 3 and stats.failed == 1
    failed = [row for row in read_results(out) if not row["ok"]]
    assert failed[0]["id"] == "1"


async def test_render_failures_are_recorded_without_an_api_call(tmp_path):
    from fanout.errors import InputError

    def bad_render(record):
        raise InputError("record is missing template field(s): text")

    transport = FakeTransport()
    with ResultLog(tmp_path / "out.jsonl") as log:
        stats = await run_records(
            make_records(3), SPEC, transport, log, render=bad_render, prewarm=False
        )
    assert stats.failed == 3
    assert transport.create_calls == []


async def test_results_are_written_as_they_complete(tmp_path):
    # This is the property that makes an interrupted run resumable.
    out = tmp_path / "out.jsonl"
    seen: list[int] = []

    def progress(stats: RunStats) -> None:
        seen.append(len(read_results(out)))

    with ResultLog(out) as log:
        await run_records(
            make_records(4), SPEC, FakeTransport(), log, render=render, concurrency=1,
            prewarm=False, progress=progress,
        )
    assert seen == [1, 2, 3, 4]


async def test_stats_aggregate_usage_and_cost(tmp_path):
    def responder(params, index):
        return FakeMessage.text(
            "ok", usage=FakeUsage(input_tokens=100, output_tokens=50, cache_read_input_tokens=1000)
        )

    with ResultLog(tmp_path / "out.jsonl") as log:
        stats = await run_records(
            make_records(3), SPEC, FakeTransport(responder), log, render=render, prewarm=False
        )
    assert stats.usage.input_tokens == 300
    assert stats.usage.cache_read_input_tokens == 3000
    assert stats.cost_known and stats.cost_usd > 0


async def test_empty_input_is_a_no_op(tmp_path):
    transport = FakeTransport()
    with ResultLog(tmp_path / "out.jsonl") as log:
        stats = await run_records([], SPEC, transport, log, render=render)
    assert stats.total == 0
    assert transport.calls == []


async def test_failed_row_records_the_attempts_actually_made(tmp_path):
    out = tmp_path / "out.jsonl"
    with ResultLog(out) as log:
        await run_records(
            make_records(1), SPEC, FakeTransport(lambda p, i: _status_error(400)), log,
            render=render, max_retries=5, prewarm=False,
        )
    # A 400 is not retried, so this must say 1 — not the configured ceiling.
    assert read_results(out)[0]["attempts"] == 1


# --- fatal errors ---------------------------------------------------------


def test_auth_and_model_errors_are_fatal():
    assert is_fatal(_status_error(401)) is True
    assert is_fatal(_status_error(403)) is True
    assert is_fatal(_status_error(404)) is True
    assert is_fatal(TypeError("Could not resolve authentication method.")) is True


def test_a_generic_status_error_is_classified_by_its_status_code():
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(401, request=request, json={"error": {}})
    generic = anthropic.APIStatusError("boom", response=response, body=None)
    assert is_fatal(generic) is True


def test_ordinary_failures_are_not_fatal():
    assert is_fatal(_status_error(400)) is False
    assert is_fatal(_status_error(500)) is False
    assert is_fatal(TypeError("unrelated")) is False


async def test_a_bad_credential_stops_the_run_instead_of_failing_every_record(tmp_path):
    # Grinding through 10k records to write 10k identical auth failures is the
    # behaviour this guards against.
    transport = FakeTransport(lambda params, index: _status_error(401))
    out = tmp_path / "out.jsonl"
    with ResultLog(out) as log:
        with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
            await run_records(
                make_records(200), SPEC, transport, log,
                render=render, concurrency=4, prewarm=False,
            )
    assert len(transport.create_calls) < 200
    assert read_results(out) == []


async def test_a_fatal_prewarm_failure_aborts_before_any_record(tmp_path):
    transport = FakeTransport(lambda params, index: _status_error(401))
    with ResultLog(tmp_path / "out.jsonl") as log:
        with pytest.raises(ConfigError):
            await run_records(make_records(50), SPEC, transport, log, render=render)
    assert transport.create_calls == []


async def test_rows_completed_before_a_fatal_error_are_kept(tmp_path):
    # Aborting must not throw away work already paid for; a rerun resumes from it.
    def responder(params, index):
        if index == 0:
            return FakeMessage.text("ok")
        return _status_error(401)

    out = tmp_path / "out.jsonl"
    with ResultLog(out) as log:
        with pytest.raises(ConfigError):
            await run_records(
                make_records(20), SPEC, FakeTransport(responder), log,
                render=render, concurrency=1, prewarm=False,
            )
    assert [row["id"] for row in read_results(out)] == ["0"]


def test_error_row_has_the_shape_the_summary_expects():
    row = error_row("a", "Boom", "detail")
    assert row["ok"] is False
    assert row["usage"]["input_tokens"] == 0
    assert row["cost_usd"] == 0.0
