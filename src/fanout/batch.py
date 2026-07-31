"""Batch API path: half price, asynchronous, no per-item latency guarantee.

This path is synchronous by design — a batch run is submit / poll / collect,
with no per-request concurrency to manage, so an event loop would add nothing.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Sequence

from .errors import FanoutError
from .records import Record, ResultLog
from .request import RequestSpec, build_params
from .runner import Renderer, RunStats, error_row, parse_response

# The API accepts up to 100k requests per batch; chunking below that keeps a
# single failure from stranding an entire large run.
DEFAULT_CHUNK_SIZE = 20_000
MAX_CHUNK_SIZE = 100_000


def _custom_id(index: int) -> str:
    """Batch custom_ids have a restricted charset, so use the input position.

    The caller maps back to the real record id; results arrive in arbitrary
    order and are matched by this key, never by position.
    """
    return f"item-{index}"


def chunked(items: Sequence[Any], size: int) -> list[Sequence[Any]]:
    size = max(1, min(size, MAX_CHUNK_SIZE))
    return [items[i : i + size] for i in range(0, len(items), size)]


def run_batch(
    records: Sequence[Record],
    spec: RequestSpec,
    client: Any,
    log: ResultLog,
    *,
    render: Renderer,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    poll_interval: float = 30.0,
    max_wait_s: float = 24 * 3600,
    progress: Callable[[RunStats], None] | None = None,
    on_status: Callable[[str, Any], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.monotonic,
) -> RunStats:
    """Submit records to the Batch API in chunks and collect results."""
    batch_spec = RequestSpec(**{**spec.__dict__, "batch": True})
    stats = RunStats(total=len(records))
    if not records:
        return stats

    for chunk in chunked(records, chunk_size):
        requests: list[dict[str, Any]] = []
        id_by_custom: dict[str, str] = {}

        for record in chunk:
            custom_id = _custom_id(record.index)
            id_by_custom[custom_id] = record.id
            try:
                user_content = render(record)
            except FanoutError as exc:
                row = error_row(record.id, "render", str(exc))
                log.append(row)
                stats.record(row)
                if progress is not None:
                    progress(stats)
                continue
            requests.append(
                {"custom_id": custom_id, "params": build_params(batch_spec, user_content)}
            )

        if not requests:
            continue

        batch = client.messages.batches.create(requests=requests)
        if on_status is not None:
            on_status("submitted", batch)

        deadline = now() + max_wait_s
        while True:
            batch = client.messages.batches.retrieve(batch.id)
            if getattr(batch, "processing_status", None) == "ended":
                break
            if now() >= deadline:
                raise FanoutError(
                    f"batch {batch.id} did not finish within {max_wait_s:.0f}s; "
                    f"retrieve it later with the same --out file to resume"
                )
            if on_status is not None:
                on_status("polling", batch)
            sleep(poll_interval)

        if on_status is not None:
            on_status("ended", batch)

        seen: set[str] = set()
        for entry in client.messages.batches.results(batch.id):
            custom_id = getattr(entry, "custom_id", None)
            record_id = id_by_custom.get(str(custom_id), str(custom_id))
            seen.add(str(custom_id))
            result = getattr(entry, "result", None)
            result_type = getattr(result, "type", None)

            if result_type == "succeeded":
                row = parse_response(
                    getattr(result, "message", None),
                    record_id=record_id,
                    spec=batch_spec,
                    attempts=1,
                    latency_ms=0,
                )
            else:
                error = getattr(result, "error", None)
                detail = getattr(error, "message", None) or getattr(error, "type", "") or ""
                row = error_row(record_id, str(result_type or "unknown"), str(detail))

            log.append(row)
            stats.record(row)
            if progress is not None:
                progress(stats)

        # A result missing entirely is rarer than an errored one, but silently
        # dropping it would make the output file quietly incomplete.
        for custom_id, record_id in id_by_custom.items():
            if custom_id in seen or not any(r["custom_id"] == custom_id for r in requests):
                continue
            row = error_row(record_id, "missing_result", f"no batch result for {custom_id}")
            log.append(row)
            stats.record(row)

    return stats
