"""Concurrent fan-out over records, and response -> result-row parsing."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from .errors import ConfigError, FanoutError
from .models import Usage, estimate_cost
from .records import Record, ResultLog
from .request import RequestSpec, build_params, build_prewarm_params
from .transport import Transport, TransportFailure, call_with_retry, is_fatal

Renderer = Callable[[Record], str]
ProgressHook = Callable[["RunStats"], None]


def _text_from_content(content: Iterable[Any]) -> str:
    parts: list[str] = []
    for block in content or []:
        block_type = getattr(block, "type", None)
        if block_type is None and isinstance(block, dict):
            block_type = block.get("type")
        if block_type != "text":
            continue
        text = getattr(block, "text", None)
        if text is None and isinstance(block, dict):
            text = block.get("text")
        if text:
            parts.append(text)
    return "".join(parts)


def _stop_detail(response: Any) -> str | None:
    details = getattr(response, "stop_details", None)
    if details is None:
        return None
    category = getattr(details, "category", None)
    if category is None and isinstance(details, dict):
        category = details.get("category")
    return str(category) if category else None


def parse_response(
    response: Any,
    *,
    record_id: str,
    spec: RequestSpec,
    attempts: int,
    latency_ms: int,
) -> dict[str, Any]:
    """Turn an SDK response into a result row.

    `stop_reason` is checked before `content` is read: a refusal returns HTTP 200
    with empty or partial content, so indexing into content first would either
    crash or silently record a truncated answer as a complete one.
    """
    usage = Usage.from_sdk(getattr(response, "usage", None))
    model = getattr(response, "model", spec.model) or spec.model
    stop_reason = getattr(response, "stop_reason", None)

    row: dict[str, Any] = {
        "id": record_id,
        "ok": True,
        "model": model,
        "stop_reason": stop_reason,
        "attempts": attempts,
        "latency_ms": latency_ms,
        "usage": usage.to_dict(),
        "cost_usd": estimate_cost(
            usage, model, cache_ttl=spec.cache_ttl or "5m", batch=spec.batch
        ),
    }

    if stop_reason == "refusal":
        row["ok"] = False
        row["error"] = "refusal"
        row["error_detail"] = _stop_detail(response)
        return row

    text = _text_from_content(getattr(response, "content", []) or [])

    if stop_reason == "max_tokens":
        # Truncated output is not a usable result for a data pipeline. Failing
        # the row means --retry-failed can re-run it with a larger budget.
        row["ok"] = False
        row["error"] = "max_tokens"
        row["error_detail"] = "output truncated; raise --max-tokens"
        row["output"] = text
        return row

    if spec.json_schema is not None:
        try:
            row["output"] = json.loads(text)
        except json.JSONDecodeError as exc:
            row["ok"] = False
            row["error"] = "json_decode"
            row["error_detail"] = str(exc)
            row["output"] = text
        return row

    row["output"] = text
    return row


def error_row(record_id: str, error: str, detail: str, attempts: int = 0) -> dict[str, Any]:
    return {
        "id": record_id,
        "ok": False,
        "error": error,
        "error_detail": detail,
        "attempts": attempts,
        "usage": Usage().to_dict(),
        "cost_usd": 0.0,
    }


@dataclass
class RunStats:
    total: int = 0
    succeeded: int = 0
    failed: int = 0
    skipped: int = 0
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0
    cost_known: bool = True
    started_at: float = field(default_factory=time.monotonic)
    warnings: list[str] = field(default_factory=list)
    # The cache pre-warm is billed but writes no result row, so it is tracked
    # separately rather than being silently dropped from the run's total.
    prewarm_usage: Usage | None = None
    prewarm_cost_usd: float | None = None

    @property
    def done(self) -> int:
        return self.succeeded + self.failed

    @property
    def elapsed_s(self) -> float:
        return time.monotonic() - self.started_at

    def record(self, row: dict[str, Any]) -> None:
        if row.get("ok"):
            self.succeeded += 1
        else:
            self.failed += 1
        self.usage = self.usage + Usage.from_sdk(row.get("usage") or {})
        cost = row.get("cost_usd")
        if cost is None:
            self.cost_known = False
        else:
            self.cost_usd += float(cost)


async def prewarm_cache(
    transport: Transport, spec: RequestSpec, stats: RunStats
) -> bool:
    """Write the shared prefix to the cache before fanning out.

    Failure here is never fatal: a cold cache costs money, not correctness.
    """
    params = build_prewarm_params(spec)
    if params is None:
        return False
    try:
        response = await transport.create(params)
        # The pre-warm writes the prefix to cache, which is billed. It produces
        # no result row, so without this it would be invisible spend.
        stats.prewarm_usage = Usage.from_sdk(getattr(response, "usage", None))
        stats.prewarm_cost_usd = estimate_cost(
            stats.prewarm_usage, spec.model, cache_ttl=spec.cache_ttl or "5m"
        )
        return True
    except Exception as exc:  # noqa: BLE001 - best-effort optimization
        if is_fatal(exc):
            # Nothing else will succeed either; surface it now.
            raise ConfigError(_fatal_message(exc)) from exc
        stats.warnings.append(f"cache pre-warm failed ({exc.__class__.__name__}: {exc})")
        return False


def _fatal_message(exc: BaseException) -> str:
    return (
        f"{exc.__class__.__name__}: {exc}\n"
        "This affects every record, so the run was stopped before working "
        "through the input. Check the credential (ANTHROPIC_API_KEY or "
        "`ant auth login`) and the --model value, then rerun to resume."
    )


async def run_records(
    records: Sequence[Record],
    spec: RequestSpec,
    transport: Transport,
    log: ResultLog,
    *,
    render: Renderer,
    concurrency: int = 8,
    max_retries: int = 3,
    prewarm: bool = True,
    progress: ProgressHook | None = None,
) -> RunStats:
    """Fan out over `records`, appending each result as it completes.

    Rows are written in completion order, not input order — consumers should key
    on `id`. Writing on completion is what makes an interrupted run resumable.
    """
    stats = RunStats(total=len(records))
    if not records:
        return stats

    if prewarm:
        await prewarm_cache(transport, spec, stats)

    semaphore = asyncio.Semaphore(max(1, concurrency))
    write_lock = asyncio.Lock()
    abort = asyncio.Event()
    fatal: list[BaseException] = []

    async def process(record: Record) -> None:
        if abort.is_set():
            return
        async with semaphore:
            if abort.is_set():
                return
            try:
                user_content = render(record)
            except FanoutError as exc:
                row = error_row(record.id, "render", str(exc))
            else:
                params = build_params(spec, user_content)
                started = time.monotonic()
                try:
                    response, attempts = await call_with_retry(
                        transport, params, max_retries=max_retries
                    )
                except TransportFailure as failure:
                    if is_fatal(failure.cause):
                        fatal.append(failure.cause)
                        abort.set()
                        return
                    row = error_row(
                        record.id, failure.kind, str(failure), attempts=failure.attempts
                    )
                except Exception as exc:  # noqa: BLE001 - recorded, not raised
                    row = error_row(record.id, exc.__class__.__name__, str(exc), attempts=1)
                else:
                    row = parse_response(
                        response,
                        record_id=record.id,
                        spec=spec,
                        attempts=attempts,
                        latency_ms=int((time.monotonic() - started) * 1000),
                    )

        async with write_lock:
            log.append(row)
            stats.record(row)
            if progress is not None:
                progress(stats)

    await asyncio.gather(*(process(record) for record in records))

    if fatal:
        raise ConfigError(_fatal_message(fatal[0]))
    return stats
