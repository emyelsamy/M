"""Command-line interface."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .errors import ConfigError, FanoutError, InputError
from .models import DEFAULT_MODEL, EFFORT_LEVELS, Usage, estimate_cost, model_info
from .records import Record, ResultLog, completed_ids, read_records, read_results
from .report import format_summary, summarize
from .request import (
    CACHE_TTLS,
    RequestSpec,
    build_count_tokens_params,
    build_params,
    validate,
)
from .runner import RunStats, run_records
from .template import placeholders, render


def _read_text_option(inline: str | None, path: str | None, what: str) -> str:
    if inline is not None and path is not None:
        raise ConfigError(f"pass either --{what} or --{what}-file, not both")
    if path is not None:
        try:
            return Path(path).read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"cannot read --{what}-file {path!r}: {exc}") from exc
    return inline or ""


def _load_schema(path: str | None) -> dict[str, Any] | None:
    if path is None:
        return None
    try:
        schema = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read --schema {path!r}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"--schema {path!r} is not valid JSON: {exc}") from exc
    if not isinstance(schema, dict):
        raise ConfigError("--schema must contain a JSON object")
    return schema


def spec_from_args(args: argparse.Namespace) -> RequestSpec:
    system = _read_text_option(
        getattr(args, "system", None), getattr(args, "system_file", None), "system"
    )
    cache_ttl = None if args.cache_ttl == "off" else args.cache_ttl
    return RequestSpec(
        model=args.model,
        system=system,
        max_tokens=args.max_tokens,
        effort=args.effort,
        thinking="disabled" if args.no_thinking else args.thinking,
        cache_ttl=cache_ttl,
        json_schema=_load_schema(getattr(args, "schema", None)),
        fallbacks=not args.no_fallbacks,
        batch=bool(getattr(args, "batch", False)),
    )


def renderer_from_args(args: argparse.Namespace):
    template = _read_text_option(
        getattr(args, "template", None), getattr(args, "template_file", None), "template"
    )
    if not template:
        raise ConfigError("a prompt template is required (--template or --template-file)")

    def render_record(record: Record) -> str:
        return render(template, record.data)

    return template, render_record


def select_records(args: argparse.Namespace) -> tuple[list[Record], int]:
    """Read input and drop records already present in the results file."""
    records = read_records(args.input, id_field=args.id_field, limit=args.limit)

    if getattr(args, "overwrite", False) and os.path.exists(args.out):
        os.remove(args.out)
        return records, 0

    done = completed_ids(args.out, include_failed=not args.retry_failed)
    if not done:
        return records, 0

    remaining = [record for record in records if record.id not in done]
    return remaining, len(records) - len(remaining)


class ProgressPrinter:
    """Throttled single-line progress on stderr."""

    def __init__(self, total: int, enabled: bool = True, interval: float = 0.1) -> None:
        self.total = total
        self.enabled = enabled and sys.stderr.isatty()
        self.interval = interval
        self._last = 0.0

    def __call__(self, stats: RunStats, force: bool = False) -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        if not force and now - self._last < self.interval:
            return
        self._last = now
        cost = f"${stats.cost_usd:.4f}" if stats.cost_known else "$?"
        sys.stderr.write(
            f"\r  {stats.done}/{self.total}  ok={stats.succeeded} "
            f"fail={stats.failed}  {cost}  {stats.elapsed_s:.0f}s   "
        )
        sys.stderr.flush()

    def finish(self, stats: RunStats) -> None:
        if self.enabled:
            self(stats, force=True)
            sys.stderr.write("\n")


def _emit_warnings(warnings: Sequence[str]) -> None:
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)


def _check_cacheability(spec: RequestSpec, warnings: list[str]) -> None:
    """A too-short prefix caches silently-not-at-all; say so before the run."""
    info = model_info(spec.model)
    if spec.cache_ttl is None or not spec.system or info is None:
        return
    # ~3.5 characters per token is a deliberately conservative lower bound; this
    # only needs to catch prompts that are obviously below the threshold.
    approx_tokens = len(spec.system) / 3.5
    if approx_tokens < info.min_cacheable_tokens:
        warnings.append(
            f"the system prompt looks shorter than {spec.model}'s "
            f"{info.min_cacheable_tokens}-token cache minimum; caching may be a no-op"
        )


def _build_client(async_client: bool) -> Any:
    import anthropic

    try:
        # max_retries=0: fanout owns retries (see transport.AnthropicTransport),
        # so leaving the SDK layer on would multiply the configured ceiling.
        return (
            anthropic.AsyncAnthropic(max_retries=0)
            if async_client
            else anthropic.Anthropic(max_retries=0)
        )
    except Exception as exc:  # noqa: BLE001 - turned into a readable message
        raise ConfigError(
            "could not construct an Anthropic client. Set ANTHROPIC_API_KEY, or run "
            f"`ant auth login` to store a profile the SDK can read. ({exc})"
        ) from exc


# --------------------------------------------------------------------------- run


def cmd_run(args: argparse.Namespace) -> int:
    spec = spec_from_args(args)
    warnings = list(validate(spec))
    _check_cacheability(spec, warnings)
    _emit_warnings(warnings)

    _, render_record = renderer_from_args(args)
    records, skipped = select_records(args)

    if skipped:
        print(f"resuming: {skipped} record(s) already in {args.out}", file=sys.stderr)
    if not records:
        print("nothing to do — every record already has a result.", file=sys.stderr)
        return 0

    progress = ProgressPrinter(len(records), enabled=not args.quiet)

    with ResultLog(args.out) as log:
        if spec.batch:
            from .batch import run_batch

            client = _build_client(async_client=False)

            def on_status(phase: str, batch: Any) -> None:
                if not args.quiet:
                    print(f"  batch {getattr(batch, 'id', '?')}: {phase}", file=sys.stderr)

            stats = run_batch(
                records,
                spec,
                client,
                log,
                render=render_record,
                chunk_size=args.batch_chunk,
                poll_interval=args.poll_interval,
                progress=progress,
                on_status=on_status,
            )
        else:
            stats = asyncio.run(
                _run_live(records, spec, log, render_record, args, progress)
            )

    progress.finish(stats)
    stats.skipped = skipped
    _emit_warnings(stats.warnings)
    print(format_summary(summarize(read_results(args.out))))
    # The summary is derived from the results file, which has no row for the
    # pre-warm — report its cost here so the run's total is honest.
    if stats.prewarm_usage is not None and stats.prewarm_usage.total_input_tokens:
        cost = stats.prewarm_cost_usd
        amount = f"${cost:.4f}" if cost is not None else "unknown cost"
        written = stats.prewarm_usage.cache_creation_input_tokens
        detail = (
            f"{written:,} tokens written once"
            if written
            else "prefix was already cached"
        )
        print(f"cache pre-warm      +{amount} ({detail})")
    return 0 if stats.failed == 0 else 1


async def _run_live(
    records: Sequence[Record],
    spec: RequestSpec,
    log: ResultLog,
    render_record: Any,
    args: argparse.Namespace,
    progress: ProgressPrinter,
) -> RunStats:
    from .transport import AnthropicTransport

    transport = AnthropicTransport(_build_client(async_client=True))
    try:
        return await run_records(
            records,
            spec,
            transport,
            log,
            render=render_record,
            concurrency=args.concurrency,
            max_retries=args.max_retries,
            prewarm=not args.no_prewarm,
            progress=progress,
        )
    finally:
        await transport.aclose()


# ------------------------------------------------------------------------ render


def cmd_render(args: argparse.Namespace) -> int:
    """Render prompts without contacting the API — the offline dry run."""
    spec = spec_from_args(args)
    _emit_warnings(validate(spec))
    template, render_record = renderer_from_args(args)
    records = read_records(args.input, id_field=args.id_field, limit=args.limit)

    print(
        f"template fields: {', '.join(placeholders(template)) or '(none)'}",
        file=sys.stderr,
    )

    out = open(args.out, "w", encoding="utf-8") if args.out else sys.stdout
    try:
        for record in records:
            params = build_params(spec, render_record(record))
            payload = {"id": record.id, "params": params}
            out.write(json.dumps(payload, ensure_ascii=False) + "\n")
    finally:
        if out is not sys.stdout:
            out.close()
    return 0


# ---------------------------------------------------------------------- estimate


def cmd_estimate(args: argparse.Namespace) -> int:
    spec = spec_from_args(args)
    warnings = list(validate(spec))
    _check_cacheability(spec, warnings)
    _emit_warnings(warnings)

    _, render_record = renderer_from_args(args)
    records = read_records(args.input, id_field=args.id_field, limit=args.limit)
    if not records:
        raise InputError("input file has no records")

    sample = records[: max(1, args.sample)]
    result = asyncio.run(_count_sample(spec, sample, render_record))
    print(
        _format_estimate(spec, result, len(records), args.assume_output_tokens, args.batch)
    )
    return 0


async def _count_sample(
    spec: RequestSpec, sample: Sequence[Record], render_record: Any
) -> dict[str, float]:
    from .transport import AnthropicTransport

    transport = AnthropicTransport(_build_client(async_client=True))
    try:
        # Counting the system prompt against a one-character user turn gives the
        # size of the shared prefix, which is the part caching applies to.
        shared = await transport.count_tokens(build_count_tokens_params(spec, "."))
        totals = [
            await transport.count_tokens(
                build_count_tokens_params(spec, render_record(record))
            )
            for record in sample
        ]
    finally:
        await transport.aclose()

    mean_total = sum(totals) / len(totals)
    return {"shared": float(shared), "mean_total": mean_total}


def _format_estimate(
    spec: RequestSpec,
    counts: dict[str, float],
    record_count: int,
    output_tokens: int,
    batch: bool,
) -> str:
    shared = counts["shared"]
    unique = max(0.0, counts["mean_total"] - shared)

    cached = Usage(
        input_tokens=int(unique * record_count),
        cache_read_input_tokens=int(shared * max(0, record_count - 1)),
        cache_creation_input_tokens=int(shared),
        output_tokens=output_tokens * record_count,
    )
    uncached = Usage(
        input_tokens=int(counts["mean_total"] * record_count),
        output_tokens=output_tokens * record_count,
    )

    ttl = spec.cache_ttl or "5m"
    cached_cost = estimate_cost(cached, spec.model, cache_ttl=ttl, batch=batch)
    uncached_cost = estimate_cost(uncached, spec.model, cache_ttl=ttl, batch=batch)

    lines = [
        f"records             {record_count}",
        f"shared prefix       ~{shared:,.0f} tokens (cacheable)",
        f"per-record content  ~{unique:,.0f} tokens",
        f"assumed output      {output_tokens:,} tokens/record",
        "",
    ]
    if cached_cost is None or uncached_cost is None:
        lines.append(f"cost                unknown (no pricing for {spec.model})")
        return "\n".join(lines)

    lines.append(f"without caching     ${uncached_cost:.2f}")
    if spec.cache_ttl is None:
        lines.append("with caching        n/a (--cache-ttl off)")
    else:
        saved = uncached_cost - cached_cost
        share = (saved / uncached_cost * 100) if uncached_cost else 0.0
        lines.append(f"with caching        ${cached_cost:.2f}  (saves ~{share:.0f}%)")
    if not batch:
        lines.append(f"with --batch too    ${(cached_cost * 0.5):.2f}  (50% Batch API discount)")
    lines.append("")
    lines.append("Estimates are approximate: output length is assumed, not measured.")
    return "\n".join(lines)


# ------------------------------------------------------------------------ report


def cmd_report(args: argparse.Namespace) -> int:
    rows = read_results(args.results)
    if not rows:
        raise InputError(f"no result rows found in {args.results}")
    summary = summarize(rows)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(format_summary(summary))
    return 0


# ------------------------------------------------------------------------ parser


def _add_prompt_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", required=True, help="input JSONL file, one object per line")
    parser.add_argument("--id-field", default="id", help="record field to use as the id")
    parser.add_argument("--limit", type=int, default=None, help="only take the first N records")
    parser.add_argument("--system", help="system prompt text (the cached prefix)")
    parser.add_argument("--system-file", help="read the system prompt from a file")
    parser.add_argument("--template", help="user-turn template, e.g. 'Classify: {text}'")
    parser.add_argument("--template-file", help="read the user-turn template from a file")


def _add_model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--effort", choices=EFFORT_LEVELS, default=None)
    parser.add_argument(
        "--thinking", choices=("adaptive", "disabled"), default=None,
        help="send an explicit thinking mode (default: the model's own default)",
    )
    parser.add_argument(
        "--no-thinking", action="store_true", help="shorthand for --thinking disabled"
    )
    parser.add_argument(
        "--cache-ttl", choices=(*CACHE_TTLS, "off"), default="5m",
        help="prompt-cache TTL for the system prefix",
    )
    parser.add_argument("--schema", help="JSON Schema file for structured output")
    parser.add_argument(
        "--no-fallbacks", action="store_true",
        help="do not re-serve policy-declined requests on a fallback model",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fanout",
        description="Cost- and latency-efficient batch inference over the Claude API.",
    )
    parser.add_argument("--version", action="version", version=f"fanout {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the prompt over every input record")
    _add_prompt_options(run)
    _add_model_options(run)
    run.add_argument("--out", required=True, help="results JSONL file (appended to, resumable)")
    run.add_argument("--concurrency", type=int, default=8)
    run.add_argument("--max-retries", type=int, default=3)
    run.add_argument("--no-prewarm", action="store_true", help="skip the cache pre-warm request")
    run.add_argument("--batch", action="store_true", help="use the Batch API (50%% cheaper, slower)")
    run.add_argument("--batch-chunk", type=int, default=20_000)
    run.add_argument("--poll-interval", type=float, default=30.0)
    run.add_argument("--retry-failed", action="store_true", help="re-run rows that previously failed")
    run.add_argument("--overwrite", action="store_true", help="discard any existing results file")
    run.add_argument("--quiet", action="store_true")
    run.set_defaults(func=cmd_run)

    render_cmd = sub.add_parser(
        "render", help="render request payloads without calling the API"
    )
    _add_prompt_options(render_cmd)
    _add_model_options(render_cmd)
    render_cmd.add_argument("--out", help="write payloads here instead of stdout")
    render_cmd.set_defaults(func=cmd_render, batch=False)

    estimate = sub.add_parser("estimate", help="preflight token counts and projected cost")
    _add_prompt_options(estimate)
    _add_model_options(estimate)
    estimate.add_argument("--sample", type=int, default=10, help="records to measure")
    estimate.add_argument("--assume-output-tokens", type=int, default=500)
    estimate.add_argument("--batch", action="store_true", help="price against the Batch API")
    estimate.set_defaults(func=cmd_estimate)

    report = sub.add_parser("report", help="summarize an existing results file")
    report.add_argument("results", help="results JSONL file")
    report.add_argument("--json", action="store_true", help="emit the summary as JSON")
    report.set_defaults(func=cmd_report)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except FanoutError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted — rerun the same command to resume.", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
