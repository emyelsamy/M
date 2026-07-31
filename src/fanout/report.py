"""Offline summary of a results file: spend, cache effectiveness, failures."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Sequence

from .models import Usage, sum_usage


def percentile(values: Sequence[float], fraction: float) -> float:
    """Nearest-rank percentile: p95 is a value that was actually observed."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(fraction * len(ordered))
    index = min(len(ordered) - 1, max(0, rank - 1))
    return float(ordered[index])


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    usages = [Usage.from_sdk(row.get("usage") or {}) for row in rows]
    total_usage = sum_usage(usages)

    costs = [row.get("cost_usd") for row in rows]
    known_costs = [float(c) for c in costs if c is not None]
    cost_known = len(known_costs) == len(costs)

    latencies = [
        float(row["latency_ms"])
        for row in rows
        if isinstance(row.get("latency_ms"), (int, float)) and row["latency_ms"] > 0
    ]

    errors = Counter(
        str(row.get("error") or "unknown") for row in rows if not row.get("ok")
    )
    models = Counter(str(row.get("model")) for row in rows if row.get("model"))

    prompt_tokens = total_usage.total_input_tokens
    cache_hit_rate = (
        total_usage.cache_read_input_tokens / prompt_tokens if prompt_tokens else 0.0
    )

    succeeded = sum(1 for row in rows if row.get("ok"))
    retried = sum(1 for row in rows if int(row.get("attempts") or 1) > 1)

    return {
        "rows": len(rows),
        "succeeded": succeeded,
        "failed": len(rows) - succeeded,
        "retried": retried,
        "errors": dict(errors.most_common()),
        "models": dict(models.most_common()),
        "usage": total_usage.to_dict(),
        "prompt_tokens": prompt_tokens,
        "cache_hit_rate": cache_hit_rate,
        "cost_usd": sum(known_costs),
        "cost_known": cost_known,
        "latency_ms_p50": percentile(latencies, 0.50),
        "latency_ms_p95": percentile(latencies, 0.95),
    }


def format_summary(summary: dict[str, Any]) -> str:
    usage = summary["usage"]
    cost = f"${summary['cost_usd']:.4f}"
    if not summary["cost_known"]:
        cost += " (partial: some rows have unknown pricing)"

    lines = [
        f"rows                {summary['rows']}",
        f"  succeeded         {summary['succeeded']}",
        f"  failed            {summary['failed']}",
        f"  needed a retry    {summary['retried']}",
        "",
        f"prompt tokens       {summary['prompt_tokens']:,}",
        f"  uncached          {usage['input_tokens']:,}",
        f"  cache read        {usage['cache_read_input_tokens']:,}",
        f"  cache write       {usage['cache_creation_input_tokens']:,}",
        f"output tokens       {usage['output_tokens']:,}",
        f"cache hit rate      {summary['cache_hit_rate'] * 100:.1f}%",
        "",
        f"latency p50/p95     {summary['latency_ms_p50']:.0f}ms / {summary['latency_ms_p95']:.0f}ms",
        f"estimated cost      {cost}",
    ]

    if summary["errors"]:
        lines.append("")
        lines.append("failures by kind")
        for name, count in summary["errors"].items():
            lines.append(f"  {name:<17} {count}")

    if summary["cache_hit_rate"] == 0.0 and summary["prompt_tokens"] > 0:
        lines.append("")
        lines.append(
            "note: zero cache reads. Check that the system prompt is byte-stable "
            "across records and long enough to be cacheable."
        )

    return "\n".join(lines)
