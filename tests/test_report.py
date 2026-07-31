from fanout.report import format_summary, percentile, summarize


def row(**kwargs):
    base = {
        "id": "a",
        "ok": True,
        "model": "claude-opus-5",
        "attempts": 1,
        "latency_ms": 100,
        "usage": {
            "input_tokens": 100,
            "output_tokens": 50,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        },
        "cost_usd": 0.001,
    }
    base.update(kwargs)
    return base


def test_percentile_of_empty_is_zero():
    assert percentile([], 0.5) == 0.0


def test_percentile_picks_order_statistics():
    values = list(range(1, 101))
    assert percentile(values, 0.5) == 50
    assert percentile(values, 0.95) == 95
    assert percentile(values, 1.0) == 100
    assert percentile(values, 0.0) == 1


def test_counts_successes_and_failures():
    summary = summarize([row(), row(ok=False, error="refusal"), row()])
    assert summary["rows"] == 3
    assert summary["succeeded"] == 2
    assert summary["failed"] == 1
    assert summary["errors"] == {"refusal": 1}


def test_retries_are_counted():
    summary = summarize([row(attempts=1), row(attempts=3)])
    assert summary["retried"] == 1


def test_cache_hit_rate_uses_the_full_prompt_size():
    rows = [
        row(usage={
            "input_tokens": 100,
            "output_tokens": 10,
            "cache_read_input_tokens": 900,
            "cache_creation_input_tokens": 0,
        })
    ]
    summary = summarize(rows)
    assert summary["prompt_tokens"] == 1000
    assert summary["cache_hit_rate"] == 0.9


def test_unknown_pricing_marks_the_total_as_partial():
    summary = summarize([row(), row(cost_usd=None)])
    assert summary["cost_known"] is False
    assert "partial" in format_summary(summary)


def test_zero_cache_reads_produce_a_diagnostic_note():
    text = format_summary(summarize([row()]))
    assert "zero cache reads" in text


def test_healthy_run_has_no_cache_note():
    rows = [row(usage={
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_read_input_tokens": 990,
        "cache_creation_input_tokens": 0,
    })]
    assert "zero cache reads" not in format_summary(summarize(rows))


def test_latency_percentiles_ignore_missing_measurements():
    # Batch rows carry no meaningful per-item latency.
    summary = summarize([row(latency_ms=0), row(latency_ms=200), row(latency_ms=400)])
    assert summary["latency_ms_p50"] == 200
    assert summary["latency_ms_p95"] == 400


def test_summary_renders_without_errors_section_when_clean():
    text = format_summary(summarize([row()]))
    assert "failures by kind" not in text
    assert "succeeded" in text
