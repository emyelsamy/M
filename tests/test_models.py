from fanout.models import (
    BATCH_MULTIPLIER,
    Usage,
    base_model_id,
    estimate_cost,
    model_info,
    sum_usage,
)


def test_usage_adds_componentwise():
    a = Usage(10, 20, 30, 40)
    b = Usage(1, 2, 3, 4)
    assert (a + b) == Usage(11, 22, 33, 44)


def test_total_input_tokens_includes_cached_portions():
    # input_tokens alone is only the uncached remainder; reporting it as the
    # prompt size is the classic way to under-report a cached run.
    usage = Usage(input_tokens=100, cache_read_input_tokens=900, cache_creation_input_tokens=50)
    assert usage.total_input_tokens == 1050


def test_usage_from_sdk_tolerates_missing_and_null_fields():
    class Partial:
        input_tokens = 5
        cache_read_input_tokens = None

    usage = Usage.from_sdk(Partial())
    assert usage.input_tokens == 5
    assert usage.cache_read_input_tokens == 0
    assert usage.output_tokens == 0


def test_usage_from_sdk_accepts_a_plain_dict():
    assert Usage.from_sdk({"input_tokens": 7, "output_tokens": 3}) == Usage(7, 3, 0, 0)


def test_sum_usage_of_nothing_is_zero():
    assert sum_usage([]) == Usage()


def test_cost_uses_published_rates():
    # 1M input + 1M output on Opus 5 at $5 / $25.
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    assert estimate_cost(usage, "claude-opus-5") == 30.0


def test_cache_reads_are_a_tenth_of_input_price():
    read_only = Usage(cache_read_input_tokens=1_000_000)
    assert estimate_cost(read_only, "claude-opus-5") == 0.5


def test_cache_writes_cost_more_and_scale_with_ttl():
    write = Usage(cache_creation_input_tokens=1_000_000)
    assert estimate_cost(write, "claude-opus-5", cache_ttl="5m") == 6.25
    assert estimate_cost(write, "claude-opus-5", cache_ttl="1h") == 10.0


def test_batch_halves_the_cost():
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    full = estimate_cost(usage, "claude-opus-5")
    assert estimate_cost(usage, "claude-opus-5", batch=True) == full * BATCH_MULTIPLIER


def test_unknown_model_reports_none_rather_than_zero():
    # A zero here would render as a free run in the summary, which is worse
    # than admitting the price is unknown.
    assert estimate_cost(Usage(input_tokens=1000), "claude-something-new") is None


def test_platform_prefixed_model_keeps_capabilities_but_not_pricing():
    assert base_model_id("anthropic.claude-opus-5") == "claude-opus-5"
    assert model_info("anthropic.claude-opus-5") is not None
    assert estimate_cost(Usage(input_tokens=1000), "anthropic.claude-opus-5") is None


def test_caching_is_cheaper_than_not_caching_across_many_calls():
    calls = 100
    prefix = 10_000
    cached = Usage(
        cache_creation_input_tokens=prefix,
        cache_read_input_tokens=prefix * (calls - 1),
    )
    uncached = Usage(input_tokens=prefix * calls)
    assert estimate_cost(cached, "claude-opus-5") < estimate_cost(uncached, "claude-opus-5")
