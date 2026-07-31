import pytest

from fanout.errors import ConfigError
from fanout.request import (
    FALLBACK_BETA,
    RequestSpec,
    build_count_tokens_params,
    build_params,
    build_prewarm_params,
    should_stream,
    uses_beta,
    validate,
)


def spec(**kwargs) -> RequestSpec:
    base = {"system": "You are a classifier." * 100, "fallbacks": False}
    base.update(kwargs)
    return RequestSpec(**base)


# --- shape ----------------------------------------------------------------


def test_per_record_content_goes_in_the_user_turn():
    params = build_params(spec(), "classify this")
    assert params["messages"] == [{"role": "user", "content": "classify this"}]


def test_system_prompt_carries_the_cache_breakpoint():
    params = build_params(spec(), "x")
    block = params["system"][0]
    assert block["type"] == "text"
    assert block["cache_control"] == {"type": "ephemeral"}


def test_one_hour_ttl_is_sent_explicitly():
    params = build_params(spec(cache_ttl="1h"), "x")
    assert params["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_cache_can_be_turned_off():
    params = build_params(spec(cache_ttl=None), "x")
    assert "cache_control" not in params["system"][0]


def test_empty_system_prompt_omits_the_field_entirely():
    params = build_params(spec(system=""), "x")
    assert "system" not in params


def test_prefix_is_byte_identical_across_records():
    # The whole caching strategy rests on this.
    first = build_params(spec(), "record one")
    second = build_params(spec(), "record two")
    assert first["system"] == second["system"]
    assert first["messages"] != second["messages"]


def test_thinking_is_omitted_unless_requested():
    assert "thinking" not in build_params(spec(), "x")


def test_explicit_thinking_modes_are_sent():
    assert build_params(spec(thinking="adaptive"), "x")["thinking"] == {"type": "adaptive"}
    assert build_params(spec(thinking="disabled"), "x")["thinking"] == {"type": "disabled"}


def test_effort_is_nested_under_output_config():
    params = build_params(spec(effort="low"), "x")
    assert params["output_config"] == {"effort": "low"}
    assert "effort" not in params


def test_schema_becomes_a_json_schema_output_format():
    schema = {"type": "object", "properties": {"label": {"type": "string"}}}
    params = build_params(spec(json_schema=schema), "x")
    assert params["output_config"]["format"] == {"type": "json_schema", "schema": schema}


def test_effort_and_schema_share_one_output_config():
    params = build_params(spec(effort="high", json_schema={"type": "object"}), "x")
    assert set(params["output_config"]) == {"effort", "format"}


# --- fallbacks ------------------------------------------------------------


def test_fallbacks_add_the_beta_flag_and_route_to_the_beta_endpoint():
    params = build_params(RequestSpec(system="s", fallbacks=True), "x")
    assert params["fallbacks"] == "default"
    assert params["betas"] == [FALLBACK_BETA]
    assert uses_beta(params) is True


def test_fallbacks_are_stripped_in_batch_mode():
    # The Batch API rejects the fallbacks parameter outright.
    params = build_params(RequestSpec(system="s", fallbacks=True, batch=True), "x")
    assert "fallbacks" not in params and "betas" not in params
    assert uses_beta(params) is False


def test_batch_mode_is_warned_about_rather_than_rejected():
    warnings = validate(RequestSpec(system="s", fallbacks=True, batch=True))
    assert any("Batch API" in w for w in warnings)


# --- validation -----------------------------------------------------------


def test_max_tokens_beyond_the_model_ceiling_is_rejected():
    with pytest.raises(ConfigError, match="output limit"):
        validate(spec(model="claude-haiku-4-5", max_tokens=100_000))


def test_max_tokens_must_be_positive():
    with pytest.raises(ConfigError, match="at least 1"):
        validate(spec(max_tokens=0))


def test_effort_unsupported_by_the_model_is_rejected():
    with pytest.raises(ConfigError, match="does not support --effort"):
        validate(spec(model="claude-haiku-4-5", effort="high"))


def test_effort_level_outside_the_model_range_is_rejected():
    with pytest.raises(ConfigError, match="not supported"):
        validate(spec(model="claude-opus-4-6", effort="xhigh"))


def test_disabling_thinking_above_high_effort_is_rejected_on_opus_5():
    # Opus 5 returns a 400 for this pairing; catching it here saves a whole run.
    with pytest.raises(ConfigError, match="disabled thinking"):
        validate(spec(model="claude-opus-5", thinking="disabled", effort="xhigh"))


def test_disabling_thinking_at_high_effort_is_allowed_on_opus_5():
    assert validate(spec(model="claude-opus-5", thinking="disabled", effort="high")) == []


def test_disabling_thinking_at_high_effort_is_allowed_on_opus_4_8():
    assert validate(spec(model="claude-opus-4-8", thinking="disabled", effort="xhigh")) == []


def test_thinking_cannot_be_disabled_on_fable():
    with pytest.raises(ConfigError, match="cannot be disabled"):
        validate(spec(model="claude-fable-5", thinking="disabled"))


def test_unknown_cache_ttl_is_rejected():
    with pytest.raises(ConfigError, match="cache TTL"):
        validate(spec(cache_ttl="7d"))


def test_unknown_model_warns_instead_of_failing():
    warnings = validate(spec(model="claude-opus-9", max_tokens=999_999))
    assert any("unknown model" in w for w in warnings)


def test_a_valid_spec_produces_no_warnings():
    assert validate(spec(model="claude-opus-5", effort="medium")) == []


# --- pre-warm -------------------------------------------------------------


def test_prewarm_writes_the_cache_with_zero_output_tokens():
    params = build_prewarm_params(spec())
    assert params["max_tokens"] == 0
    assert params["system"][0]["cache_control"]["type"] == "ephemeral"


def test_prewarm_drops_fields_that_max_tokens_zero_rejects():
    params = build_prewarm_params(
        spec(thinking="adaptive", effort="high", json_schema={"type": "object"}, fallbacks=True)
    )
    for field in ("thinking", "output_config", "fallbacks", "betas"):
        assert field not in params


def test_prewarm_uses_the_same_prefix_the_real_requests_use():
    s = spec()
    assert build_prewarm_params(s)["system"] == build_params(s, "x")["system"]


def test_no_prewarm_without_a_cacheable_prefix():
    assert build_prewarm_params(spec(system="")) is None
    assert build_prewarm_params(spec(cache_ttl=None)) is None


# --- transport hints ------------------------------------------------------


def test_large_outputs_stream_to_avoid_http_timeouts():
    assert should_stream(build_params(spec(max_tokens=64_000), "x")) is True
    assert should_stream(build_params(spec(max_tokens=4_096), "x")) is False


def test_count_tokens_params_exclude_sampling_fields():
    params = build_count_tokens_params(spec(effort="high", thinking="adaptive"), "x")
    assert set(params) == {"model", "messages", "system"}
