"""Request construction.

All Messages API parameter shaping lives here as pure functions so it can be
unit-tested without a network call or an API key. The transport layer does
nothing but hand these dicts to the SDK.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .errors import ConfigError
from .models import DEFAULT_MODEL, model_info

# Above roughly this many output tokens a non-streaming request risks an HTTP
# timeout, so the transport switches to streaming.
STREAM_THRESHOLD_TOKENS = 16_000

# Beta flag for `fallbacks: "default"`, which re-serves a policy-declined
# request on Anthropic's recommended fallback model inside the same call.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

CACHE_TTLS = ("5m", "1h")


@dataclass(frozen=True)
class RequestSpec:
    """The parts of a run that are identical for every record.

    Keeping this frozen and shared is what makes the prompt prefix byte-stable,
    which is the precondition for the cache ever being read.
    """

    model: str = DEFAULT_MODEL
    system: str = ""
    max_tokens: int = 4096
    effort: str | None = None
    # None  -> send no `thinking` field (model default applies)
    # "adaptive" / "disabled" -> send explicitly
    thinking: str | None = None
    cache_ttl: str | None = "5m"
    json_schema: dict[str, Any] | None = None
    fallbacks: bool = True
    batch: bool = False


def validate(spec: RequestSpec) -> list[str]:
    """Reject invalid option combinations up front; return non-fatal warnings.

    These checks exist because the corresponding API errors are 400s that would
    otherwise only surface after a run has started and burned wall-clock.
    """
    warnings: list[str] = []

    if spec.max_tokens < 1:
        raise ConfigError("--max-tokens must be at least 1")

    if spec.cache_ttl is not None and spec.cache_ttl not in CACHE_TTLS:
        raise ConfigError(
            f"unsupported cache TTL {spec.cache_ttl!r} (expected one of {', '.join(CACHE_TTLS)}, or off)"
        )

    if spec.thinking not in (None, "adaptive", "disabled"):
        raise ConfigError(f"unsupported thinking mode {spec.thinking!r}")

    if spec.json_schema is not None and not isinstance(spec.json_schema, dict):
        raise ConfigError("--schema must contain a JSON object")

    info = model_info(spec.model)
    if info is None:
        warnings.append(
            f"unknown model {spec.model!r}: skipping capability checks and cost estimation"
        )
        return warnings

    if spec.max_tokens > info.max_output_tokens:
        raise ConfigError(
            f"--max-tokens {spec.max_tokens} exceeds the {info.max_output_tokens} "
            f"output limit for {spec.model}"
        )

    if spec.effort is not None:
        if not info.effort_levels:
            raise ConfigError(f"{spec.model} does not support --effort")
        if spec.effort not in info.effort_levels:
            raise ConfigError(
                f"--effort {spec.effort!r} is not supported by {spec.model} "
                f"(supported: {', '.join(info.effort_levels)})"
            )

    if spec.thinking == "disabled":
        if info.thinking_disable == "never":
            raise ConfigError(
                f"thinking cannot be disabled on {spec.model}; omit --no-thinking"
            )
        if info.thinking_disable == "effort_le_high" and spec.effort in ("xhigh", "max"):
            raise ConfigError(
                f"{spec.model} rejects disabled thinking at --effort {spec.effort}; "
                f"use --effort high or below, or drop --no-thinking"
            )

    if spec.batch and spec.fallbacks:
        warnings.append(
            "the Batch API rejects the fallbacks parameter; refusal fallbacks are off for this run"
        )

    return warnings


def _system_blocks(spec: RequestSpec) -> list[dict[str, Any]] | None:
    """The cached prefix: one text block, with the breakpoint on the last block."""
    if not spec.system:
        return None
    block: dict[str, Any] = {"type": "text", "text": spec.system}
    if spec.cache_ttl is not None:
        cache_control: dict[str, Any] = {"type": "ephemeral"}
        if spec.cache_ttl != "5m":
            cache_control["ttl"] = spec.cache_ttl
        block["cache_control"] = cache_control
    return [block]


def build_params(spec: RequestSpec, user_content: str) -> dict[str, Any]:
    """Build the Messages API params for one record.

    Render order is tools -> system -> messages, so everything stable lives in
    `system` (behind the cache breakpoint) and only the per-record content goes
    into the user turn.
    """
    params: dict[str, Any] = {
        "model": spec.model,
        "max_tokens": spec.max_tokens,
        "messages": [{"role": "user", "content": user_content}],
    }

    system = _system_blocks(spec)
    if system is not None:
        params["system"] = system

    if spec.thinking is not None:
        params["thinking"] = {"type": spec.thinking}

    output_config: dict[str, Any] = {}
    if spec.effort is not None:
        output_config["effort"] = spec.effort
    if spec.json_schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": spec.json_schema}
    if output_config:
        params["output_config"] = output_config

    # Fallbacks are a beta parameter and are rejected by the Batch API.
    if spec.fallbacks and not spec.batch:
        params["betas"] = [FALLBACK_BETA]
        params["fallbacks"] = "default"

    return params


def build_prewarm_params(spec: RequestSpec) -> dict[str, Any] | None:
    """A `max_tokens: 0` request that writes the shared prefix into the cache.

    Without this, N concurrent workers all start against a cold cache and every
    one of them pays the full uncached prefix price — a cache entry only becomes
    readable once the first response begins streaming.

    `thinking`, `output_config`, and `fallbacks` are dropped: `max_tokens: 0`
    rejects some of them, and none affect the system-level cache entry.
    """
    if not spec.system or spec.cache_ttl is None:
        return None
    return {
        "model": spec.model,
        "max_tokens": 0,
        "system": _system_blocks(spec),
        "messages": [{"role": "user", "content": "warmup"}],
    }


def build_count_tokens_params(spec: RequestSpec, user_content: str) -> dict[str, Any]:
    """Params for a token-count preflight (no sampling-side fields)."""
    params: dict[str, Any] = {
        "model": spec.model,
        "messages": [{"role": "user", "content": user_content}],
    }
    system = _system_blocks(spec)
    if system is not None:
        params["system"] = system
    return params


def should_stream(params: dict[str, Any]) -> bool:
    return int(params.get("max_tokens", 0)) > STREAM_THRESHOLD_TOKENS


def uses_beta(params: dict[str, Any]) -> bool:
    return "betas" in params
