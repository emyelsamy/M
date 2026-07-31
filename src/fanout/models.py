"""Model registry: pricing, per-model capability rules, and cost arithmetic.

Prices are Anthropic first-party API rates, per million tokens. Third-party
platforms (Bedrock, Vertex) are billed separately, so a model id carrying a
provider prefix resolves to the same capabilities but reports unknown pricing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

# Cache economics. A cache read costs ~0.1x the base input rate; a write costs
# 1.25x (5-minute TTL) or 2x (1-hour TTL). The Batch API halves everything.
CACHE_READ_MULTIPLIER = 0.1
CACHE_WRITE_MULTIPLIER = {"5m": 1.25, "1h": 2.0}
BATCH_MULTIPLIER = 0.5

EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True)
class ModelInfo:
    """Everything fanout needs to know about a model to build a valid request."""

    input_per_mtok: float
    output_per_mtok: float
    max_output_tokens: int
    effort_levels: tuple[str, ...]
    # How this model treats `thinking: {"type": "disabled"}`.
    #   "always"        - accepted at any effort
    #   "effort_le_high" - accepted only at effort high or below
    #   "never"         - rejected outright
    thinking_disable: str
    # Minimum prefix length (tokens) before a cache_control breakpoint does
    # anything. Shorter prefixes silently do not cache.
    min_cacheable_tokens: int


MODELS: dict[str, ModelInfo] = {
    "claude-opus-5": ModelInfo(5.0, 25.0, 128_000, EFFORT_LEVELS, "effort_le_high", 512),
    "claude-opus-4-8": ModelInfo(5.0, 25.0, 128_000, EFFORT_LEVELS, "always", 1024),
    "claude-opus-4-7": ModelInfo(5.0, 25.0, 128_000, EFFORT_LEVELS, "always", 2048),
    "claude-opus-4-6": ModelInfo(
        5.0, 25.0, 128_000, ("low", "medium", "high", "max"), "always", 4096
    ),
    "claude-sonnet-5": ModelInfo(3.0, 15.0, 128_000, EFFORT_LEVELS, "always", 1024),
    "claude-sonnet-4-6": ModelInfo(
        3.0, 15.0, 128_000, ("low", "medium", "high", "max"), "always", 1024
    ),
    "claude-haiku-4-5": ModelInfo(1.0, 5.0, 64_000, (), "always", 4096),
    "claude-fable-5": ModelInfo(10.0, 50.0, 128_000, EFFORT_LEVELS, "never", 512),
    "claude-mythos-5": ModelInfo(10.0, 50.0, 128_000, EFFORT_LEVELS, "never", 512),
}

DEFAULT_MODEL = "claude-opus-5"


def base_model_id(model: str) -> str:
    """Strip a platform prefix (`anthropic.claude-opus-5` -> `claude-opus-5`)."""
    return model.split(".", 1)[1] if model.startswith("anthropic.") else model


def model_info(model: str) -> ModelInfo | None:
    return MODELS.get(base_model_id(model))


def is_first_party(model: str) -> bool:
    """Only first-party ids get a cost estimate; partner platforms price separately."""
    return not model.startswith("anthropic.")


@dataclass(frozen=True)
class Usage:
    """Token usage, summable across requests."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    @classmethod
    def from_sdk(cls, usage: Any) -> "Usage":
        def field(name: str) -> int:
            value = getattr(usage, name, None)
            if value is None and isinstance(usage, dict):
                value = usage.get(name)
            return int(value or 0)

        return cls(
            input_tokens=field("input_tokens"),
            output_tokens=field("output_tokens"),
            cache_read_input_tokens=field("cache_read_input_tokens"),
            cache_creation_input_tokens=field("cache_creation_input_tokens"),
        )

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_input_tokens + other.cache_read_input_tokens,
            self.cache_creation_input_tokens + other.cache_creation_input_tokens,
        )

    @property
    def total_input_tokens(self) -> int:
        """Full prompt size. `input_tokens` alone is only the uncached remainder."""
        return (
            self.input_tokens
            + self.cache_read_input_tokens
            + self.cache_creation_input_tokens
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
        }


def sum_usage(items: Iterable[Usage]) -> Usage:
    total = Usage()
    for item in items:
        total = total + item
    return total


def estimate_cost(
    usage: Usage,
    model: str,
    *,
    cache_ttl: str = "5m",
    batch: bool = False,
) -> float | None:
    """Dollar cost for `usage`, or None when the model's pricing is unknown.

    Returning None rather than 0.0 keeps an unpriced model visibly unpriced
    instead of silently reporting a free run.
    """
    info = model_info(model)
    if info is None or not is_first_party(model):
        return None

    write_multiplier = CACHE_WRITE_MULTIPLIER.get(cache_ttl, CACHE_WRITE_MULTIPLIER["5m"])
    input_cost = info.input_per_mtok * (
        usage.input_tokens
        + usage.cache_read_input_tokens * CACHE_READ_MULTIPLIER
        + usage.cache_creation_input_tokens * write_multiplier
    )
    output_cost = info.output_per_mtok * usage.output_tokens
    cost = (input_cost + output_cost) / 1_000_000
    return cost * BATCH_MULTIPLIER if batch else cost
