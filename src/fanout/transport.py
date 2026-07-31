"""SDK adapter and retry policy.

The transport is deliberately thin — it routes a params dict to the right SDK
method and classifies failures. Everything decision-shaped lives in request.py
so it can be tested without a client.
"""

from __future__ import annotations

import asyncio
import random
from typing import Any, Protocol

import anthropic

from .request import should_stream, uses_beta

# Retried automatically: transient transport and server-side conditions.
# 4xx client errors (bad request, auth, not found) are surfaced immediately —
# retrying them just multiplies the same failure across every record.
_RETRYABLE_STATUS = {408, 409, 429}

# Failures that are a property of the run, not of one record.
_FATAL_STATUS = {401, 403, 404}


class TransportFailure(Exception):
    """A call that exhausted its retries, carrying the attempt count."""

    def __init__(self, cause: BaseException, attempts: int) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.attempts = attempts

    @property
    def kind(self) -> str:
        return self.cause.__class__.__name__


def is_fatal(exc: BaseException) -> bool:
    """True when the failure will hit every record identically.

    Bad credentials, a revoked key, or a nonexistent model are properties of the
    run, not of one record — grinding through the whole input to fail each row
    the same way wastes time and produces a useless results file.
    """
    if isinstance(
        exc,
        (
            anthropic.AuthenticationError,
            anthropic.PermissionDeniedError,
            anthropic.NotFoundError,
        ),
    ):
        return True
    # Match on status too: a generic APIStatusError can reach us from a code
    # path that did not resolve to one of the subclasses above.
    if isinstance(exc, anthropic.APIStatusError):
        if (getattr(exc, "status_code", 0) or 0) in _FATAL_STATUS:
            return True
    # The SDK raises a bare TypeError when no credential source resolves at all.
    return isinstance(exc, TypeError) and "authentication" in str(exc).lower()


def is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (anthropic.APIConnectionError, anthropic.RateLimitError)):
        return True
    if isinstance(exc, anthropic.APIStatusError):
        status = getattr(exc, "status_code", 0) or 0
        return status >= 500 or status in _RETRYABLE_STATUS
    return isinstance(exc, (asyncio.TimeoutError, TimeoutError))


def retry_after_seconds(exc: BaseException) -> float | None:
    """Honor a server-provided `retry-after` rather than guessing a backoff."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    try:
        value = headers.get("retry-after")
    except Exception:  # pragma: no cover - defensive against odd header objects
        return None
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return None


def backoff_delay(attempt: int, *, base: float = 1.0, cap: float = 30.0) -> float:
    """Exponential backoff with full jitter, so retries don't re-collide."""
    ceiling = min(cap, base * (2**attempt))
    return random.uniform(0.0, ceiling)


class Transport(Protocol):
    async def create(self, params: dict[str, Any]) -> Any: ...

    async def count_tokens(self, params: dict[str, Any]) -> int: ...

    async def aclose(self) -> None: ...


class AnthropicTransport:
    """Routes params to the beta or standard endpoint, streaming when needed."""

    def __init__(self, client: Any | None = None, *, sdk_retries: int = 0) -> None:
        # The SDK's own retry layer is switched OFF on purpose. fanout retries in
        # call_with_retry, and stacking the two would multiply rather than cap:
        # --max-retries 3 against an SDK default of 2 means up to 12 attempts,
        # with the SDK's retries invisible to the `attempts` field in the results
        # log. One observable layer is worth more than two hidden ones.
        self._client = client or anthropic.AsyncAnthropic(max_retries=sdk_retries)

    def _messages(self, params: dict[str, Any]) -> Any:
        return self._client.beta.messages if uses_beta(params) else self._client.messages

    async def create(self, params: dict[str, Any]) -> Any:
        messages = self._messages(params)
        if should_stream(params):
            async with messages.stream(**params) as stream:
                return await stream.get_final_message()
        return await messages.create(**params)

    async def count_tokens(self, params: dict[str, Any]) -> int:
        response = await self._client.messages.count_tokens(**params)
        return int(getattr(response, "input_tokens", 0))

    async def aclose(self) -> None:
        close = getattr(self._client, "close", None)
        if close is not None:
            await close()


async def call_with_retry(
    transport: Transport,
    params: dict[str, Any],
    *,
    max_retries: int,
    sleep: Any = asyncio.sleep,
) -> tuple[Any, int]:
    """Call `transport.create`, retrying retryable failures.

    Returns the response and the number of attempts made, so the results log can
    record how much work a row actually cost. Failures are wrapped in a
    TransportFailure carrying the same count.
    """
    for attempt in range(max_retries + 1):
        try:
            return await transport.create(params), attempt + 1
        except BaseException as exc:  # noqa: BLE001 - wrapped below
            if not is_retryable(exc) or attempt == max_retries:
                raise TransportFailure(exc, attempt + 1) from exc
            delay = retry_after_seconds(exc)
            if delay is None:
                delay = backoff_delay(attempt)
            await sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover
