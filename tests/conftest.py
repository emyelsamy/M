"""Fakes that stand in for the Anthropic SDK so the suite runs without a key."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Callable

import pytest


@dataclass
class FakeUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


@dataclass
class FakeBlock:
    type: str
    text: str = ""


@dataclass
class FakeStopDetails:
    category: str | None = None
    explanation: str | None = None


@dataclass
class FakeMessage:
    content: list[FakeBlock] = field(default_factory=list)
    stop_reason: str = "end_turn"
    model: str = "claude-opus-5"
    usage: FakeUsage = field(default_factory=FakeUsage)
    stop_details: FakeStopDetails | None = None

    @classmethod
    def text(cls, text: str, **kwargs: Any) -> "FakeMessage":
        return cls(content=[FakeBlock("text", text)], **kwargs)


class FakeTransport:
    """Records every params dict it is handed and replays scripted responses."""

    def __init__(
        self,
        responder: Callable[[dict[str, Any], int], Any] | None = None,
        *,
        token_count: int = 100,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self.count_calls: list[dict[str, Any]] = []
        self.closed = False
        self.token_count = token_count
        self._responder = responder or (lambda params, n: FakeMessage.text("ok"))
        self._lock = asyncio.Lock()
        self.max_in_flight = 0
        self._in_flight = 0

    async def create(self, params: dict[str, Any]) -> Any:
        async with self._lock:
            self.calls.append(params)
            index = len(self.calls) - 1
            self._in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self._in_flight)
        try:
            await asyncio.sleep(0)
            result = self._responder(params, index)
            if isinstance(result, BaseException):
                raise result
            return result
        finally:
            async with self._lock:
                self._in_flight -= 1

    async def count_tokens(self, params: dict[str, Any]) -> int:
        self.count_calls.append(params)
        if callable(self.token_count):
            return self.token_count(params)
        return self.token_count

    async def aclose(self) -> None:
        self.closed = True

    @property
    def create_calls(self) -> list[dict[str, Any]]:
        """Calls excluding the max_tokens=0 cache pre-warm."""
        return [c for c in self.calls if c.get("max_tokens", 1) != 0]

    @property
    def prewarm_calls(self) -> list[dict[str, Any]]:
        return [c for c in self.calls if c.get("max_tokens", 1) == 0]


@pytest.fixture
def records_file(tmp_path):
    def build(rows: list[dict[str, Any]], name: str = "input.jsonl"):
        import json

        path = tmp_path / name
        path.write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
        )
        return path

    return build
