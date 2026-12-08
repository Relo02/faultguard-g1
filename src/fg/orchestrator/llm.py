"""``ILLMClient``: one model call, independent of the provider (NFR15).

Messages are provider-neutral dictionaries:

* ``{"role": "user", "content": str}``
* ``{"role": "assistant", "content": str, "tool_calls": [LLMToolCall], "raw": Any}`` -
  ``raw`` is whatever the provider returned; an adapter sends it back unchanged so that
  provider-specific blocks (reasoning, signatures) survive the round trip.
* ``{"role": "tool", "results": [{"id", "name", "content": str, "is_error": bool,
  "images": [{"media_type", "data"}]}]}`` - all results of one assistant turn together.

A provider is a class registered with ``@plugin("llm_provider", name)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from fg.schemas import ToolSpec


class LLMError(Exception):
    """Transport error, refusal or a reply that does not have the expected shape (FR53)."""


@dataclass(frozen=True)
class LLMToolCall:
    id: str
    name: str
    args: dict


@dataclass
class LLMReply:
    text: str = ""
    tool_calls: list[LLMToolCall] = field(default_factory=list)
    raw: Any = None

    def as_message(self) -> dict:
        return {"role": "assistant", "content": self.text, "tool_calls": list(self.tool_calls), "raw": self.raw}


class ILLMClient(Protocol):
    async def complete(self, system: str, messages: list[dict], tools: list[ToolSpec],
                       timeout: float) -> LLMReply: ...


Scripted = LLMReply | dict | Exception | Callable[[list[dict]], "LLMReply | dict"]


class StubLLMClient:
    """Replays scripted replies (NFR8). An item is an :class:`LLMReply`, a dictionary
    ``{"text": ..., "tool_calls": [{"name": ..., "args": {...}}]}``, an exception to raise,
    or a function of the messages returning one of the first two."""

    def __init__(self, script: list[Scripted]) -> None:
        self.script = list(script)
        self.calls: list[list[dict]] = []

    async def complete(self, system: str, messages: list[dict], tools: list[ToolSpec],
                       timeout: float) -> LLMReply:
        self.calls.append([dict(m) for m in messages])
        if not self.script:
            raise LLMError("the scripted model has no reply left")
        item = self.script.pop(0)
        if callable(item):
            item = item(messages)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, LLMReply):
            return item
        calls = [LLMToolCall(c.get("id", f"call-{len(self.calls)}-{i}"), c["name"], dict(c.get("args", {})))
                 for i, c in enumerate(item.get("tool_calls", []))]
        return LLMReply(text=item.get("text", ""), tool_calls=calls)
