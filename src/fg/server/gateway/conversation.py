"""``IConversation``: the narrow interface between the UI Gateway and the Orchestrator.

Besides the MCP session it is the only path between the two processes. The Orchestrator
dials in (WebSocket); if it is not connected the Gateway answers *unavailable* and offers
the structured form, so the trusted core never depends on the agent host (NFR6).
"""

from __future__ import annotations

import asyncio
import itertools
from typing import Any, Awaitable, Callable, Protocol

from pydantic import TypeAdapter

from fg.schemas import ConversationReply, Feedback, Unavailable

_REPLY = TypeAdapter(ConversationReply)


class IConversation(Protocol):
    async def handle(self, prompt: str, token: str, prompt_time: float) -> ConversationReply: ...
    async def revise(self, token: str, feedback: Feedback) -> ConversationReply: ...


class NullConversation:
    """No Orchestrator: every prompt is answered with the structured form."""

    reason = "the Orchestrator is not connected"

    async def handle(self, prompt: str, token: str, prompt_time: float) -> ConversationReply:
        return Unavailable(reason=self.reason)

    async def revise(self, token: str, feedback: Feedback) -> ConversationReply:
        return Unavailable(reason=self.reason)


Send = Callable[[dict], Awaitable[None]]


class RemoteConversation:
    """Server side of the link to the Orchestrator process (request/reply over one socket)."""

    def __init__(self, timeout_s: float) -> None:
        self.timeout_s = timeout_s
        self._send: Send | None = None
        self._pending: dict[int, asyncio.Future] = {}
        self._ids = itertools.count(1)
        self.planner: str | None = None

    @property
    def connected(self) -> bool:
        return self._send is not None

    def attach(self, send: Send, hello: dict | None = None) -> None:
        self._send = send
        self.planner = (hello or {}).get("planner")

    def detach(self) -> None:
        self._send = None
        self.planner = None
        for future in self._pending.values():
            if not future.done():
                future.set_exception(ConnectionError("the Orchestrator disconnected"))
        self._pending.clear()

    def deliver(self, message: dict) -> None:
        """Called by the transport for every message received from the Orchestrator."""
        future = self._pending.pop(message.get("id"), None)
        if future is not None and not future.done():
            future.set_result(message.get("reply"))

    async def _call(self, op: str, **payload: Any) -> ConversationReply:
        if self._send is None:
            return Unavailable(reason=NullConversation.reason)
        call_id = next(self._ids)
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[call_id] = future
        try:
            await self._send({"id": call_id, "op": op, **payload})
            reply = await asyncio.wait_for(future, self.timeout_s)
            return _REPLY.validate_python(reply)
        except asyncio.TimeoutError:
            return Unavailable(reason="the Orchestrator did not answer in time")
        except Exception as exc:  # noqa: BLE001 - anything wrong with the agent host degrades, never fails
            return Unavailable(reason=f"the Orchestrator failed: {type(exc).__name__}")
        finally:
            self._pending.pop(call_id, None)

    async def handle(self, prompt: str, token: str, prompt_time: float) -> ConversationReply:
        return await self._call("handle", prompt=prompt, token=token, prompt_time=prompt_time)

    async def revise(self, token: str, feedback: Feedback) -> ConversationReply:
        return await self._call("revise", token=token, feedback=feedback.model_dump(mode="json"))
