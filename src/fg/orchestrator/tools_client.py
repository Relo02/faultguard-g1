"""MCP Client: the Orchestrator's only access to the trusted core's capabilities."""

from __future__ import annotations

import asyncio
import json
from contextlib import AsyncExitStack
from typing import Any, Awaitable, Callable, Protocol

from fg.schemas import ToolResult, ToolSpec


class IToolClient(Protocol):
    async def list_tools(self) -> list[ToolSpec]: ...
    async def call(self, name: str, args: dict, prompt_token: str) -> ToolResult: ...


class McpClient:
    """One MCP session with role *orchestrator*; adds the prompt token to every call.

    ``target`` is the URL of the role's endpoint, or an MCP server object (in-process
    session, used by tests)."""

    def __init__(self, target: Any, token: str | None = None) -> None:
        self.target = target
        self.token = token
        self._client = None
        self._specs: list[ToolSpec] | None = None
        self._owner: asyncio.Task | None = None
        self._closing: asyncio.Event | None = None

    async def connect(self) -> None:
        if self._client is not None:
            return
        if self._owner is None:
            self._closing = asyncio.Event()
            ready: asyncio.Future = asyncio.get_running_loop().create_future()
            self._owner = asyncio.create_task(self._hold(ready), name="mcp-session")
            self._ready = ready
        await self._ready

    async def _hold(self, ready: asyncio.Future) -> None:
        """The session lives in one task of its own: MCP sessions must be opened and closed
        by the same task, while calls arrive from whichever task serves a prompt."""
        from mcp import Client
        from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

        try:
            async with AsyncExitStack() as stack:
                target = self.target
                if isinstance(target, str):
                    headers = {"Authorization": f"Bearer {self.token}"} if self.token else None
                    http = await stack.enter_async_context(create_mcp_http_client(headers=headers))
                    target = streamable_http_client(target, http_client=http)
                # no response cache: every call must reach the server and be traced there
                self._client = await stack.enter_async_context(Client(target, cache=None))
                ready.set_result(None)
                await self._closing.wait()
        except BaseException as exc:  # noqa: BLE001 - reported to whoever is connecting
            if not ready.done():
                ready.set_exception(exc if isinstance(exc, Exception) else ConnectionError("connection cancelled"))
            elif not isinstance(exc, asyncio.CancelledError):
                raise
        finally:
            self._client, self._specs = None, None

    async def close(self) -> None:
        owner, self._owner = self._owner, None
        if owner is not None:
            self._closing.set()
            try:
                await owner
            except Exception:  # noqa: BLE001 - closing a broken session
                pass

    async def list_tools(self) -> list[ToolSpec]:
        await self.connect()
        if self._specs is None:
            listed = await self._client.list_tools()
            self._specs = [ToolSpec(name=t.name, description=t.description or "", input_schema=_schema(t.input_schema))
                           for t in listed.tools]
        return self._specs

    async def call(self, name: str, args: dict, prompt_token: str) -> ToolResult:
        await self.connect()
        result = await self._client.call_tool(name, {**args, "prompt_token": prompt_token})
        payload = result.structured_content
        if payload is None:
            text = next((c.text for c in result.content if getattr(c, "type", "") == "text"), "")
            try:
                payload = json.loads(text)
            except ValueError:
                return ToolResult(ok=False, error=text or "the tool returned no structured content")
        try:
            return ToolResult.model_validate(payload)
        except ValueError:
            return ToolResult(ok=False, error="the tool returned an unexpected result")


def _schema(schema: dict) -> dict:
    """The tool schema as the model sees it: the prompt token is added by this client,
    never chosen by the model."""
    out = dict(schema)
    out["properties"] = {k: v for k, v in schema.get("properties", {}).items() if k != "prompt_token"}
    return out


class FunctionToolClient:
    """Adapter over two coroutines; lets a harness or a test supply the tool transport."""

    def __init__(self, list_tools: Callable[[], Awaitable[list[ToolSpec]]],
                 call: Callable[[str, dict, str], Awaitable[ToolResult]]) -> None:
        self._list, self._call = list_tools, call

    async def list_tools(self) -> list[ToolSpec]:
        return await self._list()

    async def call(self, name: str, args: dict, prompt_token: str) -> ToolResult:
        return await self._call(name, args, prompt_token)
