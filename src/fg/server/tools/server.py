"""ToolServer: authorizes, validates, runs, traces and logs every tool call (FR17)."""

from __future__ import annotations

import time

from pydantic import ValidationError

from fg.core.plugins import PluginRegistry, load_modules, registry as default_registry
from fg.schemas import Role, ToolResult, ToolSpec

from .base import Tool, ToolContext, ToolError, ToolSession
from .policy import RolePolicy, ToolTrace

BUILTIN = "fg.server.tools.builtin"


class ToolServer:
    """Transport-independent core of the MCP Tool Server. ``fg.server.tools.mcp`` binds it
    to the MCP SDK; tests and the lockstep harness call :meth:`handle` directly."""

    def __init__(self, ctx: ToolContext, policy: RolePolicy, trace: ToolTrace,
                 registry: PluginRegistry | None = None) -> None:
        load_modules([BUILTIN])
        reg = registry or default_registry
        self.ctx, self.policy, self.trace = ctx, policy, trace
        named = sorted({name for role in Role for name in policy.tools(role)})
        self.tools: dict[str, Tool] = {name: reg.create("tool", name, ctx) for name in named}

    def specs(self, role: Role) -> list[ToolSpec]:
        return [tool.spec() for name, tool in self.tools.items() if self.policy.allowed(role, name)]

    async def handle(self, role: Role, name: str, arguments: dict | None) -> ToolResult:
        arguments = dict(arguments or {})
        token = arguments.pop("prompt_token", None)
        token = token if isinstance(token, str) else None
        session = ToolSession(Role(role), token)
        tool = self.tools.get(name)
        if tool is None or not self.policy.allowed(session.role, name):
            reason = f"tool {name!r} is not available to role {session.role.value}"
            return self._done(session, name, arguments, ToolResult(ok=False, error=reason), rejected=True)
        try:
            args = tool.input_model.model_validate(arguments)
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'input'}: {e['msg']}" for e in exc.errors())
            return self._done(session, name, arguments, ToolResult(ok=False, error=f"invalid arguments: {problems}"),
                              rejected=True)
        started = time.perf_counter()
        try:
            data = await tool.run(args, session)
        except ToolError as exc:
            return self._done(session, name, arguments, ToolResult(ok=False, error=str(exc)))
        except Exception as exc:  # noqa: BLE001 - a failing tool must not end the session (FR54)
            return self._done(session, name, arguments,
                              ToolResult(ok=False, error=f"tool failed: {type(exc).__name__}"))
        finally:
            prompt = self.ctx.prompts.get(token)
            if prompt is not None:
                prompt.tool_time_s += time.perf_counter() - started
        summary, finding_ids = tool.summarize(args, data)
        if data.get("rejected"):  # a request the Request Validator refused: nothing was executed
            return self._done(session, name, arguments,
                              ToolResult(ok=False, data=data, error=str(data.get("reason", "rejected"))),
                              summary=summary, rejected=True)
        return self._done(session, name, arguments, ToolResult(ok=True, data=data), summary=summary,
                          finding_ids=finding_ids)

    def _done(self, session: ToolSession, name: str, arguments: dict, result: ToolResult, *,
              summary: str = "", finding_ids: list[str] | None = None, rejected: bool = False) -> ToolResult:
        self.trace.record(session.prompt_token, name, arguments, result.ok, summary, finding_ids, result.error)
        self.ctx.log.append("tool_rejected" if rejected else "tool_call", role=session.role.value,
                            prompt_token=session.prompt_token, tool=name, args=arguments, ok=result.ok,
                            summary=summary, finding_ids=finding_ids or [], error=result.error)
        return result
