"""Composition root of the Orchestrator process (the agent host), and its link to the
UI Gateway. Nothing here imports the Diagnostic Server: the two share only the schemas."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any

from fg.core.config import AppConfig
from fg.core.plugins import PluginRegistry, load_entry_points, load_modules, registry as default_registry
from fg.schemas import ConversationReply, Feedback, Role, Unavailable

from .guard import ActionGuard
from .llm import ILLMClient, LLMError
from .loop import AgentLoop
from .planner import FallbackPlanner, Planner, RuleBasedPlanner
from .time_resolver import TimeResolver
from .tools_client import IToolClient, McpClient

PROVIDERS = ["fg.orchestrator.providers.anthropic", "fg.orchestrator.providers.openai_compatible"]
CONVERSATION_PATH = "/internal/conversation"


@dataclass
class OrchestratorApp:
    cfg: AppConfig
    tools: IToolClient
    planner: Planner
    loop: AgentLoop
    planner_name: str
    llm_error: str | None = None

    @classmethod
    def build(cls, cfg: AppConfig, tools: IToolClient, *, llm: ILLMClient | None = None,
              planner: str | None = None, registry: PluginRegistry | None = None) -> "OrchestratorApp":
        """``llm`` replaces the configured provider (a :class:`StubLLMClient` in tests);
        ``planner`` overrides ``orchestrator.planner`` (``llm`` or ``rule_based``)."""
        reg = registry or default_registry
        load_modules([*PROVIDERS, *cfg.plugins.modules])
        load_entry_points()
        ocfg = cfg.orchestrator
        resolver = TimeResolver(cfg.stage.default_interval_s, cfg.stage.max_interval_s)
        rule_based = RuleBasedPlanner(ocfg, resolver)
        name = planner or ocfg.planner
        chosen: Planner = rule_based
        error = None
        if name != "rule_based":
            try:
                client = llm or reg.create("llm_provider", ocfg.llm.provider, ocfg.llm)
                primary = reg.create("planner", name, ocfg, resolver, client, n_iter=cfg.tools.n_iter)
                chosen = FallbackPlanner(primary, rule_based, ocfg.llm.timeout_s)
            except Exception as exc:  # noqa: BLE001 - without a model the baseline still answers (NFR6)
                error = str(exc) or type(exc).__name__
                chosen = _Unconfigured(rule_based, error)
        loop = AgentLoop(chosen, tools, ActionGuard(), ocfg.max_steps)
        return cls(cfg, tools, chosen, loop, name, error)

    # ---- IConversation -------------------------------------------------------------------
    async def handle(self, prompt: str, token: str, prompt_time: float) -> ConversationReply:
        return await self.loop.handle(prompt, token, prompt_time)

    async def revise(self, token: str, feedback: Feedback) -> ConversationReply:
        return await self.loop.revise(token, feedback)


class _Unconfigured(FallbackPlanner):
    """The model could not be set up (missing package or key): every prompt takes the
    fallback path, so the operator is told and offered the form."""

    def __init__(self, fallback: RuleBasedPlanner, reason: str) -> None:
        super().__init__(fallback, fallback, 0.0)
        self.reason = reason

    async def next_step(self, state):
        return await self._switch(state, state.memo.get("fallback", self.reason))


async def serve(app: OrchestratorApp, server_url: str, token: str, *, retry_s: float = 2.0,
                stop: asyncio.Event | None = None, reconnect: bool = True) -> None:
    """Dial the UI Gateway and answer its ``IConversation`` requests until stopped.
    Reconnects when the server restarts; with ``reconnect=False`` it returns once a
    connection that was established ends (an Orchestrator started by its server)."""
    import websockets

    url = server_url.replace("http://", "ws://").replace("https://", "wss://").rstrip("/") + CONVERSATION_PATH
    stop = stop or asyncio.Event()
    while not stop.is_set():
        try:
            async with websockets.connect(url, additional_headers={"Authorization": f"Bearer {token}"},
                                          max_size=8 * 2**20) as ws:
                await ws.send(json.dumps({"planner": app.planner_name, "model": app.cfg.orchestrator.llm.model,
                                          "llm_error": app.llm_error}))
                tasks: set[asyncio.Task] = set()
                async for raw in ws:
                    task = asyncio.create_task(_answer(app, ws, json.loads(raw)))
                    tasks.add(task)
                    task.add_done_callback(tasks.discard)
            if not reconnect:
                return
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - the server is not up, or went away: try again
            if not reconnect and type(exc).__name__.startswith("ConnectionClosed"):
                return
        try:
            await asyncio.wait_for(stop.wait(), retry_s)
        except asyncio.TimeoutError:
            continue


async def _answer(app: OrchestratorApp, ws: Any, message: dict) -> None:
    try:
        if message.get("op") == "handle":
            reply = await app.handle(message["prompt"], message["token"], float(message["prompt_time"]))
        elif message.get("op") == "revise":
            reply = await app.revise(message["token"], Feedback.model_validate(message["feedback"]))
        else:
            reply = Unavailable(reason="unknown request")
    except Exception as exc:  # noqa: BLE001
        reply = Unavailable(reason=f"the Orchestrator failed ({type(exc).__name__})")
    await ws.send(json.dumps({"id": message.get("id"), "reply": reply.model_dump(mode="json")}))


def mcp_client(server_url: str, token: str) -> McpClient:
    return McpClient(server_url.rstrip("/") + f"/mcp/{Role.ORCHESTRATOR.value}", token)


__all__ = ["OrchestratorApp", "LLMError", "mcp_client", "serve"]
