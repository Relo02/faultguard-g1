"""HTTP and WebSocket API of the UI Gateway, and the transport of the two links of the
Orchestrator (MCP endpoint per role, ``IConversation`` socket)."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from fastapi import APIRouter, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import fg
from fg.schemas import Decision, IntervalSpec, RecordState, Role

from ..records import RecordError
from ..tools.mcp_binding import build_mcp_server, mcp_asgi_app, mcp_path
from .conversation import RemoteConversation

if TYPE_CHECKING:
    from ..app import ServerApp

STATIC = Path(__file__).parent / "static"
CONVERSATION_PATH = "/internal/conversation"


class PromptBody(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


class FormBody(BaseModel):
    targets: list[str] = Field(min_length=1)
    interval: IntervalSpec = IntervalSpec()
    checks: list[str] = Field(default_factory=list)
    token: str | None = None
    text: str = ""


class DecisionBody(BaseModel):
    decision: Decision
    comment: str | None = Field(None, max_length=2000)
    by: str = "operator"
    automatic: bool = False


def _bearer(headers: list[tuple[bytes, bytes]]) -> str:
    for key, value in headers:
        if key.lower() == b"authorization" and value[:7].lower() == b"bearer ":
            return value[7:].decode("latin-1").strip()
    return ""


class LinkAuth:
    """Pure ASGI middleware: the role of an MCP session is the endpoint it reached with the
    right token. The operator API needs none: the server listens on localhost only."""

    def __init__(self, app, tokens: dict[str, str]) -> None:
        self.app = app
        self.required = tokens  # path prefix -> token

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            path = scope.get("path", "")
            for prefix, token in self.required.items():
                if path == prefix or path.startswith(prefix + "/"):
                    if not hmac.compare_digest(_bearer(scope.get("headers", [])), token):
                        if scope["type"] == "websocket":
                            await send({"type": "websocket.close", "code": 4401})
                        else:
                            await JSONResponse({"detail": "unauthorized"}, status_code=401)(scope, receive, send)
                        return
        await self.app(scope, receive, send)


def operator_routes(get: Callable[[], "ServerApp"]) -> APIRouter:
    """The operator API over whichever server ``get`` returns at the time of the request:
    the one server of ``fg serve``, or the recording currently open in the workbench."""
    router = APIRouter()

    # ---- operator API ----------------------------------------------------------------------
    @router.post("/api/prompts")
    async def prompt(body: PromptBody):
        return (await get().gateway.on_prompt(body.text)).model_dump(mode="json")

    @router.post("/api/form")
    async def form(body: FormBody):
        answer = await get().gateway.on_form(body.targets, body.interval, body.checks, token=body.token, text=body.text)
        return answer.model_dump(mode="json")

    @router.get("/api/form/options")
    async def form_options():
        return get().gateway.form_options()

    @router.get("/api/records")
    async def records(component: str | None = None, state: RecordState | None = None):
        return {"records": get().gateway.list_records(component, state)}

    @router.post("/api/records/{record_id}/decision")
    async def decide(record_id: str, body: DecisionBody, request: Request):
        # only the harness, which proves its role with its token, may mark a decision automatic
        harness = hmac.compare_digest(_bearer(request.scope["headers"]), get().tokens[Role.HARNESS])
        try:
            view = get().gateway.decide(record_id, body.decision, by=body.by if harness else "operator",
                                  comment=body.comment, automatic=body.automatic and harness)
        except RecordError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        return view.model_dump(mode="json")

    @router.get("/api/status")
    async def status():
        return get().gateway.status()

    @router.get("/api/findings/{finding_id}")
    async def finding(finding_id: str):
        found = get().store.get(finding_id)
        if found is None:
            raise HTTPException(status_code=404, detail="unknown finding")
        return found.model_dump(mode="json")

    @router.get("/api/findings/{finding_id}/evidence")
    async def evidence(finding_id: str):
        data = await asyncio.to_thread(get().gateway.evidence, finding_id)
        if data is None:
            raise HTTPException(status_code=404, detail="unknown finding")
        return data

    @router.get("/api/frames")
    async def frames(t0: float | None = None, t1: float | None = None, n: int = 6):
        """Camera frames for the operator's own eyes (this page, not the language model)."""
        chosen = get().recorder.frames(max(1, min(n, 12)), t0, t1)
        return {"frames": [{"source_time_s": round(f.src_ts, 3), "has_image": f.image is not None} for f in chosen]}

    @router.get("/api/frames/at/{source_time}")
    async def frame(source_time: float):
        found = get().recorder.frames(1, source_time - 1e-3, source_time + 1e-3)
        if not found or found[0].image is None:
            raise HTTPException(status_code=404, detail="no image at this time")
        return Response(content=found[0].image, media_type=found[0].media_type)

    @router.get("/api/log")
    async def log(tail: int = 200):
        return {"entries": get().gateway.log_tail(max(1, min(tail, 2000)))}

    @router.get("/api/session")
    async def session():
        return {"version": fg.__version__, "session": get().session_dir.name if get().session_dir else None,
                "source": get().cfg.source.kind, "speed": get().cfg.source.params.get("speed", 1.0),
                "n_iter": get().cfg.tools.n_iter, "tau_amb": get().cfg.stage.tau_amb,
                "planner": get().cfg.orchestrator.planner, "images": get().cfg.tools.allow_images,
                "tools": list(get().cfg.tools.allow.get("orchestrator", []))}

    return router


def create_app(server: "ServerApp") -> FastAPI:
    gateway = server.gateway
    mcp_servers = {role: build_mcp_server(server.tools, role) for role in Role}
    mcp_apps = {role: mcp_asgi_app(mcp_servers[role], role, server.cfg.server.host) for role in Role}

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        async with contextlib.AsyncExitStack() as stack:
            for mcp_server in mcp_servers.values():
                await stack.enter_async_context(mcp_server.session_manager.run())
            await server.start()
            try:
                yield
            finally:
                await server.stop()

    app = FastAPI(title="FaultGuard-G1", version=fg.__version__, lifespan=lifespan,
                  docs_url=None, redoc_url=None)
    for mcp_app in mcp_apps.values():
        app.router.routes.extend(mcp_app.routes)

    app.include_router(operator_routes(lambda: server))

    # ---- push channel of the interface -------------------------------------------------------
    @app.websocket("/ws")
    async def events(ws: WebSocket):
        await ws.accept()
        queue: asyncio.Queue = asyncio.Queue(maxsize=100)

        def push(event: str, data: dict) -> None:
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait({"event": event, **data})

        unsubscribe = gateway.subscribe(push)
        try:
            while True:
                try:
                    message = await asyncio.wait_for(queue.get(), timeout=2.0)
                except asyncio.TimeoutError:
                    message = {"event": "status", "status": gateway.status()}
                await ws.send_json(message)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            unsubscribe()

    # ---- IConversation link: the Orchestrator dials in -----------------------------------------
    @app.websocket(CONVERSATION_PATH)
    async def conversation(ws: WebSocket):
        link = gateway.conversation
        if not isinstance(link, RemoteConversation):
            await ws.close(code=4404)
            return
        await ws.accept()
        if link.connected:  # one agent host at a time
            await ws.close(code=4409)
            return
        try:
            hello = await ws.receive_json()
            link.attach(ws.send_json, hello if isinstance(hello, dict) else None)
            server.log.append("orchestrator_connected", planner=link.planner)
            while True:
                link.deliver(await ws.receive_json())
        except (WebSocketDisconnect, RuntimeError, ValueError):
            pass
        finally:
            link.detach()
            server.log.append("orchestrator_disconnected")

    # ---- single-page interface -----------------------------------------------------------------
    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    if STATIC.is_dir():
        app.mount("/static", StaticFiles(directory=STATIC), name="static")
    assets = server.paths.data_dir / "assets"  # icon font of the interface (fg assets fetch); optional
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    protected = {mcp_path(role): server.tokens[role] for role in Role}
    protected[CONVERSATION_PATH] = server.tokens[Role.ORCHESTRATOR]
    app.add_middleware(LinkAuth, tokens=protected)
    return app
