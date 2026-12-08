"""The workbench: the operator interface for recorded tasks.

It walks through the pipeline one step at a time:

1. choose a task recording from the imported ones (optionally with a fault injected into
   it - chosen, or random and hidden - to test the system);
2. the discriminator says whether the recording looks faulty;
3. the orchestrator, with its tools, says which fault and where;
4. evidence, fault records and decisions, exactly as on a live robot.

The standard operator API is served over the recording that is currently open.
"""

from __future__ import annotations

import asyncio

import contextlib
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import fg
from fg.core.config import AppConfig
from fg.core.plugins import load_modules, registry

from .episodes import list_episodes, open_named
from .faults import INJECTORS_MODULE, FaultSpec, _fits, random_fault
from .pipeline import Analysis, Pipeline
from .training import held_out_episodes
from .viewer import depth_bytes, physics_scene, scene


class InjectBody(BaseModel):
    mode: Literal["none", "random", "chosen"] = "none"
    type: str | None = None
    target: str | None = None
    onset: float = Field(3.0, ge=0)
    duration: float | None = None
    params: dict = Field(default_factory=dict)


class AnalysisBody(BaseModel):
    episode: str
    inject: InjectBody = InjectBody()
    seed: int | None = None


class DiagnoseBody(BaseModel):
    prompt: str | None = Field(None, max_length=4000)


class Workbench:
    def __init__(self, cfg: AppConfig, *, planner: str | None = None, llm=None) -> None:
        self.cfg = cfg
        self.pipeline = Pipeline(cfg, planner=planner, llm=llm)
        self.current: Analysis | None = None
        self.history: list[dict] = []
        self.stage = "idle"       # what is happening right now, for the page's live display
        self._rng = np.random.default_rng()
        load_modules([INJECTORS_MODULE])

    # ---- step 1: what can be analysed ----------------------------------------------------
    def recordings(self) -> dict:
        paths = self.pipeline.paths
        held_out = set(held_out_episodes(self.cfg) or [])
        items = []
        for name in list_episodes(paths.episodes_dir):
            meta = open_named(paths.episodes_dir, name).meta
            items.append({"episode": name, "task": meta.get("task", ""), "instruction": meta.get("instruction", ""),
                          "duration_s": round(float(meta.get("duration", 0.0)), 1), "dataset": meta.get("dataset", ""),
                          "held_out": name in held_out})
        return {"recordings": items, "tasks": sorted({i["task"] for i in items if i["task"]}),
                "episodes_dir": str(paths.episodes_dir)}

    def injectors(self) -> dict:
        topology = self.pipeline.topology
        out = []
        for name in registry.names("injector"):
            cls = registry.get("injector", name)
            out.append({"name": name, "fault_type": cls.fault_type, "description": (cls.__doc__ or "").strip(),
                        "defaults": cls.defaults,
                        "targets": [c.id for c in topology.components.values() if _fits(name, cls, c)]})
        return {"injectors": out}

    # ---- steps 2 and 3 ---------------------------------------------------------------------
    async def open(self, body: AnalysisBody) -> dict:
        paths = self.pipeline.paths
        if body.episode not in list_episodes(paths.episodes_dir):
            raise KeyError(body.episode)
        seed = int(self._rng.integers(1 << 30)) if body.seed is None else body.seed
        faults: list[FaultSpec] = []
        if body.inject.mode == "chosen":
            if not body.inject.type or not body.inject.target:
                raise ValueError("a chosen fault needs a type and a target")
            faults = [FaultSpec(type=body.inject.type, target=body.inject.target, onset=body.inject.onset,
                                duration=body.inject.duration, params=body.inject.params)]
        elif body.inject.mode == "random":
            # hidden test: sometimes nothing is injected, so the answer is not known in advance
            rng = np.random.default_rng(seed)
            if rng.random() >= 0.25:
                duration = float(open_named(paths.episodes_dir, body.episode).meta.get("duration", 20.0))
                faults = [random_fault(self.pipeline.topology, rng, duration)]
        await self.close()
        try:
            self.current = await self.pipeline.open(body.episode, faults, seed, progress=self._say)
        finally:
            self.stage = "idle"
        self.current.revealed = body.inject.mode == "chosen"
        self.current.meta["inject_mode"] = body.inject.mode
        self.stage = "screened"
        return self.view()

    def _say(self, stage: str) -> None:
        self.stage = stage

    async def diagnose(self, prompt: str | None) -> dict:
        analysis = self._need()
        self.stage = "diagnosing"
        try:
            await self.pipeline.diagnose(analysis, prompt)
        finally:
            self.stage = "diagnosed"
        return self.view()

    def activity(self) -> dict:
        """What is happening now, and the tool calls of the prompt in progress (or the last one)."""
        trace = []
        if self.current is not None:
            prompts = list(self.current.app.prompts._prompts.values())  # noqa: SLF001 - read-only view
            if prompts:
                trace = [e.model_dump(mode="json", exclude={"args"}) for e in prompts[-1].trace]
        return {"stage": self.stage, "trace": trace}

    def viewer(self) -> dict:
        return scene(self._need(), self.pipeline.paths.data_dir / "assets")

    def physics(self) -> dict:
        return physics_scene(self._need(), self.pipeline.paths.data_dir / "assets")

    def reveal(self) -> dict:
        self._need().revealed = True
        return self.view()

    def view(self) -> dict | None:
        if self.current is None:
            return None
        view = self.current.view()
        view["inject_mode"] = self.current.meta.get("inject_mode", "none")
        return view

    def _need(self) -> Analysis:
        if self.current is None:
            raise LookupError("no recording is open")
        return self.current

    async def close(self) -> None:
        if self.current is not None:
            self.history.append(self.view())
            await self.pipeline.close(self.current)
            self.current = None


def create_workbench_app(workbench: Workbench) -> FastAPI:
    from fg.server.gateway.http import STATIC, operator_routes

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            await workbench.close()

    app = FastAPI(title="FaultGuard-G1 workbench", version=fg.__version__, lifespan=lifespan,
                  docs_url=None, redoc_url=None)

    def current_server():
        if workbench.current is None:
            raise HTTPException(status_code=409, detail="choose a recording first")
        return workbench.current.app

    @app.get("/api/session")
    async def session():
        cfg = workbench.cfg
        return {"version": fg.__version__, "workbench": True, "planner": workbench.pipeline.planner or cfg.orchestrator.planner,
                "discriminator": getattr(workbench.pipeline.discriminator, "kind", None),
                "n_iter": cfg.tools.n_iter, "tau_amb": cfg.stage.tau_amb, "images": cfg.tools.allow_images,
                "tools": list(cfg.tools.allow.get("orchestrator", []))}

    @app.get("/api/recordings")
    async def recordings():
        return workbench.recordings()

    @app.get("/api/injectors")
    async def injectors():
        return workbench.injectors()

    @app.get("/api/analysis")
    async def analysis():
        return {"analysis": workbench.view(), "history": workbench.history[-20:]}

    @app.post("/api/analysis")
    async def open_analysis(body: AnalysisBody):
        try:
            return await workbench.open(body)
        except KeyError:
            raise HTTPException(status_code=404, detail="unknown recording") from None
        except Exception as exc:  # noqa: BLE001 - a bad fault specification is the caller's to fix
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.post("/api/analysis/diagnose")
    async def diagnose(body: DiagnoseBody):
        try:
            return await workbench.diagnose(body.prompt)
        except LookupError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None

    @app.post("/api/analysis/reveal")
    async def reveal():
        try:
            return workbench.reveal()
        except LookupError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None

    @app.get("/api/analysis/activity")
    async def activity():
        return workbench.activity()

    @app.get("/api/viewer")
    async def viewer():
        try:
            return workbench.viewer()
        except LookupError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None

    @app.get("/api/viewer/physics")
    async def viewer_physics():
        """The runs simulated with physics; takes a few seconds the first time."""
        try:
            return await asyncio.to_thread(workbench.physics)
        except LookupError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None

    @app.get("/api/viewer/video")
    async def viewer_video():
        analysis = workbench.current
        file = analysis.folder / "video" / "camera.mp4" if analysis and analysis.folder else None
        if file is None or not file.exists():
            raise HTTPException(status_code=404, detail="this recording has no video (fg episodes fetch --frames)")
        return FileResponse(file, media_type="video/mp4")

    @app.get("/api/viewer/depth")
    async def viewer_depth():
        data = depth_bytes(workbench.current) if workbench.current else None
        if data is None:
            raise HTTPException(status_code=404, detail="this recording has no depth (fg episodes fetch --depth)")
        return Response(content=data, media_type="application/octet-stream")

    app.include_router(operator_routes(current_server))

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    if STATIC.is_dir():
        app.mount("/static", StaticFiles(directory=STATIC), name="static")
    assets = workbench.pipeline.paths.data_dir / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    app.mount("/assets", StaticFiles(directory=assets), name="assets")
    return app
