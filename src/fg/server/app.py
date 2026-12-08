"""Composition root of the Diagnostic Server (DD 2.6): every object of the trusted core is
created and wired here, and nowhere else. Tests and the harness call :meth:`ServerApp.build`
with their own source, clock or conversation."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from fg.core.clock import IClock, SimClock, WallClock
from fg.core.config import AppConfig, PathsConfig, load_topology
from fg.core.platform import Platform, current_platform
from fg.core.plugins import PluginRegistry, load_entry_points, load_modules, registry as default_registry
from fg.core.sessionlog import SessionLog
from fg.core.telemetry import ITelemetrySource
from fg.core.topology import RobotTopology
from fg.schemas import Role

from .correction import CorrectionService
from .gateway import IConversation, RemoteConversation, UIGateway
from .records import FaultRecordService
from .recorder import TelemetryRecorder
from .reports import ReportAssembler
from .repository import FindingsStore, SnapshotArchive
from .stage import CheckCatalogue, DiagnosticStage
from .stage.factory import build_catalogue, build_stage
from .tools import PromptBudget, PromptRegistry, RolePolicy, ToolContext, ToolServer, ToolTrace

SOURCES_MODULE = "fg.server.sources"
RUNTIME_FILE = "server.json"
TOKEN_ENV = {Role.ORCHESTRATOR: "FG_ORCHESTRATOR_TOKEN", Role.HARNESS: "FG_HARNESS_TOKEN"}


def load_plugins(cfg: AppConfig) -> None:
    """Built-in adapters, the modules named in the configuration, installed entry points."""
    load_modules([SOURCES_MODULE, *cfg.plugins.modules])
    load_entry_points()


def limit_numeric_threads() -> None:
    """One BLAS/OpenMP thread per worker: results do not depend on the machine (NFR7)."""
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:  # noqa: BLE001 - an optimisation of reproducibility, not a requirement to run
        pass


@dataclass
class ServerApp:
    cfg: AppConfig
    platform: Platform
    paths: PathsConfig
    topology: RobotTopology
    clock: IClock
    source: ITelemetrySource
    recorder: TelemetryRecorder
    catalogue: CheckCatalogue
    stage: DiagnosticStage
    store: FindingsStore
    archive: SnapshotArchive
    records: FaultRecordService
    prompts: PromptRegistry
    trace: ToolTrace
    tools: ToolServer
    assembler: ReportAssembler
    gateway: UIGateway
    log: SessionLog
    session_dir: Path | None
    tokens: dict[Role, str]
    pool: ThreadPoolExecutor | None = None
    corrections: CorrectionService | None = None
    _task: asyncio.Task | None = field(default=None, repr=False)

    @classmethod
    def build(cls, cfg: AppConfig, *, source: ITelemetrySource | None = None, clock: IClock | None = None,
              conversation: IConversation | None = None, session_dir: Path | None = None,
              records_db: Path | None = None, persist: bool = True,
              registry: PluginRegistry | None = None) -> "ServerApp":
        """``persist=False`` keeps findings, records and the log in memory (tests)."""
        reg = registry or default_registry
        platform = current_platform()
        load_plugins(cfg)
        limit_numeric_threads()
        paths = cfg.paths.resolved()
        topology = load_topology(cfg.topology)

        if persist and session_dir is None:
            session_dir = paths.sessions_dir / datetime.now().strftime("%Y%m%d-%H%M%S")
        if not persist:
            session_dir = None
        if session_dir is not None:
            session_dir.mkdir(parents=True, exist_ok=True)
            (session_dir / "config.yaml").write_text(
                yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
        log = SessionLog(session_dir / "log.jsonl" if session_dir else None)

        if clock is None:
            clock = SimClock() if cfg.lockstep else WallClock(rate=float(cfg.source.params.get("speed", 1.0)))
        if source is None:
            source = reg.create("source", cfg.source.kind, clock, topology, paths.episodes_dir)
            source.open(dict(cfg.source.params))
        recorder = TelemetryRecorder(source, cfg.recorder, clock)
        recorder.start()

        prompts = PromptRegistry()
        budget = PromptBudget(prompts, cfg.tools.n_iter)
        trace = ToolTrace(prompts)
        models_dir = paths.models_dir
        catalogue = build_catalogue(cfg, topology, models_dir, reg)
        workers = cfg.stage.workers or min(4, platform.cpu_count())
        pool = ThreadPoolExecutor(workers, thread_name_prefix="fg-check") if workers > 1 else None
        stage = build_stage(cfg, topology, recorder, models_dir=models_dir, budget=budget, pool=pool,
                            registry=reg, catalogue=catalogue)
        archive = SnapshotArchive(session_dir / "snapshots" if session_dir else None, keep=cfg.server.snapshots_kept)
        stage.archive = archive

        store = FindingsStore(session_dir / "findings.sqlite" if session_dir else None)
        checks_of_fault = lambda ft: {n for n, c in catalogue.checks.items() if c.fault_type == ft}  # noqa: E731
        records = FaultRecordService(
            (records_db or paths.records_db) if persist else None, cfg.stage.state_machine,
            cfg.records.t_clear_s, checks_of_fault, recorder.source_time, log)
        store.subscribe(records.on_finding)  # the only path from a finding to a record

        tool_ctx = ToolContext(cfg=cfg, topology=topology, catalogue=catalogue, recorder=recorder, stage=stage,
                               store=store, records=records, prompts=prompts, log=log)
        any_check = next(iter(catalogue.checks.values()), None)
        corrections = CorrectionService(topology, recorder, store, log, reg,
                                        calibration=any_check.ctx.calibration if any_check else None)
        tool_ctx.extras["corrections"] = corrections
        tools = ToolServer(tool_ctx, RolePolicy(cfg.tools.allow), trace, reg)
        assembler = ReportAssembler(cfg, topology, catalogue, store, records, prompts, log, corrections=corrections)
        conversation = conversation or RemoteConversation(cfg.server.conversation_timeout_s)
        gateway = UIGateway(cfg, topology, catalogue, recorder, stage, store, archive, records, assembler,
                            prompts, trace, conversation, log)
        tokens = {role: os.environ.get(env) or secrets.token_urlsafe(24) for role, env in TOKEN_ENV.items()}
        log.append("session", config_hash=cfg.stage_hash(), source=cfg.source.kind, lockstep=cfg.lockstep,
                   platform=platform.name, checks=catalogue.names())
        return cls(cfg, platform, paths, topology, clock, source, recorder, catalogue, stage, store, archive,
                   records, prompts, trace, tools, assembler, gateway, log, session_dir, tokens, pool, corrections)

    # ---- lifecycle -----------------------------------------------------------------------
    async def start(self) -> None:
        """Real-time recording. In lockstep the driver calls :meth:`advance` instead."""
        if not self.cfg.lockstep and self._task is None:
            self._task = asyncio.create_task(self.recorder.run(), name="recorder")

    async def advance(self, t: float) -> None:
        await self.recorder.pump_until(t)

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._task = None
        self.close()

    def close(self) -> None:
        try:
            self.source.close()
        finally:
            if self.pool is not None:
                self.pool.shutdown(wait=False, cancel_futures=True)
            self.log.close()
            self.store.close()
            self.records.close()

    # ---- discovery by the other processes of the same user -------------------------------
    def write_runtime_info(self) -> Path:
        """Where the Orchestrator and the harness find the server and their session token.
        The file is readable by its owner only."""
        info: dict[str, Any] = {"url": self.cfg.server.url, "pid": os.getpid(),
                                "tokens": {role.value: token for role, token in self.tokens.items()},
                                "session_dir": str(self.session_dir) if self.session_dir else None}
        path = self.platform.runtime_dir() / RUNTIME_FILE
        self.platform.write_private(path, json.dumps(info, indent=2))
        return path


def read_runtime_info(platform: Platform | None = None) -> dict | None:
    path = (platform or current_platform()).runtime_dir() / RUNTIME_FILE
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
