"""The analysis pipeline of one recording, shared by the workbench and by campaigns:

    recording (optionally with injected faults)
      -> discriminator: faulty or healthy?            (binary, no cause, no location)
      -> if faulty: orchestrator + tools over MCP     (which fault, and where)
      -> grounded report, fault records

Every recording gets its own Diagnostic Server, built by the same composition root as
``fg serve``, fed by a replay of the recording in lockstep. The Orchestrator runs in the
same process but reaches the server only through an MCP session and ``IConversation``,
exactly as it does across processes.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from fg.core.clock import SimClock
from fg.core.config import AppConfig, load_topology
from fg.core.plugins import registry
from fg.schemas import Answer, Finding, Role

from .discriminator import Screening, load_discriminator
from .episodes import areplay_windows, open_named
from .faults import FaultSpec, GroundTruth, inject

FRAMES_KEPT = 2048

PROMPT = ("Something looks wrong with the robot in the last {seconds} seconds. Check the whole robot: "
          "is there a fault, of what kind, and where?")


class _Link:
    """``IConversation`` to an Orchestrator that is created after the server it talks to."""

    orchestrator = None

    async def handle(self, *args):
        return await self.orchestrator.handle(*args)

    async def revise(self, *args):
        return await self.orchestrator.revise(*args)


@dataclass
class Analysis:
    id: str
    episode: str
    meta: dict
    truth: list[GroundTruth]
    screening: Screening | None
    app: object               # ServerApp of this recording
    client: object            # MCP session of the Orchestrator
    t_start: float
    t_end: float
    planner: str
    answers: list[Answer] = field(default_factory=list)
    oracle: list[Finding] = field(default_factory=list)
    revealed: bool = False
    data: object = None       # the recording as analysed (with the injected faults)
    original: object = None   # the recording as imported: known to the harness, never to the orchestrator
    folder: Path | None = None

    @property
    def duration(self) -> float:
        return self.t_end - self.t_start

    def view(self) -> dict:
        """What the operator may see: the ground truth only once revealed."""
        return {
            "id": self.id, "episode": self.episode, "task": self.meta.get("task", ""),
            "instruction": self.meta.get("instruction", ""), "duration_s": round(self.duration, 2),
            "screening": self.screening.as_dict() if self.screening else None,
            "planner": self.planner, "diagnosed": bool(self.answers),
            "answer": self.answers[-1].model_dump(mode="json") if self.answers else None,
            "truth": [t.as_dict() for t in self.truth] if self.revealed else None,
            "injected": (len(self.truth) > 0) if self.revealed else None,
        }


class Pipeline:
    def __init__(self, cfg: AppConfig, *, planner: str | None = None, llm=None, persist: bool = True) -> None:
        # a recording is short: keep all its camera frames, not only the latest few
        recorder = cfg.recorder.model_copy(update={"frames": max(cfg.recorder.frames, FRAMES_KEPT)})
        self.cfg = cfg.model_copy(update={"lockstep": True, "recorder": recorder})
        self.paths = cfg.paths.resolved()
        self.topology = load_topology(cfg.topology)
        self.planner, self.llm, self.persist = planner, llm, persist
        self.discriminator = load_discriminator(cfg, self.topology)
        self._ids = itertools.count(1)

    async def open(self, episode: str, faults: Sequence[FaultSpec] = (), seed: int = 0, *,
                   session_dir: Path | None = None, until: float | None = None, progress=None) -> Analysis:
        """Load the recording, inject, screen it, and record it into a fresh server."""
        import fg.server.sources  # noqa: F401
        from fg.orchestrator import McpClient, OrchestratorApp
        from fg.server.app import ServerApp
        from fg.server.tools.mcp_binding import build_mcp_server

        say = progress or (lambda stage: None)
        say("loading")
        reader = open_named(self.paths.episodes_dir, episode)
        data, truth = inject(reader, list(faults), self.topology, seed)
        screening = None
        say("screening")
        if self.discriminator is not None:
            screening = self.discriminator.screen(episode, await areplay_windows(self.cfg, self.topology, data))
        clock = SimClock()
        source = registry.create("source", "replay", clock, self.topology, self.paths.episodes_dir)
        source.open({"reader": data})
        link = _Link()
        ident = f"a-{next(self._ids):04d}"
        if self.persist and session_dir is None:
            from datetime import datetime
            session_dir = self.paths.sessions_dir / f"{datetime.now():%Y%m%d-%H%M%S}-{ident}"
        app = ServerApp.build(self.cfg, source=source, clock=clock, conversation=link, session_dir=session_dir,
                              records_db=(session_dir / "records.sqlite") if session_dir else None,
                              persist=self.persist)
        client = McpClient(build_mcp_server(app.tools, Role.ORCHESTRATOR))
        link.orchestrator = OrchestratorApp.build(self.cfg, client, llm=self.llm, planner=self.planner)
        say("recording")
        await app.advance((data.t_end if until is None else data.t_start + until) + 0.5)
        app.log.append("analysis", id=ident, episode=episode, task=data.meta.get("task"),
                       screening=screening.as_dict() if screening else None)
        return Analysis(ident, episode, data.meta, truth, screening, app, client, data.t_start, data.t_end,
                        link.orchestrator.planner_name, data=data, original=reader,
                        folder=Path(self.paths.episodes_dir) / episode)

    async def diagnose(self, analysis: Analysis, prompt: str | None = None) -> Answer:
        """Ask the Orchestrator; without a prompt, the standard question after a flag."""
        text = prompt or PROMPT.format(seconds=max(1, int(analysis.app.recorder.source_time() - analysis.t_start)))
        answer = await analysis.app.gateway.on_prompt(text)
        analysis.answers.append(answer)
        return answer

    async def oracle(self, analysis: Analysis) -> list[Finding]:
        """Every check on every component over the whole recording, through the harness role
        of the tool server: what the stage can find at best, independent of any planner."""
        topology, app = self.topology, analysis.app
        targets = [f"region:{r}" for r in topology.regions]
        targets += [c.id for c in topology.components.values() if c.cls == "stream" or c.region is None]
        now = app.recorder.source_time()
        result = await app.tools.handle(Role.HARNESS, "run_diagnosis", {
            "prompt_token": "oracle", "targets": list(dict.fromkeys(targets)),
            "interval": {"end": now, "duration_s": max(1.0, now - analysis.t_start)}, "checks": app.catalogue.names()})
        if not result.ok or result.data.get("rejected"):
            raise RuntimeError(f"oracle request failed: {result.error or result.data.get('reason')}")
        analysis.oracle = [app.store.get(f["finding_id"]) for f in result.data["findings"]]
        return analysis.oracle

    async def close(self, analysis: Analysis) -> None:
        try:
            await analysis.client.close()
        finally:
            analysis.app.close()
