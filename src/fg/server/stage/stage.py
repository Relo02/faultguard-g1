"""Diagnostic Stage: a pure function of a request, a snapshot and the configuration."""

from __future__ import annotations

import asyncio
from typing import Protocol

from fg.core.config import StageConfig
from fg.core.snapshot import Snapshot
from fg.core.topology import RobotTopology
from fg.schemas import DiagnosticRequest, Rejection, RunResult

from ..recorder import ISnapshotProvider
from .assessment import Assessment
from .catalogue import CheckCatalogue
from .runner import CheckRunner
from .validator import RequestValidator, ValidatedRequest


class IDiagnosticStage(Protocol):
    def run(self, req: DiagnosticRequest, prompt_time: float | None, **options) -> RunResult | Rejection: ...
    async def arun(self, req: DiagnosticRequest, prompt_time: float | None, **options) -> RunResult | Rejection: ...


class DiagnosticStage:
    """Validate, take one snapshot, run the checks, assess, build findings.

    It holds no state between runs and never starts on its own (FR20).
    """

    def __init__(self, validator: RequestValidator, snapshots: ISnapshotProvider, runner: CheckRunner,
                 assess: Assessment, catalogue: CheckCatalogue, topology: RobotTopology, cfg: StageConfig) -> None:
        self.validator, self.snapshots, self.runner = validator, snapshots, runner
        self.assess, self.catalogue, self.topology, self.cfg = assess, catalogue, topology, cfg
        self.archive = None  # optional object with save(run_id, snapshot): makes runs replayable

    def prepare(self, req: DiagnosticRequest, prompt_time: float | None, **options
                ) -> tuple[ValidatedRequest, Snapshot] | Rejection:
        """Validation and snapshot. Must run where the recorder is not being written."""
        vr = self.validator.validate(req, prompt_time, self.snapshots.retained(), **options)
        if isinstance(vr, Rejection):
            return vr
        streams: set[str] = set()
        for cid, checks in vr.plan.items():
            comp = self.topology.component(cid)
            streams.update(comp.streams)
            for name in checks:
                streams.update(self.catalogue.get(name).required_streams(comp))
        imu = self.topology.first("imu")
        if imu is not None:  # optional context of several checks
            streams.update(imu.streams)
        for cid in vr.components:  # neighbours give the coherence context of hybrid checks
            for other in self.topology.component(cid).neighbours:
                streams.update(self.topology.component(other).streams)
        return vr, self.snapshots.snapshot(streams, vr.t0, vr.t1)

    def execute(self, vr: ValidatedRequest, snap: Snapshot) -> RunResult:
        """The deterministic part: depends only on its arguments and the configuration."""
        windows = snap.windows(vr.requested_t0, vr.requested_t1, self.cfg.window_s, self.cfg.hop_s)
        grid = self.runner.run(vr, windows)
        findings = self.assess.assess(grid, vr, snap, windows)
        if self.archive is not None:
            self.archive.save(self.assess.builder.run_id(vr, snap), snap)
        return RunResult(
            run_id=self.assess.builder.run_id(vr, snap),
            t0=vr.t0, t1=vr.t1, requested_t0=vr.requested_t0, requested_t1=vr.requested_t1,
            checks=list(vr.checks), findings=findings, notes=list(vr.notes), snapshot_digest=snap.digest,
        )

    def run(self, req: DiagnosticRequest, prompt_time: float | None, **options) -> RunResult | Rejection:
        prepared = self.prepare(req, prompt_time, **options)
        if isinstance(prepared, Rejection):
            return prepared
        return self.execute(*prepared)

    async def arun(self, req: DiagnosticRequest, prompt_time: float | None, **options) -> RunResult | Rejection:
        """Snapshot on the event loop (recording continues undisturbed), checks in a thread."""
        prepared = self.prepare(req, prompt_time, **options)
        if isinstance(prepared, Rejection):
            return prepared
        return await asyncio.to_thread(self.execute, *prepared)
