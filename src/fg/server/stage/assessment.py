"""Assessment: fusion, classification, localization, state machine, findings (FR24-FR27)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from fg.core.checks import CheckResult
from fg.core.config import StageConfig, canonical_hash
from fg.core.snapshot import Snapshot, WindowView
from fg.core.topology import Component, RobotTopology
from fg.schemas import EvidenceItem, FaultHypothesis, Finding, NotEvaluableItem, Verdict

from .catalogue import CheckCatalogue
from .classify import FaultClassifier
from .fsm import WindowOutcome, WindowStateMachine
from .fusion import EvidenceFusion
from .runner import ResultGrid
from .validator import ValidatedRequest


@dataclass(frozen=True)
class Location:
    component: str
    region: str | None
    attributed_to: str | None = None
    masked_windows: int = 0


class FaultLocalizer:
    """Lowest-level component and body region; evidence overlapping a communication fault
    of a stream is attributed to the stream, not to the joints and sensors behind it (FR25)."""

    def __init__(self, topology: RobotTopology) -> None:
        self.topology = topology

    def localize(self, c: Component, fused: list[float | None],
                 stream_scores: dict[str, Sequence[float | None]], theta_s: float
                 ) -> tuple[Location, list[float | None]]:
        if c.cls == "stream":
            return Location(c.id, c.region), fused
        masked, blamed = 0, None
        out = list(fused)
        for stream in c.streams:
            sid = self.topology.stream_component(stream)
            scores = stream_scores.get(sid)
            if scores is None:
                continue
            for k, e in enumerate(scores):
                if e is not None and e >= theta_s and out[k] is not None:
                    out[k] = None
                    masked += 1
                    blamed = blamed or sid
        return Location(c.id, c.region, blamed, masked), out


class FindingBuilder:
    """Builds immutable findings whose identifier is a hash of their inputs (NFR7)."""

    def __init__(self, code_version: str, config_hash: str, cfg: StageConfig) -> None:
        self.code_version = code_version
        self.config_hash = config_hash
        self.cfg = cfg

    def run_id(self, vr: ValidatedRequest, snap: Snapshot) -> str:
        return "run-" + canonical_hash([vr.canonical(), snap.digest, self.config_hash, self.code_version], 10)

    def build(self, *, vr: ValidatedRequest, snap: Snapshot, c: Component, location: Location,
              outcome: WindowOutcome, hypotheses: list[FaultHypothesis], evidence: list[EvidenceItem],
              not_evaluable: list[NotEvaluableItem], fused: list[float | None],
              windows: Sequence[WindowView], notes: list[str]) -> Finding:
        run_id = self.run_id(vr, snap)
        return Finding(
            finding_id="fd-" + canonical_hash([run_id, c.id], 10),
            run_id=run_id, component=c.id, component_class=c.cls, region=location.region,
            verdict=outcome.verdict, coverage=round(outcome.coverage, 4),
            first_suspected_s=_end(windows, outcome.first_suspected),
            confirmed_s=_end(windows, outcome.confirmed),
            hypotheses=hypotheses, evidence=evidence, not_evaluable=not_evaluable,
            checks=list(vr.plan[c.id]), t0=vr.t0, t1=vr.t1,
            requested_t0=vr.requested_t0, requested_t1=vr.requested_t1,
            window_s=self.cfg.window_s, hop_s=self.cfg.hop_s, windows=len(windows),
            fused=[None if e is None else round(e, 4) for e in fused],
            attributed_to=location.attributed_to, notes=notes,
            snapshot_digest=snap.digest, config_hash=self.config_hash, code_version=self.code_version,
        )


def _end(windows: Sequence[WindowView], index: int | None) -> float | None:
    return None if index is None else round(windows[index].t1, 4)


class Assessment:
    """Single-threaded, fixed order: streams first (their scores mask dependants), then the
    other components in topology order."""

    def __init__(self, fusion: EvidenceFusion, classifier: FaultClassifier, localizer: FaultLocalizer,
                 fsm: WindowStateMachine, builder: FindingBuilder, catalogue: CheckCatalogue,
                 topology: RobotTopology, cfg: StageConfig) -> None:
        self.fusion, self.classifier, self.localizer = fusion, classifier, localizer
        self.fsm, self.builder, self.catalogue = fsm, builder, catalogue
        self.topology, self.cfg = topology, cfg

    def assess(self, grid: ResultGrid, vr: ValidatedRequest, snap: Snapshot,
               windows: Sequence[WindowView]) -> list[Finding]:
        order = sorted(vr.plan, key=lambda cid: self.topology.component(cid).cls != "stream")
        stream_scores: dict[str, list[float | None]] = {}
        findings: dict[str, Finding] = {}
        for cid in order:
            c = self.topology.component(cid)
            params = self.cfg.state_machine.for_class(c.cls)
            cells = [grid.cells(cid, k) for k in range(grid.n_windows)]
            fused = [self.fusion.fuse(row) for row in cells]
            if c.cls == "stream":
                stream_scores[cid] = fused
            location, fused = self.localizer.localize(c, fused, stream_scores, params.theta_s)
            outcome = self.fsm.evaluate(fused, params)
            hypotheses = [] if outcome.verdict is Verdict.HEALTHY else self.classifier.rank(cells, fused, params.theta_s)
            notes = []
            if location.attributed_to:
                notes.append(f"{location.masked_windows} windows not evaluated for this component: "
                             f"communication fault attributed to {location.attributed_to}")
            evidence, not_evaluable = self._evidence(cid, vr, grid, fused, params.theta_s, params.theta_c)
            for item in not_evaluable:
                failed = sum(n for reason, n in item.reasons.items() if reason.startswith(("check error", "timeout")))
                if failed:
                    notes.append(f"check {item.check} failed or timed out in {failed} windows")
            findings[cid] = self.builder.build(
                vr=vr, snap=snap, c=c, location=location, outcome=outcome, hypotheses=hypotheses,
                evidence=evidence, not_evaluable=not_evaluable, fused=fused, windows=windows, notes=notes,
            )
        return [findings[cid] for cid in vr.plan]

    def _evidence(self, cid: str, vr: ValidatedRequest, grid: ResultGrid, fused: list[float | None],
                  theta_s: float, theta_c: float) -> tuple[list[EvidenceItem], list[NotEvaluableItem]]:
        evidence, missing = [], []
        for name in vr.plan[cid]:
            column: list[CheckResult] = grid.column(name, cid)
            # a window masked by the localizer does not count as evidence for this component
            usable = [r for k, r in enumerate(column) if r.likelihood is not None and fused[k] is not None]
            reasons: dict[str, int] = {}
            for k, r in enumerate(column):
                if r.likelihood is None:
                    reasons[r.not_evaluable or "unknown"] = reasons.get(r.not_evaluable or "unknown", 0) + 1
                elif fused[k] is None:
                    reasons["attributed to stream"] = reasons.get("attributed to stream", 0) + 1
            if reasons:
                missing.append(NotEvaluableItem(check=name, windows=sum(reasons.values()), reasons=reasons))
            best = max(usable, key=lambda r: (r.likelihood, -r.window), default=None)
            supporting = [r for r in usable if r.likelihood >= theta_c] or usable
            evidence.append(EvidenceItem(
                check=name, fault_type=self.catalogue.get(name).fault_type,
                windows=len(column), windows_evaluable=len(usable),
                windows_above_susp=sum(r.likelihood >= theta_s for r in usable),
                windows_above_conf=sum(r.likelihood >= theta_c for r in usable),
                max_likelihood=None if best is None else round(best.likelihood, 4),
                explanation=best.explanation if best else (column[0].explanation if column else ""),
                sample_ranges=_merge_ranges(supporting),
                likelihoods=[None if (r.likelihood is None or fused[k] is None) else round(r.likelihood, 4)
                             for k, r in enumerate(column)],
            ))
        return evidence, missing


def _merge_ranges(results: Sequence[CheckResult]) -> list[tuple[str, int, int]]:
    merged: dict[str, list[int]] = {}
    for r in results:
        for stream, first, last in r.sample_ranges:
            span = merged.setdefault(stream, [first, last])
            span[0], span[1] = min(span[0], first), max(span[1], last)
    return [(stream, lo, hi) for stream, (lo, hi) in sorted(merged.items())]
