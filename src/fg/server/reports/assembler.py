"""Report Assembler (FR35-FR41): the only author of the verdict fields of a report."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from fg.core.config import AppConfig, canonical_hash
from fg.core.sessionlog import SessionLog
from fg.core.topology import RobotTopology
from fg.schemas import (
    Draft, EvidenceRef, Finding, PlannerKind, Report, ScopeCheck, ScopeView, Verdict, VerdictView, Violation,
)
from fg.schemas.report import VisualCheckView
from fg.schemas.tools import FRAMES_WITH_IMAGES

from .grounding import Grounds, GroundingValidator
from .template import TemplateRenderer, top_evidence
from .vocabulary import Vocabulary

if TYPE_CHECKING:
    from ..records import FaultRecordService
    from ..repository import FindingsStore
    from ..stage import CheckCatalogue
    from ..tools import PromptRegistry

_ORDER = {Verdict.CONFIRMED: 0, Verdict.SUSPECTED: 1, Verdict.INCONCLUSIVE: 2, Verdict.HEALTHY: 3}


@dataclass
class Assembly:
    """Either a report, or the violations of a draft that may still be revised."""

    report: Report | None = None
    violations: list[Violation] = field(default_factory=list)


class IReportAssembler(Protocol):
    def assemble(self, draft: Draft, token: str, *, final: bool = False, revised: bool = False) -> Assembly: ...
    def templated(self, token: str, **options) -> Report: ...


class ReportAssembler:
    """Reads findings from the Repository; never calls the Orchestrator.

    The verdict block holds the latest finding of every component examined for the prompt
    whose verdict is not HEALTHY, whether or not the draft cites it, plus the cited ones:
    a draft can add explanation but cannot leave a fault out."""

    def __init__(self, cfg: AppConfig, topology: RobotTopology, catalogue: "CheckCatalogue",
                 store: "FindingsStore", records: "FaultRecordService", prompts: "PromptRegistry",
                 log: SessionLog, corrections=None) -> None:
        self.corrections = corrections
        self.cfg, self.topology, self.catalogue = cfg, topology, catalogue
        self.store, self.records, self.prompts, self.log = store, records, prompts, log
        self.vocabulary = Vocabulary(topology, catalogue.fault_types.values(), cfg.reports.foreign_terms)
        self.validator = GroundingValidator(self.vocabulary)
        self.renderer = TemplateRenderer(topology, catalogue)
        self._fault_of_check = {name: check.fault_type for name, check in catalogue.checks.items()}

    # ---- IReportAssembler --------------------------------------------------------------
    def assemble(self, draft: Draft, token: str, *, final: bool = False, revised: bool = False) -> Assembly:
        examined = self._examined(token)
        by_id = {f.finding_id: f for f in self.store.by_prompt(token)}
        violations = [Violation(kind="finding", text=fid, message=f"finding {fid} was not produced for this prompt")
                      for fid in dict.fromkeys(draft.cited_finding_ids) if fid not in by_id]
        cited = [by_id[fid] for fid in dict.fromkeys(draft.cited_finding_ids) if fid in by_id]
        shown = self._shown(examined, cited)
        if draft.use_template:
            return Assembly(self._report(token, shown, examined, draft, self._templated_text(shown, examined),
                                         "templated", 0))
        violations += self.validator.check([draft.effect, draft.reason, draft.narrative],
                                           self._grounds(shown, examined, token))
        self.log.append("validation", prompt_token=token, attempt=2 if revised or final else 1,
                        ok=not violations, violations=[v.model_dump() for v in violations])
        if not violations:
            text = (draft.effect.strip(), draft.reason.strip(), draft.narrative.strip())
            if not any(text):
                text = self._templated_text(shown, examined)
            return Assembly(self._report(token, shown, examined, draft, text,
                                         "revised" if revised or final else "validated", 0))
        if not final:
            return Assembly(violations=violations)
        return Assembly(self._report(token, shown, examined, draft, self._templated_text(shown, examined),
                                     "templated", len(violations)), violations)

    def templated(self, token: str, *, composed_by: PlannerKind = PlannerKind.STRUCTURED_FORM,
                  without_language_model: bool = True, missing_context: list[str] | None = None) -> Report:
        examined = self._examined(token)
        shown = self._shown(examined, [])
        draft = Draft(composed_by=composed_by, use_template=True, missing_context=missing_context or [])
        return self._report(token, shown, examined, draft, self._templated_text(shown, examined), "templated", 0,
                            without_language_model=without_language_model)

    # ---- selection ---------------------------------------------------------------------
    def _examined(self, token: str) -> list[Finding]:
        """The latest finding of every component examined for the prompt, in topology order."""
        latest: dict[str, Finding] = {}
        for f in self.store.by_prompt(token):
            latest[f.component] = f
        return [latest[cid] for cid in self.topology.sorted(latest)]

    def _shown(self, examined: list[Finding], cited: list[Finding]) -> list[Finding]:
        chosen = {f.finding_id: f for f in examined if f.verdict is not Verdict.HEALTHY}
        current = {f.finding_id for f in examined}
        for f in cited:  # a cited finding superseded by a later request of the prompt is not shown
            if f.finding_id in current:
                chosen[f.finding_id] = f
        rank = {f.finding_id: i for i, f in enumerate(examined)}
        return sorted(chosen.values(), key=lambda f: (
            _ORDER[f.verdict], -(f.top().confidence if f.top() else 0.0), rank[f.finding_id]))

    def _grounds(self, shown: list[Finding], examined: list[Finding], token: str) -> Grounds:
        prompt = self.prompts.get(token)
        params = self.cfg.stage.state_machine.default
        extra = [params.theta_s, params.theta_c, params.theta_h, float(params.k_c), float(params.k_h),
                 self.cfg.stage.window_s, self.cfg.stage.hop_s, self.cfg.stage.tau_amb]
        return Grounds.build(shown, self.topology, self._fault_of_check, self.vocabulary,
                             prompt=prompt.text if prompt else "",
                             prompt_time=prompt.prompt_time if prompt else None, extra_numbers=extra,
                             examined=examined)

    def _templated_text(self, shown: list[Finding], examined: list[Finding]) -> tuple[str, str, str]:
        return (self.renderer.effect(shown), self.renderer.reason(shown), self.renderer.narrative(shown, examined))

    # ---- construction ------------------------------------------------------------------
    def _verdict_view(self, f: Finding) -> VerdictView:
        top = f.top()
        record = None
        if f.verdict is Verdict.CONFIRMED:
            record = self.records.current(f.component, top.fault_type if top else None)
        return VerdictView(
            finding_id=f.finding_id, component=f.component, component_label=self.topology.label(f.component),
            region=f.region, verdict=f.verdict,
            fault_type=top.fault_type if top else None,
            fault_label=self.catalogue.fault_label(top.fault_type) if top else None,
            confidence=top.confidence if top else None,
            other_hypotheses=[h for h in f.hypotheses[1:] if h.confidence > self.cfg.stage.tau_amb],
            coverage=f.coverage, first_suspected_s=f.first_suspected_s, confirmed_s=f.confirmed_s,
            record_id=record.record_id if record else None, record_state=record.state if record else None,
        )

    def _evidence(self, shown: list[Finding]) -> list[EvidenceRef]:
        refs = []
        for f in shown:
            if f.verdict not in (Verdict.CONFIRMED, Verdict.SUSPECTED):
                continue
            best = top_evidence(f)
            for e in f.evidence:
                if e is best or e.windows_above_conf > 0:
                    refs.append(EvidenceRef(finding_id=f.finding_id, check=e.check, explanation=e.explanation,
                                            windows_above_conf=e.windows_above_conf, windows=e.windows,
                                            sample_ranges=e.sample_ranges))
        return refs

    def _scope(self, examined: list[Finding]) -> ScopeView | None:
        if not examined:
            return None
        totals: dict[str, list[int]] = {}
        reasons: dict[str, dict[str, int]] = {}
        for f in examined:
            for e in f.evidence:
                t = totals.setdefault(e.check, [0, 0])
                t[0] += e.windows_evaluable
                t[1] += e.windows
            for item in f.not_evaluable:
                bucket = reasons.setdefault(item.check, {})
                for reason, n in item.reasons.items():
                    bucket[reason] = bucket.get(reason, 0) + n
        counts: dict[str, int] = {}
        for f in examined:
            counts[f.verdict.value] = counts.get(f.verdict.value, 0) + 1
        return ScopeView(
            targets=[f.component for f in examined],
            t0=min(f.t0 for f in examined), t1=max(f.t1 for f in examined),
            checks=[ScopeCheck(check=name, coverage=round(t[0] / t[1], 4) if t[1] else 0.0,
                               not_evaluable=reasons.get(name, {}))
                    for name, t in ((n, totals[n]) for n in self.catalogue.sorted(totals))],
            coverage=round(sum(f.coverage for f in examined) / len(examined), 4),
            verdict_counts=counts,
        )

    def _visual(self, draft: Draft, shown: list[Finding], trace: list) -> list[VisualCheckView]:
        """The draft's camera remarks about findings of this report, kept only if pictures
        were really delivered for this prompt. One per finding."""
        if not draft.visual_checks:
            return []
        if not any(e.tool == "get_recent_frames" and e.ok and e.summary.endswith(FRAMES_WITH_IMAGES) for e in trace):
            self.log.append("visual_checks_dropped", reason="no camera image was delivered for this prompt",
                            count=len(draft.visual_checks))
            return []
        by_id = {f.finding_id: f for f in shown}
        out: dict[str, VisualCheckView] = {}
        for check in draft.visual_checks:
            f = by_id.get(check.finding_id)
            if f is not None and check.finding_id not in out:
                out[check.finding_id] = VisualCheckView(**check.model_dump(), component=f.component,
                                                        component_label=self.topology.label(f.component))
        return list(out.values())

    def _report(self, token: str, shown: list[Finding], examined: list[Finding], draft: Draft,
                text: tuple[str, str, str], validation: str, violations: int, *,
                without_language_model: bool | None = None) -> Report:
        prompt = self.prompts.get(token)
        trace = list(prompt.trace) if prompt else []
        effect, reason, narrative = text
        ids = [f.finding_id for f in shown]
        report = Report(
            report_id="rep-" + canonical_hash([token, ids, effect, reason, narrative, validation], 10),
            prompt_token=token, prompt=prompt.text if prompt else "",
            verdict_block=[self._verdict_view(f) for f in shown],
            effect=effect, reason=reason, narrative=narrative,
            evidence_refs=self._evidence(shown),
            visual_checks=[] if validation == "templated" else self._visual(draft, shown, trace),
            corrections=[c.view for c in (self.corrections.for_prompt(token) if self.corrections else [])
                         if c.view.finding_id in ids], scope=self._scope(examined), tool_trace=trace,
            composed_by=draft.composed_by,
            without_language_model=(draft.composed_by is not PlannerKind.LLM_VLM
                                    if without_language_model is None else without_language_model),
            validation=validation, violations_logged=violations,
            missing_context=list(draft.missing_context), cited_finding_ids=ids,
            record_events=self.records.events_for([f.finding_id for f in examined]),
        )
        self.log.append("report", prompt_token=token, report=report.model_dump(mode="json"))
        return report
