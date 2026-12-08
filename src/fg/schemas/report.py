from __future__ import annotations

from typing import Literal

from pydantic import Field

from .common import Model, PlannerKind, RecordState, Verdict
from .conversation import FormDefaults, VisualCheck
from .finding import FaultHypothesis, SampleRange


class Violation(Model):
    kind: Literal["component", "fault_type", "verdict", "number", "finding"]
    text: str
    message: str


class VerdictView(Model):
    """Verdict fields of one finding, copied by the Report Assembler (FR36)."""

    finding_id: str
    component: str
    component_label: str
    region: str | None
    verdict: Verdict
    fault_type: str | None = None
    fault_label: str | None = None
    confidence: float | None = None
    other_hypotheses: list[FaultHypothesis] = Field(default_factory=list)
    coverage: float
    first_suspected_s: float | None = None
    confirmed_s: float | None = None
    record_id: str | None = None
    record_state: RecordState | None = None


class EvidenceRef(Model):
    finding_id: str
    check: str
    explanation: str
    windows_above_conf: int
    windows: int
    sample_ranges: list[SampleRange] = Field(default_factory=list)


class ScopeCheck(Model):
    check: str
    coverage: float
    not_evaluable: dict[str, int] = Field(default_factory=dict)


class ScopeView(Model):
    """What was examined; makes the scope of a negative answer explicit (FR39)."""

    targets: list[str]
    t0: float
    t1: float
    checks: list[ScopeCheck]
    coverage: float
    verdict_counts: dict[str, int]


class ToolTraceEntry(Model):
    seq: int
    tool: str
    args: dict
    ok: bool
    summary: str = ""
    finding_ids: list[str] = Field(default_factory=list)
    error: str | None = None


class VisualCheckView(VisualCheck):
    component: str
    component_label: str


class CorrectionView(Model):
    """The correction step for one finding: what was changed to rebuild the motion without
    the diagnosed fault. Computed by the trusted core from the telemetry, not by the planner."""

    finding_id: str
    component: str
    component_label: str
    fault_type: str
    changes_motion: bool
    method: str
    note: str = ""
    onset_s: float | None = None
    changed_rms_rad: float | None = None
    changed_max_rad: float | None = None
    tracking_error_before_rad: float | None = None
    tracking_error_after_rad: float | None = None


class Report(Model):
    report_id: str
    prompt_token: str
    prompt: str
    verdict_block: list[VerdictView]
    effect: str
    reason: str
    narrative: str
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    # the language model's reading of camera frames, per finding; never part of the verdict
    visual_checks: list[VisualCheckView] = Field(default_factory=list)
    corrections: list[CorrectionView] = Field(default_factory=list)
    scope: ScopeView | None = None
    tool_trace: list[ToolTraceEntry] = Field(default_factory=list)
    composed_by: PlannerKind
    without_language_model: bool = False
    validation: Literal["validated", "revised", "templated"] = "validated"
    violations_logged: int = 0
    missing_context: list[str] = Field(default_factory=list)
    cited_finding_ids: list[str] = Field(default_factory=list)
    record_events: list[str] = Field(default_factory=list)


class Answer(Model):
    """What the operator receives for a prompt."""

    kind: Literal["report", "clarification", "refusal", "unavailable"]
    prompt_token: str
    prompt_time: float
    text: str = ""
    report: Report | None = None
    form_defaults: FormDefaults | None = None
    machine_time_s: float | None = None
    total_time_s: float | None = None
