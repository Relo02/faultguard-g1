from __future__ import annotations

from pydantic import Field

from .common import Model, Verdict

SampleRange = tuple[str, int, int]  # stream, first sequence number, last sequence number


class FaultHypothesis(Model):
    fault_type: str
    confidence: float
    rank: int


class EvidenceItem(Model):
    """Result of one check on one target over the windows of a request."""

    check: str
    fault_type: str
    windows: int
    windows_evaluable: int
    windows_above_susp: int
    windows_above_conf: int
    max_likelihood: float | None
    explanation: str
    sample_ranges: list[SampleRange] = Field(default_factory=list)
    likelihoods: list[float | None] = Field(default_factory=list)


class NotEvaluableItem(Model):
    check: str
    windows: int
    reasons: dict[str, int]


class Finding(Model):
    """The immutable result of a request for one target (FR26, FR27)."""

    finding_id: str
    run_id: str
    component: str
    component_class: str
    region: str | None
    verdict: Verdict
    coverage: float
    first_suspected_s: float | None = None
    confirmed_s: float | None = None
    hypotheses: list[FaultHypothesis] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    not_evaluable: list[NotEvaluableItem] = Field(default_factory=list)
    checks: list[str] = Field(default_factory=list)
    t0: float
    t1: float
    requested_t0: float
    requested_t1: float
    window_s: float
    hop_s: float
    windows: int
    fused: list[float | None] = Field(default_factory=list)
    attributed_to: str | None = None
    notes: list[str] = Field(default_factory=list)
    snapshot_digest: str
    config_hash: str
    code_version: str

    def top(self) -> FaultHypothesis | None:
        return self.hypotheses[0] if self.hypotheses else None

    def compact(self) -> dict:
        """The finding without its per-window series (what tools return by default)."""
        data = self.model_dump(mode="json", exclude={"fused"})
        for item in data["evidence"]:
            item.pop("likelihoods", None)
        return data


class FindingSummary(Model):
    finding_id: str
    component: str
    region: str | None
    verdict: Verdict
    coverage: float
    hypotheses: list[FaultHypothesis] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @classmethod
    def of(cls, f: Finding) -> "FindingSummary":
        return cls(
            finding_id=f.finding_id,
            component=f.component,
            region=f.region,
            verdict=f.verdict,
            coverage=f.coverage,
            hypotheses=f.hypotheses,
            notes=f.notes,
        )


class RunResult(Model):
    run_id: str
    t0: float
    t1: float
    requested_t0: float
    requested_t1: float
    checks: list[str]
    findings: list[Finding]
    notes: list[str] = Field(default_factory=list)
    snapshot_digest: str

    def summary(self) -> "RunSummary":
        counts: dict[str, int] = {}
        for f in self.findings:
            counts[f.verdict.value] = counts.get(f.verdict.value, 0) + 1
        return RunSummary(
            run_id=self.run_id,
            t0=self.t0,
            t1=self.t1,
            checks=self.checks,
            verdict_counts=counts,
            findings=[FindingSummary.of(f) for f in self.findings],
            notes=self.notes,
        )


class RunSummary(Model):
    run_id: str
    t0: float
    t1: float
    checks: list[str]
    verdict_counts: dict[str, int]
    findings: list[FindingSummary]
    notes: list[str] = Field(default_factory=list)
