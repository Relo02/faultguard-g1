"""The fault record entity. Its behaviour is delegated to its state object (State pattern)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from fg.schemas import FaultRecordView, RecordState


class RecordError(Exception):
    """A decision that the lifecycle does not allow (for example, accepting a cleared record)."""


@dataclass
class FaultRecord:
    record_id: str
    component: str
    fault_type: str
    state: RecordState
    opened_at_s: float
    acknowledged_at_s: float | None = None
    cleared_at_s: float | None = None
    dismissed_at_s: float | None = None
    decided_by: str | None = None
    automatic: bool = False
    comment: str | None = None
    findings: list[str] = field(default_factory=list)
    cleared_by_finding: str | None = None
    recurrence_of: str | None = None
    not_reproduced: bool = False
    opened_wall: str | None = None
    decided_wall: str | None = None

    @property
    def open(self) -> bool:
        return self.state in (RecordState.CONFIRMED, RecordState.ACKNOWLEDGED)

    def attach(self, finding_id: str) -> None:
        if finding_id not in self.findings:
            self.findings.append(finding_id)

    def view(self) -> FaultRecordView:
        return FaultRecordView(**asdict(self))

    @classmethod
    def from_view(cls, view: FaultRecordView) -> "FaultRecord":
        return cls(**view.model_dump())
