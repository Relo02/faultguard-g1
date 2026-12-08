from __future__ import annotations

from pydantic import Field

from .common import Model, RecordState


class FaultRecordView(Model):
    """A persistent entry for a (component, fault type) pair (FR42-FR47)."""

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
    findings: list[str] = Field(default_factory=list)
    cleared_by_finding: str | None = None
    recurrence_of: str | None = None
    not_reproduced: bool = False
    opened_wall: str | None = None
    decided_wall: str | None = None
