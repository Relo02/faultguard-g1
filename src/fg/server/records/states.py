"""One class per state of the record lifecycle (RASD Table 3.2, transitions R1-R5).

A state object is stateless: it receives the record and returns the name of the transition
it performed (or None). Opening records (R0, R6) is done by the service, because there is
no record yet to delegate to.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass

from fg.schemas import Decision, Finding, RecordState

from .model import FaultRecord, RecordError


@dataclass(frozen=True)
class DecisionContext:
    by: str
    comment: str | None
    at_s: float
    wall: str
    automatic: bool


@dataclass(frozen=True)
class ClearingGuard:
    rho_min: float
    t_clear_s: float


class RecordStateBase(ABC):
    name: RecordState

    def decide(self, r: FaultRecord, decision: Decision, ctx: DecisionContext) -> str:
        raise RecordError(f"record {r.record_id} is {self.name.value}: only CONFIRMED records "
                          f"can be accepted or dismissed")

    def on_confirmed(self, r: FaultRecord, f: Finding) -> str | None:
        return None

    def on_healthy(self, r: FaultRecord, f: Finding, guard: ClearingGuard) -> str | None:
        return None


class Confirmed(RecordStateBase):
    name = RecordState.CONFIRMED

    def decide(self, r: FaultRecord, decision: Decision, ctx: DecisionContext) -> str:
        r.decided_by, r.automatic, r.decided_wall = ctx.by, ctx.automatic, ctx.wall
        if decision is Decision.ACCEPT:  # R1
            r.state, r.acknowledged_at_s = RecordState.ACKNOWLEDGED, ctx.at_s
            if ctx.comment:
                r.comment = ctx.comment
            return "R1"
        r.state, r.dismissed_at_s, r.comment = RecordState.DISMISSED, ctx.at_s, ctx.comment  # R2
        return "R2"

    def on_confirmed(self, r: FaultRecord, f: Finding) -> str | None:  # R4
        r.attach(f.finding_id)
        r.not_reproduced = False
        return "R4"

    def on_healthy(self, r: FaultRecord, f: Finding, guard: ClearingGuard) -> str | None:
        # never cleared before a person has seen it: only marked in the records view
        if f.coverage >= guard.rho_min and f.t1 > r.opened_at_s and not r.not_reproduced:
            r.not_reproduced = True
            return "not_reproduced"
        return None


class Acknowledged(RecordStateBase):
    name = RecordState.ACKNOWLEDGED

    def on_confirmed(self, r: FaultRecord, f: Finding) -> str | None:  # R5
        r.attach(f.finding_id)
        return "R5"

    def on_healthy(self, r: FaultRecord, f: Finding, guard: ClearingGuard) -> str | None:  # R3
        acknowledged = r.acknowledged_at_s if r.acknowledged_at_s is not None else r.opened_at_s
        examined_after = f.t1 - max(f.t0, acknowledged)
        if f.coverage >= guard.rho_min and examined_after + 1e-9 >= guard.t_clear_s:
            r.state, r.cleared_at_s, r.cleared_by_finding = RecordState.CLEARED, f.t1, f.finding_id
            return "R3"
        return None


class Cleared(RecordStateBase):
    name = RecordState.CLEARED


class Dismissed(RecordStateBase):
    name = RecordState.DISMISSED


STATES: dict[RecordState, RecordStateBase] = {
    s.name: s for s in (Confirmed(), Acknowledged(), Cleared(), Dismissed())
}
