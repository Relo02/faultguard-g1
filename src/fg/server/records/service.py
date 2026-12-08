"""Applies findings and decisions to fault records and persists them (FR42-FR47)."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Protocol

from fg.core.config import StateMachineConfig
from fg.core.sessionlog import SessionLog
from fg.schemas import Decision, FaultRecordView, Finding, RecordState, Verdict

from .model import FaultRecord, RecordError
from .states import STATES, ClearingGuard, DecisionContext

GENERIC_FAULT = "unclassified_anomaly"
Listener = Callable[[FaultRecordView, str], None]


class IFaultRecords(Protocol):
    def on_finding(self, f: Finding) -> list[str]: ...
    def decide(self, record_id: str, decision: Decision, by: str, comment: str | None = None) -> FaultRecordView: ...
    def query(self, component: str | None = None, state: RecordState | None = None) -> list[FaultRecordView]: ...


class FaultRecordService:
    """Only findings and decisions cause transitions. ``decide`` is reachable only from
    the UI Gateway and the harness; no tool calls it (FR46)."""

    def __init__(self, path: Path | None, state_machine: StateMachineConfig, t_clear_s: float,
                 checks_of_fault: Callable[[str], set[str]], now: Callable[[], float | None],
                 log: SessionLog | None = None) -> None:
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path) if path else ":memory:", check_same_thread=False)
        self._lock = threading.RLock()
        self._state_machine = state_machine
        self._t_clear = t_clear_s
        self._checks_of_fault = checks_of_fault
        self._now = now
        self._log = log
        self._listeners: list[Listener] = []
        self._events: dict[str, list[str]] = {}
        with self._lock, self._db:
            self._db.execute("CREATE TABLE IF NOT EXISTS records (seq INTEGER PRIMARY KEY AUTOINCREMENT, "
                             "record_id TEXT UNIQUE, component TEXT, fault_type TEXT, state TEXT, body TEXT NOT NULL)")

    def subscribe(self, listener: Listener) -> None:
        self._listeners.append(listener)

    # ---- findings ----------------------------------------------------------------------
    def on_finding(self, f: Finding) -> list[str]:
        """Apply one finding; returns the transitions it caused (also kept per finding)."""
        with self._lock:
            if f.finding_id in self._events:  # the same finding delivered again changes nothing
                return []
            events: list[str] = []
            if f.verdict is Verdict.CONFIRMED:
                events = self._confirmed(f)
            elif f.verdict is Verdict.HEALTHY:
                events = self._healthy(f)
            self._events[f.finding_id] = events
            return events

    def _confirmed(self, f: Finding) -> list[str]:
        top = f.top()
        fault_type = top.fault_type if top else GENERIC_FAULT
        history = self._load(component=f.component, fault_type=fault_type)
        last = history[-1] if history else None
        if last is not None and last.open:
            transition = STATES[last.state].on_confirmed(last, f)  # R4, R5
            return [self._save(last, transition, f.finding_id)] if transition else []
        record = FaultRecord(
            record_id=self._next_id(), component=f.component, fault_type=fault_type,
            state=RecordState.CONFIRMED,
            opened_at_s=f.confirmed_s if f.confirmed_s is not None else f.t1,
            findings=[f.finding_id], recurrence_of=last.record_id if last else None,  # R6 when set
            opened_wall=_wall(),
        )
        return [self._save(record, "R6" if last else "R0", f.finding_id, new=True)]

    def _healthy(self, f: Finding) -> list[str]:
        guard = ClearingGuard(self._state_machine.for_class(f.component_class).rho_min, self._t_clear)
        events = []
        for record in self._load(component=f.component):
            if not record.open or not (self._checks_of_fault(record.fault_type) & set(f.checks)):
                continue  # the request did not include the check of this fault type (FR44)
            transition = STATES[record.state].on_healthy(record, f, guard)
            if transition:
                events.append(self._save(record, transition, f.finding_id))
        return events

    def events_for(self, finding_ids: list[str]) -> list[str]:
        with self._lock:
            return [e for fid in finding_ids for e in self._events.get(fid, [])]

    # ---- decisions ---------------------------------------------------------------------
    def decide(self, record_id: str, decision: Decision, by: str, comment: str | None = None,
               *, automatic: bool = False) -> FaultRecordView:
        with self._lock:
            record = self._get(record_id)
            if record is None:
                raise RecordError(f"unknown record {record_id!r}")
            now = self._now()
            ctx = DecisionContext(by=by, comment=comment or None, at_s=now if now is not None else record.opened_at_s,
                                  wall=_wall(), automatic=automatic)
            transition = STATES[record.state].decide(record, Decision(decision), ctx)
            self._save(record, transition, None)
            return record.view()

    # ---- queries -----------------------------------------------------------------------
    def query(self, component: str | None = None, state: RecordState | None = None) -> list[FaultRecordView]:
        with self._lock:
            return [r.view() for r in self._load(component=component, state=state)]

    def get(self, record_id: str) -> FaultRecordView | None:
        with self._lock:
            record = self._get(record_id)
            return record.view() if record else None

    def current(self, component: str, fault_type: str | None) -> FaultRecordView | None:
        """The latest record of a pair (what a report shows next to its verdict)."""
        with self._lock:
            history = self._load(component=component, fault_type=fault_type or GENERIC_FAULT)
            return history[-1].view() if history else None

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # ---- persistence -------------------------------------------------------------------
    def _load(self, component: str | None = None, fault_type: str | None = None,
              state: RecordState | None = None) -> list[FaultRecord]:
        sql, args = "SELECT body FROM records WHERE 1=1", []
        for column, value in (("component", component), ("fault_type", fault_type),
                              ("state", state.value if state else None)):
            if value is not None:
                sql += f" AND {column} = ?"
                args.append(value)
        rows = self._db.execute(sql + " ORDER BY seq", args).fetchall()
        return [FaultRecord.from_view(FaultRecordView.model_validate_json(r[0])) for r in rows]

    def _get(self, record_id: str) -> FaultRecord | None:
        row = self._db.execute("SELECT body FROM records WHERE record_id = ?", (record_id,)).fetchone()
        return FaultRecord.from_view(FaultRecordView.model_validate_json(row[0])) if row else None

    def _next_id(self) -> str:
        n = self._db.execute("SELECT COALESCE(MAX(seq), 0) FROM records").fetchone()[0]
        return f"rec-{n + 1:04d}"

    def _save(self, record: FaultRecord, transition: str, finding_id: str | None, new: bool = False) -> str:
        view = record.view()
        with self._db:
            if new:
                self._db.execute("INSERT INTO records (record_id, component, fault_type, state, body) VALUES (?, ?, ?, ?, ?)",
                                 (view.record_id, view.component, view.fault_type, view.state.value, view.model_dump_json()))
            else:
                self._db.execute("UPDATE records SET state = ?, body = ? WHERE record_id = ?",
                                 (view.state.value, view.model_dump_json(), view.record_id))
        event = f"{view.record_id} {transition} {view.state.value}"
        if self._log is not None:
            self._log.append("record_transition", record_id=view.record_id, transition=transition,
                             state=view.state.value, component=view.component, fault_type=view.fault_type,
                             finding_id=finding_id, by=view.decided_by if finding_id is None else None,
                             automatic=view.automatic if finding_id is None else None,
                             recurrence_of=view.recurrence_of)
        for listener in self._listeners:
            listener(view, transition)
        return event


def _wall() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
