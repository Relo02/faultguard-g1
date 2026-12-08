"""Runs repairs for findings and keeps the corrected signals for the report and the viewer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from fg.core.plugins import PluginRegistry
from fg.core.plugins import registry as default_registry
from fg.core.sessionlog import SessionLog
from fg.core.topology import RobotTopology
from fg.schemas import Finding, Verdict
from fg.schemas.report import CorrectionView

from .base import RepairInput, command_model

if TYPE_CHECKING:
    from ..recorder import ISnapshotProvider
    from ..repository import FindingsStore

MAX_PROMPTS = 64


@dataclass
class Correction:
    view: CorrectionView
    t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    original: np.ndarray = field(default_factory=lambda: np.zeros(0))
    corrected: np.ndarray | None = None


class CorrectionService:
    def __init__(self, topology: RobotTopology, recorder: "ISnapshotProvider", store: "FindingsStore",
                 log: SessionLog, registry: PluginRegistry | None = None, calibration=None) -> None:
        self.calibration = calibration
        self.topology, self.recorder, self.store, self.log = topology, recorder, store, log
        self.registry = registry or default_registry
        self._by_prompt: dict[str, dict[str, Correction]] = {}

    # ---- queries -------------------------------------------------------------------------
    def for_prompt(self, token: str | None) -> list[Correction]:
        return list(self._by_prompt.get(token or "", {}).values())

    def latest(self) -> tuple[str | None, list[Correction]]:
        for token in reversed(self._by_prompt):
            return token, list(self._by_prompt[token].values())
        return None, []

    # ---- simulate ------------------------------------------------------------------------
    def simulate(self, token: str, finding_ids: list[str] | None = None) -> list[Correction]:
        """Correct the findings named, or every CONFIRMED finding of the prompt. A suspicion
        is not corrected by default: it is not evidence enough to change a joint's motion."""
        latest: dict[str, Finding] = {}
        for f in self.store.by_prompt(token):
            latest[f.component] = f
        if finding_ids:
            by_id = {f.finding_id: f for f in self.store.by_prompt(token)}
            unknown = [i for i in finding_ids if i not in by_id]
            if unknown:
                raise KeyError(unknown[0])
            chosen = [by_id[i] for i in dict.fromkeys(finding_ids)]
        else:
            chosen = [f for f in latest.values() if f.verdict is Verdict.CONFIRMED]
        done = self._by_prompt.setdefault(token, {})
        out = []
        for f in chosen:
            if f.top() is None:
                continue
            correction = self._one(f)
            done[f.component] = correction
            out.append(correction)
        while len(self._by_prompt) > MAX_PROMPTS:
            self._by_prompt.pop(next(iter(self._by_prompt)))
        self.log.append("correction", prompt_token=token, corrections=[c.view.model_dump(mode="json") for c in out])
        return out

    def _one(self, f: Finding) -> Correction:
        fault = f.top().fault_type
        c = self.topology.component(f.component)

        def view(**fields) -> CorrectionView:
            return CorrectionView(finding_id=f.finding_id, component=c.id, component_label=self.topology.label(c.id),
                                  fault_type=fault, **fields)

        if not self.registry.has("repair", fault):
            return Correction(view(changes_motion=False, method="no correction",
                                   note=f"no repair is registered for the fault type {fault}"))
        repair = self.registry.create("repair", fault)
        angle = c.signals.get("angle")
        if not repair.kinematic or angle is None:
            result = repair.apply(RepairInput(c, np.zeros(0), np.zeros(0), None, f.t0, 1.0, fault))
            if result.corrected is not None:  # a kinematic repair on something that is not a joint
                result.corrected, result.note = None, "the component is not a joint"
            return Correction(view(changes_motion=False, method=result.method, note=result.note))
        retained = self.recorder.retained()
        t0, t1 = retained if retained else (f.t0, f.t1)
        command = c.signals.get("command")
        snapshot = self.recorder.snapshot([angle.stream] + ([command.stream] if command else []), t0, t1)
        t, measured = _series(snapshot.slices.get(angle.stream), angle.channel)
        if len(t) < 8:
            return Correction(view(changes_motion=False, method="no correction", note="too little telemetry of this joint"))
        target = None
        if command is not None:
            tc, u = _series(snapshot.slices.get(command.stream), command.channel)
            if len(tc) >= 8:
                target = np.interp(t, tc, u)
        rate = (len(t) - 1) / max(t[-1] - t[0], 1e-6)
        first = f.first_suspected_s if f.first_suspected_s is not None else f.t0 + f.window_s
        onset = max(float(t[0]), first - f.window_s - 0.5)
        cal = self.calibration

        def nominal(key: str, default: float | None = None) -> float | None:
            value = cal.get(c, key, float("nan")) if cal is not None else float("nan")
            return default if value != value else value

        data = RepairInput(c, t, measured, target, onset, rate, fault, nominal=nominal)
        result = repair.apply(data)
        if result.corrected is None:
            return Correction(view(changes_motion=False, method=result.method, note=result.note, onset_s=round(onset, 3)))
        change = result.corrected - measured
        fields = {"changes_motion": True, "method": result.method, "note": result.note, "onset_s": round(onset, 3),
                  "changed_rms_rad": round(float(np.sqrt(np.mean(change ** 2))), 4),
                  "changed_max_rad": round(float(np.max(np.abs(change))), 4)}
        if target is not None:  # how well each run follows the command, lag and offset of this joint removed
            lag, bias = command_model(data)
            expected = np.interp(t - lag, t, target) + bias
            after = t >= onset
            if after.any():
                fields["tracking_error_before_rad"] = round(float(np.sqrt(np.mean((measured - expected)[after] ** 2))), 4)
                fields["tracking_error_after_rad"] = round(float(np.sqrt(np.mean((result.corrected - expected)[after] ** 2))), 4)
        return Correction(view(**fields), t, measured, result.corrected)


def _series(sl, channel: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Times and values of one channel, invalid samples left out."""
    if sl is None or not len(sl.src_ts):
        return np.zeros(0), np.zeros(0)
    values = sl.values[:, channel or 0]
    ok = np.isfinite(values)
    return np.asarray(sl.src_ts[ok], dtype=np.float64), np.asarray(values[ok], dtype=np.float64)
