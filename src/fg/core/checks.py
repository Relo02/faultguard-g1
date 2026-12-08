"""The fault-check plugin contract (FR18, FR22, FR23).

A check is a pure function of one component and one window. To add one, subclass
:class:`RuleCheck`, :class:`MLCheck` or :class:`HybridCheck`, implement ``score`` and
``explain``, decorate it with ``@plugin("check", "<id>")`` and name it under
``stage.checks`` in the configuration. Nothing else changes (NFR13).
"""

from __future__ import annotations

import math
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Sequence

import numpy as np

from .calibration import Calibration
from .snapshot import WindowView
from .topology import Component, RobotTopology, SignalRef

RULE, ML, HYBRID = "rule", "ml", "hybrid"


@dataclass(frozen=True, slots=True)
class CheckResult:
    """One cell of the result grid: a check on a component in a window."""

    check: str
    component: str
    window: int
    likelihood: float | None
    not_evaluable: str | None
    explanation: str
    sample_ranges: tuple[tuple[str, int, int], ...] = ()

    @property
    def evaluable(self) -> bool:
        return self.likelihood is not None


class NotEvaluable(Exception):
    """Raised by ``score`` when an input needed in this window is missing."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Score:
    likelihood: float
    facts: dict[str, Any] = field(default_factory=dict)


@dataclass
class CheckContext:
    """What a check may know besides its window: topology, calibration, model files."""

    topology: RobotTopology
    calibration: Calibration = field(default_factory=Calibration)
    models_dir: Path | None = None
    mode: str = "hybrid"  # "hybrid" or "rule_only" (FR60)


class FaultCheck(ABC):
    """Plugin contract. The catalogue tool is generated from these declarations (FR19)."""

    id: ClassVar[str] = ""
    code: ClassVar[str] = ""  # catalogue identifier, e.g. "F1"
    fault_type: ClassVar[str] = ""
    label: ClassVar[str] = ""
    method: ClassVar[str] = RULE
    layer: ClassVar[str] = "joint"  # sensor | joint | communication
    description: ClassVar[str] = ""
    typical_effect: ClassVar[str] = ""
    synonyms: ClassVar[Sequence[str]] = ()
    applies_classes: ClassVar[Sequence[str]] = ()
    indistinguishable_from: ClassVar[Sequence[str]] = ()  # fault types the check cannot separate
    generic: ClassVar[bool] = False  # suggests no specific fault type; yields to specific ones
    inputs_description: ClassVar[str] = ""
    # Reference levels the check reads with ``cal``: key -> (feature of ``nominal``, statistic,
    # smallest accepted value). ``fg train`` measures them on fault-free episodes, so a new
    # check brings its own calibration and the trainer needs no change.
    calibration: ClassVar[dict[str, tuple[str, str, float]]] = {}

    def __init__(self, ctx: CheckContext, **params: Any) -> None:
        self.ctx = ctx
        self.params = params

    def applies_to(self, c: Component) -> bool:
        return c.cls in self.applies_classes

    @abstractmethod
    def required_streams(self, c: Component) -> set[str]: ...

    @abstractmethod
    def evaluate(self, c: Component, w: WindowView) -> CheckResult: ...

    def evaluate_series(self, c: Component, windows: Sequence[WindowView]) -> list[CheckResult]:
        """All windows of one target. Override to vectorise; results must equal ``evaluate``."""
        return [self.evaluate(c, w) for w in windows]

    def nominal(self, c: Component, w: WindowView) -> dict[str, float]:
        """Features of one fault-free window that the ``calibration`` statistics are taken over.
        Called only on windows whose inputs are present, gap-free and valid."""
        return {}

    @classmethod
    def catalogue_entry(cls) -> dict:
        return {
            "id": cls.id, "code": cls.code, "fault_type": cls.fault_type, "label": cls.label,
            "method": cls.method, "layer": cls.layer, "inputs": cls.inputs_description,
            "applies_to": list(cls.applies_classes), "description": cls.description,
            "typical_effect": cls.typical_effect,
            "indistinguishable_from": list(cls.indistinguishable_from),
        }

    # helpers ------------------------------------------------------------------------
    def cal(self, c: Component, key: str, default: float) -> float:
        return self.ctx.calibration.get(c, key, default)

    def param(self, key: str, default: float) -> float:
        return float(self.params.get(key, default))


class BaseCheck(FaultCheck):
    """Template Method: missing inputs, gaps and invalid values are handled here, the same
    way for every check, so that *not evaluable* is never confused with health (FR23, FR33)."""

    gap_sensitive: ClassVar[bool] = True
    min_fill: ClassVar[float] = 0.5  # share of the nominal samples a window must contain

    def inputs(self, c: Component) -> list[SignalRef]:
        """Signals that must be present, gap-free and valid in a window."""
        ref = c.signal("angle") or c.signal("data")
        return [ref] if ref else []

    def required_streams(self, c: Component) -> set[str]:
        return {ref.stream for ref in self.inputs(c)}

    def unusable(self, c: Component, w: WindowView) -> str | None:
        """Why the window cannot be scored at all, or None when its inputs are usable."""
        for ref in self.inputs(c):
            sw = w.stream(ref.stream)
            if sw is None:
                return f"stream {ref.stream} not provided"
            if self.gap_sensitive:
                if w.gaps(ref.stream):
                    return f"gap in {ref.stream}"
                if sw.n < self.min_fill * sw.rate * w.length:
                    return f"too few samples in {ref.stream}"
                valid = sw.valid if ref.channel is None else sw.channel_valid(ref.channel)
                if not valid.all():
                    return f"invalid values in {ref.stream}"
        return None

    def evaluate(self, c: Component, w: WindowView) -> CheckResult:  # final
        reason = self.unusable(c, w)
        if reason is not None:
            return self._ne(c, w, reason)
        ranges = [rng for rng in (w.stream(ref.stream).sample_range() for ref in self.inputs(c)) if rng is not None]
        try:
            s = self.score(c, w)
        except NotEvaluable as exc:
            return self._ne(c, w, exc.reason)
        if not isinstance(s, Score):
            s = Score(float(s))
        likelihood = min(1.0, max(0.0, float(s.likelihood)))
        if math.isnan(likelihood):
            return self._ne(c, w, "undefined score")
        s = Score(likelihood, s.facts)
        return CheckResult(self.id, c.id, w.index, likelihood, None, self.explain(c, w, s), tuple(ranges))

    def _ne(self, c: Component, w: WindowView, reason: str) -> CheckResult:
        return CheckResult(self.id, c.id, w.index, None, reason, f"not evaluable: {reason}")

    @abstractmethod
    def score(self, c: Component, w: WindowView) -> float | Score:
        """Likelihood in [0, 1] that the fault is present; raise NotEvaluable otherwise."""

    @abstractmethod
    def explain(self, c: Component, w: WindowView, s: Score) -> str:
        """State the measured values and their reference levels."""


class RuleCheck(BaseCheck):
    method = RULE


class MLCheck(BaseCheck):
    """A check whose score comes from a model file in ``models/``."""

    method = ML
    model_file: ClassVar[str] = ""

    def __init__(self, ctx: CheckContext, **params: Any) -> None:
        super().__init__(ctx, **params)
        self._model: Any = None
        self._loaded = False

    def model(self) -> Any:
        if not self._loaded:
            with _MODEL_LOCK:  # checks run on several threads: the others wait for the file, not for None
                if not self._loaded:
                    self._model = load_model(self.ctx.models_dir, self.params.get("model_file", self.model_file))
                    self._loaded = True
        return self._model


class HybridCheck(MLCheck):
    """A rule feature combined with a model score. The model covers only the part a rule
    cannot express; in ``rule_only`` mode, or without a model file, the rule stands alone."""

    method = HYBRID

    def model(self) -> Any:
        if self.ctx.mode == "rule_only":
            return None
        return super().model()


_MODEL_LOCK = threading.Lock()


def load_model(models_dir: Path | None, name: str) -> Any:
    if not models_dir or not name:
        return None
    path = Path(models_dir) / name
    if not path.exists():
        return None
    import joblib

    return joblib.load(path)


# ---- small numeric helpers shared by checks ---------------------------------------------
def lin(x: float, lo: float, hi: float) -> float:
    """0 at ``lo``, 1 at ``hi``, linear in between."""
    if hi <= lo:
        return 1.0 if x >= hi else 0.0
    return min(1.0, max(0.0, (x - lo) / (hi - lo)))


def loglin(x: float, lo: float, hi: float) -> float:
    """Like :func:`lin` on a logarithmic scale (for ratios to a reference level)."""
    if x <= 0:
        return 0.0
    return lin(math.log(x), math.log(lo), math.log(hi))


def rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(a)))) if a.size else 0.0


def joint_signals(c: Component, w: WindowView) -> tuple[np.ndarray, np.ndarray | None]:
    """Measured angle and, when present, gap-free, valid and aligned, the commanded target."""
    ref = c.signals["angle"]
    angle = w.stream(ref.stream).channel(ref.channel)
    cmd_ref = c.signal("command")
    if cmd_ref is None:
        return angle, None
    sw = w.stream(cmd_ref.stream)
    if sw is None or sw.n != angle.shape[0] or w.gaps(cmd_ref.stream):
        return angle, None
    if not sw.channel_valid(cmd_ref.channel).all():
        return angle, None
    return angle, sw.channel(cmd_ref.channel)


def imu_window(ctx: CheckContext, w: WindowView) -> np.ndarray | None:
    """Valid IMU samples of the window (gyro xyz, accel xyz), or None."""
    imu = ctx.topology.first("imu")
    if imu is None:
        return None
    sw = w.stream(imu.signals["data"].stream)
    if sw is None or sw.n < 4 or not sw.valid.all():
        return None
    return sw.values
