"""Fault classification: ranked hypotheses with confidence (FR24, FR40)."""

from __future__ import annotations

from typing import Any, Protocol, Sequence

import numpy as np

from fg.core.checks import CheckResult, load_model
from fg.core.plugins import plugin
from fg.schemas import FaultHypothesis

from .catalogue import CheckCatalogue

FOREST_FILE = "forest_classifier.joblib"


class ClassificationStrategy(Protocol):
    def rank(self, cells: Sequence[CheckResult]) -> dict[str, float]:
        """Confidence per fault type for the cells of one (target, window)."""


@plugin("classifier", "signature")
class SignatureClassifier:
    """Each check votes for its fault type with its likelihood.

    Fault types declared indistinguishable in the catalogue share their confidence, and a
    generic type (unclassified anomaly) yields to any specific type that explains the data.
    """

    def __init__(self, catalogue: CheckCatalogue, **_: Any) -> None:
        self.catalogue = catalogue

    def rank(self, cells: Sequence[CheckResult]) -> dict[str, float]:
        conf: dict[str, float] = {}
        for cell in cells:
            if cell.likelihood is None:
                continue
            ft = self.catalogue.get(cell.check).fault_type
            conf[ft] = max(conf.get(ft, 0.0), cell.likelihood)
        shared = dict(conf)
        for ft, value in conf.items():
            for other in self.catalogue.fault_types[ft].indistinguishable_from:
                if other in conf:
                    shared[other] = max(shared[other], 0.98 * value)  # the type whose own check fired leads
        specific = max((v for ft, v in shared.items() if not self.catalogue.fault_types[ft].generic), default=0.0)
        for ft in shared:
            if self.catalogue.fault_types[ft].generic:
                shared[ft] *= 1.0 - specific
        return shared


@plugin("classifier", "forest")
class ForestClassifier:
    """Random Forest on the vector of likelihoods, trained on injected faults of training
    episodes only (``fg train``). Falls back to signatures while no model file exists."""

    def __init__(self, catalogue: CheckCatalogue, models_dir=None, model_file: str = FOREST_FILE, **_: Any) -> None:
        self.catalogue = catalogue
        self.fallback = SignatureClassifier(catalogue)
        self.bundle = load_model(models_dir, model_file)  # {"model", "checks", "classes"}

    def rank(self, cells: Sequence[CheckResult]) -> dict[str, float]:
        if self.bundle is None:
            return self.fallback.rank(cells)
        by_check = {c.check: c.likelihood for c in cells}
        x = np.array([[by_check.get(name) if by_check.get(name) is not None else -1.0
                       for name in self.bundle["checks"]]])
        proba = self.bundle["model"].predict_proba(x)[0]
        strength = max((c.likelihood for c in cells if c.likelihood is not None), default=0.0)
        return {ft: float(p) * strength for ft, p in zip(self.bundle["classes"], proba) if ft != "nominal"}


class FaultClassifier:
    """Averages window-level confidences over the windows at or above theta_s and keeps
    every hypothesis above tau_amb, not only the most likely one."""

    def __init__(self, strategy: ClassificationStrategy, tau_amb: float, order: Sequence[str]) -> None:
        self.strategy = strategy
        self.tau_amb = tau_amb
        self._order = {ft: i for i, ft in enumerate(order)}

    def rank(self, windows: Sequence[Sequence[CheckResult]], fused: Sequence[float | None],
             theta_s: float) -> list[FaultHypothesis]:
        totals: dict[str, float] = {}
        n = 0
        for cells, e in zip(windows, fused):
            if e is None or e < theta_s:
                continue
            n += 1
            for ft, value in self.strategy.rank(cells).items():
                totals[ft] = totals.get(ft, 0.0) + value
        if not n:
            return []
        ranked = sorted(((v / n, ft) for ft, v in totals.items()),
                        key=lambda item: (-item[0], self._order.get(item[1], 1 << 30), item[1]))
        kept = [(v, ft) for v, ft in ranked if v > self.tau_amb] or ranked[:1]
        return [FaultHypothesis(fault_type=ft, confidence=round(v, 4), rank=i + 1)
                for i, (v, ft) in enumerate(kept) if v > 0]
