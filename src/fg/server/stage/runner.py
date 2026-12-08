"""Check Runner: evaluates every (check, target, window) cell (FR22, FR28)."""

from __future__ import annotations

import time
from concurrent.futures import Executor
from typing import Sequence

from fg.core.checks import CheckResult, FaultCheck
from fg.core.snapshot import WindowView
from fg.core.topology import Component, RobotTopology

from .catalogue import CheckCatalogue
from .validator import ValidatedRequest

Key = tuple[str, str]  # (check, component)


class ResultGrid:
    """Results indexed by cell, so their order never depends on scheduling (NFR7)."""

    def __init__(self, n_windows: int, plan: dict[str, tuple[str, ...]]) -> None:
        self.n_windows = n_windows
        self.plan = plan
        self.columns: dict[Key, list[CheckResult]] = {}

    def column(self, check: str, component: str) -> list[CheckResult]:
        return self.columns[(check, component)]

    def cells(self, component: str, window: int) -> list[CheckResult]:
        return [self.columns[(check, component)][window] for check in self.plan[component]]


class CheckRunner:
    def __init__(self, catalogue: CheckCatalogue, topology: RobotTopology, pool: Executor | None,
                 time_limit: float | None) -> None:
        self.catalogue = catalogue
        self.topology = topology
        self.pool = pool
        self.time_limit = time_limit  # None in lockstep: a timeout would depend on load

    def run(self, vr: ValidatedRequest, windows: Sequence[WindowView]) -> ResultGrid:
        grid = ResultGrid(len(windows), vr.plan)
        keys: list[Key] = [(check, cid) for cid, checks in vr.plan.items() for check in checks]
        if self.pool is None:
            for key in keys:
                grid.columns[key] = self._column(key, windows, vr.t0, vr.t1)
        else:
            futures = {key: self.pool.submit(self._column, key, windows, vr.t0, vr.t1) for key in keys}
            for key in keys:  # collected in plan order, not completion order
                grid.columns[key] = futures[key].result()
        return grid

    def _column(self, key: Key, windows: Sequence[WindowView], vr_t0: float = float('-inf'),
                vr_t1: float = float('inf')) -> list[CheckResult]:
        name, cid = key
        check: FaultCheck = self.catalogue.get(name)
        comp: Component = self.topology.component(cid)
        vectorised = type(check).evaluate_series is not FaultCheck.evaluate_series
        if vectorised:
            try:
                out = list(check.evaluate_series(comp, windows))
                if len(out) != len(windows):
                    raise ValueError("evaluate_series returned a wrong number of results")
                return [self._failed(name, cid, w, "outside the retained telemetry")
                        if w.t0 < vr_t0 - 1e-9 or w.t1 > vr_t1 + 1e-9 else r for w, r in zip(windows, out)]
            except Exception as exc:  # noqa: BLE001 - a failing plugin must not stop the run
                return [self._failed(name, cid, w, f"check error: {type(exc).__name__}") for w in windows]
        out: list[CheckResult] = []
        started = time.perf_counter()
        for w in windows:
            if w.t0 < vr_t0 - 1e-9 or w.t1 > vr_t1 + 1e-9:
                out.append(self._failed(name, cid, w, "outside the retained telemetry"))
                continue
            if self.time_limit is not None and time.perf_counter() - started > self.time_limit:
                out.append(self._failed(name, cid, w, "timeout"))
                continue
            try:
                out.append(check.evaluate(comp, w))
            except Exception as exc:  # noqa: BLE001
                out.append(self._failed(name, cid, w, f"check error: {type(exc).__name__}"))
        return out

    @staticmethod
    def _failed(check: str, component: str, w: WindowView, reason: str) -> CheckResult:
        return CheckResult(check, component, w.index, None, reason, f"not evaluable: {reason}")
