"""Request Validator: nothing runs unless the request is valid (FR13, FR14, FR55)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from fg.core.config import StageConfig
from fg.core.topology import RobotTopology, TopologyError
from fg.schemas import DiagnosticRequest, Rejection

from .catalogue import CheckCatalogue


class IPromptBudget(Protocol):
    def consume(self, token: str) -> bool: ...


@dataclass(frozen=True)
class ValidatedRequest:
    components: tuple[str, ...]  # explicit targets, in topology order
    implicit: tuple[str, ...]  # stream components examined with the implicit checks
    checks: tuple[str, ...]  # requested checks that apply to at least one target
    plan: dict[str, tuple[str, ...]]  # component -> checks to run on it
    t0: float  # available part of the interval
    t1: float
    requested_t0: float
    requested_t1: float
    prompt_token: str | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    def canonical(self) -> dict:
        """What identifies the request for content hashing (the prompt token does not)."""
        return {
            "plan": {c: list(checks) for c, checks in self.plan.items()},
            "t0": self.t0, "t1": self.t1,
            "requested_t0": self.requested_t0, "requested_t1": self.requested_t1,
        }


class RequestValidator:
    def __init__(self, topology: RobotTopology, catalogue: CheckCatalogue, cfg: StageConfig,
                 budget: IPromptBudget | None = None) -> None:
        self.topology = topology
        self.catalogue = catalogue
        self.cfg = cfg
        self.budget = budget

    def validate(self, req: DiagnosticRequest, prompt_time: float | None,
                 retained: tuple[float, float] | None, *, allow_absolute: bool = False,
                 enforce_budget: bool = True) -> ValidatedRequest | Rejection:
        notes: list[str] = []
        # 1. targets exist in the topology
        components: list[str] = []
        for target in req.targets:
            try:
                components.extend(self.topology.expand(target))
            except TopologyError:
                return Rejection(reason=f"unknown target {target!r}", detail={"target": target})
        if not components:
            return Rejection(reason="the targets contain no component")
        components = self.topology.sorted(components)

        # 2. checks exist in the catalogue and apply to at least one target
        screening = not req.checks
        requested = list(req.checks) or [c for c in self.cfg.screening_checks if c in self.catalogue]
        for name in requested:
            if name not in self.catalogue:
                return Rejection(reason=f"unknown check {name!r}", detail={"check": name})
        requested = self.catalogue.sorted(requested)
        plan: dict[str, tuple[str, ...]] = {}
        used: set[str] = set()
        unchecked: list[str] = []
        for cid in components:
            comp = self.topology.component(cid)
            applicable = tuple(n for n in requested if self.catalogue.applicable(n, comp))
            if not applicable and screening:
                # a class the screening list does not cover (a stream, say): every check for it
                applicable = tuple(n for n in self.catalogue.names() if self.catalogue.applicable(n, comp))
            if not applicable:
                unchecked.append(cid)
                continue
            plan[cid] = applicable
            used.update(applicable)
        dropped = [n for n in requested if n not in used]
        if dropped and not screening:
            notes.append("checks dropped (apply to no target): " + ", ".join(dropped))
        checks = tuple(self.catalogue.sorted(used))
        if not checks:
            return Rejection(reason="no requested check applies to any target",
                             detail={"checks": requested})
        if unchecked:
            notes.append("not examined (no requested check applies): " + ", ".join(unchecked))
        components = [cid for cid in components if cid in plan]

        # 3. the interval, anchored at the prompt time
        if retained is None:
            return Rejection(reason="no telemetry has been recorded yet")
        spec = req.interval
        if spec.end == "prompt":
            if prompt_time is None:
                return Rejection(reason="the request has no prompt time to anchor its interval")
            end = prompt_time - spec.offset_s
        elif allow_absolute:
            end = float(spec.end) - spec.offset_s
        else:
            return Rejection(reason="absolute interval ends are not accepted from this role")
        duration = spec.duration_s if spec.duration_s is not None else self.cfg.default_interval_s
        if duration > self.cfg.max_interval_s + 1e-9:
            return Rejection(reason=f"interval of {duration:g} s is longer than the maximum of "
                                    f"{self.cfg.max_interval_s:g} s", detail={"max_interval_s": self.cfg.max_interval_s})
        if duration + 1e-9 < self.cfg.window_s:
            return Rejection(reason=f"interval of {duration:g} s is shorter than one analysis window")
        req_t0, req_t1 = end - duration, end
        ret_t0, ret_t1 = retained
        t0, t1 = max(req_t0, ret_t0), min(req_t1, ret_t1)
        if t1 - t0 + 1e-9 < self.cfg.window_s:
            return Rejection(reason="the interval lies outside the retained telemetry",
                             detail={"retained": [ret_t0, ret_t1], "requested": [req_t0, req_t1]})
        if req_t1 > ret_t1 + 1e-9:
            req_t1 = ret_t1  # the future cannot be examined; it is not a loss of coverage
        if t0 > req_t0 + 1e-9:
            notes.append(f"only {t1 - t0:.1f} s of the requested {req_t1 - req_t0:.1f} s are retained")

        # 4. implicit communication checks on the streams the targets depend on
        implicit: list[str] = []
        implicit_checks = [n for n in self.cfg.implicit_checks if n in self.catalogue]
        if implicit_checks:
            for cid in components:
                comp = self.topology.component(cid)
                stream_ids = [cid] if comp.cls == "stream" else [self.topology.stream_component(s) for s in comp.streams]
                for sid in stream_ids:
                    stream_comp = self.topology.components.get(sid)
                    if stream_comp is None:
                        continue
                    extra = tuple(n for n in implicit_checks if self.catalogue.applicable(n, stream_comp))
                    if not extra:
                        continue
                    merged = tuple(self.catalogue.sorted([*plan.get(sid, ()), *extra]))
                    if sid not in plan:
                        implicit.append(sid)
                    plan[sid] = merged
        implicit = self.topology.sorted(implicit)
        plan = {cid: plan[cid] for cid in self.topology.sorted(plan)}

        # 5. the per-prompt budget is charged last, only for requests that will run
        if enforce_budget and self.budget is not None and req.prompt_token is not None:
            if not self.budget.consume(req.prompt_token):
                return Rejection(reason="the request budget of this prompt is exhausted")

        return ValidatedRequest(
            components=tuple(components), implicit=tuple(implicit), checks=checks, plan=plan,
            t0=t0, t1=t1, requested_t0=req_t0, requested_t1=req_t1,
            prompt_token=req.prompt_token, notes=tuple(notes),
        )
