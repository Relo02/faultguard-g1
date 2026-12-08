"""The fault-check catalogue, generated from the registered check plugins (FR18, FR19)."""

from __future__ import annotations

from dataclasses import dataclass

from fg.core.checks import CheckContext, FaultCheck
from fg.core.config import StageConfig
from fg.core.plugins import PluginRegistry
from fg.core.topology import Component, RobotTopology


@dataclass(frozen=True)
class FaultTypeInfo:
    id: str
    label: str
    code: str
    check: str
    typical_effect: str
    synonyms: tuple[str, ...]
    generic: bool
    indistinguishable_from: tuple[str, ...]


class CheckCatalogue:
    """Check instances selected by configuration, in configuration order."""

    def __init__(self, checks: dict[str, FaultCheck], weights: dict[str, float], topology: RobotTopology) -> None:
        self.checks = checks
        self.weights = weights
        self.topology = topology
        self.fault_types: dict[str, FaultTypeInfo] = {}
        for name, check in checks.items():
            self.fault_types.setdefault(check.fault_type, FaultTypeInfo(
                id=check.fault_type, label=check.label or check.fault_type.replace("_", " "),
                code=check.code, check=name, typical_effect=check.typical_effect,
                synonyms=tuple(check.synonyms), generic=check.generic,
                indistinguishable_from=tuple(check.indistinguishable_from),
            ))
        self._order = {name: i for i, name in enumerate(checks)}

    @classmethod
    def build(cls, cfg: StageConfig, registry: PluginRegistry, ctx: CheckContext) -> "CheckCatalogue":
        checks, weights = {}, {}
        for entry in cfg.enabled_checks():
            checks[entry.name] = registry.create("check", entry.name, ctx, **entry.params)
            weights[entry.name] = entry.weight
        return cls(checks, weights, ctx.topology)

    def __contains__(self, name: str) -> bool:
        return name in self.checks

    def get(self, name: str) -> FaultCheck:
        return self.checks[name]

    def names(self) -> list[str]:
        return list(self.checks)

    def sorted(self, names) -> list[str]:
        return sorted(dict.fromkeys(names), key=self._order.__getitem__)

    def applicable(self, name: str, component: Component) -> bool:
        return self.checks[name].applies_to(component)

    def fault_label(self, fault_type: str) -> str:
        info = self.fault_types.get(fault_type)
        return info.label if info else fault_type.replace("_", " ")

    def entries(self, component_class: str | None = None) -> list[dict]:
        out = []
        for name, check in self.checks.items():
            if component_class and component_class not in check.applies_classes:
                continue
            entry = check.catalogue_entry()
            entry["id"] = name
            out.append(entry)
        return out
