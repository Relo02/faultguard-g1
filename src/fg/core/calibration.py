"""Calibrated reference levels of nominal behaviour (per component, with class defaults)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .topology import Component

FILE_NAME = "calibration.json"


@dataclass
class Calibration:
    components: dict[str, dict[str, float]] = field(default_factory=dict)
    classes: dict[str, dict[str, float]] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def get(self, component: Component, key: str, default: float) -> float:
        value = self.components.get(component.id, {}).get(key)
        if value is None:
            value = self.classes.get(component.cls, {}).get(key)
        return float(default if value is None else value)

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data.get("components", {}), data.get("classes", {}), data.get("meta", {}))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"meta": self.meta, "classes": self.classes, "components": self.components}
        path.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
