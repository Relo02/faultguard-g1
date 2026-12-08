"""Plugin registry (Strategy + factory method, DD 2.6).

A plugin is a class registered under a *kind* and a *name*::

    @plugin("check", "encoder_noise")
    class EncoderNoiseCheck(HybridCheck): ...

Kinds used by the system: ``check``, ``fusion``, ``classifier``, ``tool``, ``source``,
``episode_reader``, ``injector``, ``planner``, ``llm_provider``, ``platform``.
Adding a plugin is one class plus one configuration entry that names it.
"""

from __future__ import annotations

import importlib
import pkgutil
from importlib import metadata
from typing import Any, Callable, Iterable, Protocol

ENTRY_POINT_GROUP = "faultguard.plugins"


class IPluginRegistry(Protocol):
    def register(self, kind: str, name: str, cls: type) -> None: ...
    def create(self, kind: str, name: str, /, *args: Any, **params: Any) -> Any: ...
    def names(self, kind: str) -> list[str]: ...


class PluginError(LookupError):
    pass


class PluginRegistry:
    def __init__(self) -> None:
        self._classes: dict[str, dict[str, type]] = {}

    def register(self, kind: str, name: str, cls: type) -> None:
        known = self._classes.setdefault(kind, {})
        if name in known and known[name] is not cls:
            raise PluginError(f"{kind} plugin {name!r} is already registered by {known[name]!r}")
        known[name] = cls

    def get(self, kind: str, name: str) -> type:
        try:
            return self._classes[kind][name]
        except KeyError:
            available = ", ".join(self.names(kind)) or "none"
            raise PluginError(f"unknown {kind} plugin {name!r} (available: {available})") from None

    def create(self, kind: str, name: str, /, *args: Any, **params: Any) -> Any:
        return self.get(kind, name)(*args, **params)

    def names(self, kind: str) -> list[str]:
        return sorted(self._classes.get(kind, {}))

    def has(self, kind: str, name: str) -> bool:
        return name in self._classes.get(kind, {})


registry = PluginRegistry()


def plugin(kind: str, name: str, *, into: PluginRegistry | None = None) -> Callable[[type], type]:
    """Class decorator that registers a plugin in the default registry."""

    def decorate(cls: type) -> type:
        (into or registry).register(kind, name, cls)
        cls.plugin_name = name  # type: ignore[attr-defined]
        return cls

    return decorate


def load_modules(modules: Iterable[str]) -> None:
    """Import modules so that their ``@plugin`` decorators run."""
    for module in modules:
        importlib.import_module(module)


def load_package(package: str) -> None:
    """Import every module of a package: a new file in it is discovered automatically."""
    pkg = importlib.import_module(package)
    for info in pkgutil.iter_modules(pkg.__path__, prefix=package + "."):
        importlib.import_module(info.name)


def load_entry_points() -> None:
    """Import plugin modules advertised by installed distributions."""
    for ep in metadata.entry_points(group=ENTRY_POINT_GROUP):
        ep.load()
