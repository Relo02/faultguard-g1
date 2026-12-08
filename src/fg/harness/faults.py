"""Fault injection into recorded telemetry.

A fault is injected by corrupting the time series it would show in, on a copy of a real
episode; the original recording is never modified. One kind of fault is one class::

    @plugin("injector", "encoder_noise")
    class EncoderNoise(Injector):
        fault_type = "encoder_noise"          # the label the diagnosis is scored against
        def apply(self, ep, spec, target, rows, rng): ...

and a campaign names it by its plugin name. Nothing else has to change to add one.
"""

from __future__ import annotations

import zlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from fg.core.plugins import PluginRegistry, registry as default_registry
from fg.core.telemetry import Frame, StreamSpec
from fg.core.topology import Component, RobotTopology

INJECTORS_MODULE = "fg.harness.injectors"


class FaultSpec(BaseModel):
    """One fault of a campaign case (DD 3.2)."""

    model_config = ConfigDict(extra="forbid")

    type: str                          # name of an injector plugin
    target: str                        # component id: joint:<name>, sensor:<name>, stream:<name>
    onset: float = Field(0.0, ge=0)    # seconds from the start of the episode
    duration: float | None = None      # seconds; None: until the end of the episode
    params: dict[str, Any] = Field(default_factory=dict)


@dataclass
class StreamData:
    spec: StreamSpec
    ts: np.ndarray                      # source timestamps
    values: np.ndarray                  # (n, channels)
    seq: np.ndarray                     # sequence numbers given by the source
    delay: np.ndarray                   # extra arrival delay of each sample, seconds
    keep: np.ndarray                    # False: the sample is never delivered

    def rows(self, t0: float, t1: float) -> np.ndarray:
        return np.flatnonzero((self.ts >= t0) & (self.ts < t1))


@dataclass
class GroundTruth:
    """What was injected, where and when (absolute source time): the labels of a case."""

    fault_type: str
    injector: str
    component: str
    region: str | None
    t0: float
    t1: float
    params: dict = field(default_factory=dict)
    also: tuple[str, ...] = ()  # fault types that are equally correct answers

    def as_dict(self) -> dict:
        return {"fault_type": self.fault_type, "injector": self.injector, "component": self.component,
                "region": self.region, "t0": self.t0, "t1": self.t1, "params": self.params, "also": list(self.also)}


class Injector(ABC):
    """Corrupts the series of one component over ``rows`` of its stream."""

    fault_type: ClassVar[str] = ""           # label to diagnose; "" means "no fault expected"
    also: ClassVar[Sequence[str]] = ()       # indistinguishable types accepted as correct
    target_classes: ClassVar[Sequence[str]] = ()
    signal: ClassVar[str] = "angle"          # which signal of the component is corrupted
    defaults: ClassVar[dict[str, Any]] = {}

    def __init__(self, topology: RobotTopology) -> None:
        self.topology = topology

    def param(self, spec: FaultSpec, key: str) -> Any:
        return spec.params.get(key, self.defaults[key])

    @abstractmethod
    def apply(self, ep: "EpisodeData", spec: FaultSpec, target: Component, t0: float, t1: float,
              rng: np.random.Generator) -> None: ...


class EpisodeData:
    """A mutable, in-memory copy of an episode that injectors write to."""

    def __init__(self, reader) -> None:
        self.meta = dict(reader.meta)
        self.streams: dict[str, StreamData] = {}
        self._frames = {}
        for spec in reader.stream_specs():
            if spec.kind == "frames":
                self._frames[spec.id] = (spec, reader.frames(spec.id))
                continue
            ts, values = reader.samples(spec.id)
            n = len(ts)
            self.streams[spec.id] = StreamData(spec, np.array(ts, dtype=np.float64), np.array(values, dtype=np.float64),
                                               np.arange(n), np.zeros(n), np.ones(n, dtype=bool))
        starts = [s.ts[0] for s in self.streams.values() if len(s.ts)]
        ends = [s.ts[-1] for s in self.streams.values() if len(s.ts)]
        self.t_start = float(min(starts)) if starts else 0.0
        self.t_end = float(max(ends)) if ends else 0.0

    def signal(self, c: Component, name: str = "angle") -> tuple[StreamData, int | None]:
        ref = c.signals.get(name) or c.signals["data"]
        return self.streams[ref.stream], ref.channel

    # ---- EpisodeReader, plus delivery details for the replay adapter ----------------------
    def stream_specs(self) -> list[StreamSpec]:
        return [s.spec for s in self.streams.values()] + [spec for spec, _ in self._frames.values()]

    def samples(self, stream_id: str) -> tuple[np.ndarray, np.ndarray]:
        s = self.streams[stream_id]
        return s.ts[s.keep], s.values[s.keep]

    def delivery(self, stream_id: str) -> tuple[np.ndarray, np.ndarray]:
        s = self.streams[stream_id]
        return s.seq[s.keep], s.delay[s.keep]

    def frames(self, stream_id: str) -> list[Frame]:
        return self._frames.get(stream_id, (None, []))[1]

    @property
    def duration(self) -> float:
        return self.t_end - self.t_start


def inject(reader, faults: Sequence[FaultSpec], topology: RobotTopology, seed: int = 0,
           registry: PluginRegistry | None = None) -> tuple[EpisodeData, list[GroundTruth]]:
    """A corrupted copy of ``reader`` and the ground truth of what was injected.

    Every fault draws from its own random stream, derived from the seed, its position and
    its type, so adding a fault to a case does not change the others."""
    from fg.core.plugins import load_modules

    load_modules([INJECTORS_MODULE])
    reg = registry or default_registry
    ep = EpisodeData(reader)
    truth: list[GroundTruth] = []
    for k, spec in enumerate(faults):
        injector: Injector = reg.create("injector", spec.type, topology)
        target = topology.component(spec.target)
        if injector.target_classes and target.cls not in injector.target_classes:
            raise ValueError(f"fault {spec.type!r} cannot be injected into {target.id} (class {target.cls})")
        t0 = ep.t_start + spec.onset
        t1 = ep.t_end + 1.0 if spec.duration is None else t0 + spec.duration
        if t0 >= ep.t_end:
            raise ValueError(f"fault {spec.type!r} on {target.id}: onset {spec.onset} s is after the end of the "
                             f"episode ({ep.duration:.1f} s)")
        rng = np.random.default_rng([seed, k, zlib.crc32(spec.type.encode())])
        injector.apply(ep, spec, target, t0, t1, rng)
        if injector.fault_type:
            truth.append(GroundTruth(injector.fault_type, spec.type, target.id, target.region, t0, min(t1, ep.t_end),
                                     dict(spec.params), tuple(injector.also)))
    return ep, truth


def _fits(kind: str, cls: type, c: Component) -> bool:
    if c.cls not in cls.target_classes:
        return False
    if kind in COMMAND_FAULTS and not c.commanded:
        return False
    return kind != "range_violation" or c.upper is not None


def random_fault(topology: RobotTopology, rng: np.random.Generator, duration: float, *, kinds: Sequence[str] | None = None,
                 target: str | None = None, registry: PluginRegistry | None = None) -> FaultSpec:
    """A fault of a random kind on a random component it applies to (or on ``target``), with
    a randomised magnitude and onset. Used to make training and campaign cases."""
    from fg.core.plugins import load_modules

    load_modules([INJECTORS_MODULE])
    reg = registry or default_registry
    names = sorted(kinds or reg.names("injector"))
    if target is not None:
        names = [k for k in names if _fits(k, reg.get("injector", k), topology.component(target))]
        if not names:
            raise ValueError(f"no fault kind applies to {target}")
    kind = str(rng.choice(names))
    cls = reg.get("injector", kind)
    if target is None:
        pool = [c for c in topology.components.values() if _fits(kind, cls, c)]
        target = pool[int(rng.integers(len(pool)))].id
    params: dict[str, Any] = {}
    for key, value in cls.defaults.items():
        if key == "frequency":
            params[key] = float(rng.uniform(2.5, 9.0))
        elif key == "gain":
            params[key] = float(rng.uniform(0.15, 0.45))
        elif key == "scale":
            params[key] = float(1.0 + rng.choice([-1, 1]) * rng.uniform(0.15, 0.4))
        elif key == "offset":
            params[key] = float(value * rng.uniform(0.7, 2.0) * rng.choice([-1, 1]))
        elif key in ("std", "amplitude", "delay", "size", "beyond"):
            params[key] = float(value * rng.uniform(0.7, 2.0))
    onset = float(rng.uniform(0.0, max(0.0, 0.4 * duration)))
    return FaultSpec(type=kind, target=target, onset=round(onset, 2), duration=None, params=params)


COMMAND_FAULTS = ("encoder_offset", "stuck_joint", "sluggish_tracking")  # show against the command
