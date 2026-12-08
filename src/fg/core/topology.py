"""Read-only robot topology built from configuration.

Robot, BodyRegion, Joint and Sensor of the RASD domain model collapse into this
structure. A *component* is anything a finding can be about: a joint, a sensor or a
telemetry stream. Targets of a request are component ids or ``region:<name>``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable


@dataclass(frozen=True)
class SignalRef:
    stream: str
    channel: int | None = None  # None: all channels of the stream


@dataclass(frozen=True)
class StreamInfo:
    id: str
    rate: float
    channels: tuple[str, ...]
    kind: str
    region: str | None


@dataclass(frozen=True)
class Component:
    id: str
    name: str
    cls: str
    label: str
    region: str | None = None
    aliases: tuple[str, ...] = ()
    commanded: bool = False
    signals: dict[str, SignalRef] = field(default_factory=dict)
    lower: float | None = None
    upper: float | None = None
    vmax: float | None = None
    neighbours: tuple[str, ...] = ()

    def signal(self, name: str) -> SignalRef | None:
        return self.signals.get(name)

    @property
    def streams(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(ref.stream for ref in self.signals.values()))


@dataclass(frozen=True)
class Region:
    name: str
    label: str
    aliases: tuple[str, ...]
    components: tuple[str, ...]
    streams: tuple[str, ...]


class TopologyError(KeyError):
    pass


class RobotTopology:
    def __init__(self, robot: str, streams: dict[str, StreamInfo], components: dict[str, Component],
                 regions: dict[str, Region]) -> None:
        self.robot = robot
        self.streams = streams
        self.components = components
        self.regions = regions
        self._order = {cid: i for i, cid in enumerate(components)}

    # ---- construction --------------------------------------------------------------
    @classmethod
    def from_dict(cls, data: dict) -> "RobotTopology":
        streams = {
            sid: StreamInfo(sid, float(s.get("rate", 30.0)), tuple(s.get("channels", ())),
                            s.get("kind", "samples"), s.get("region"))
            for sid, s in data.get("streams", {}).items()
        }
        components: dict[str, Component] = {}
        by_region: dict[str, list[str]] = {name: [] for name in data.get("regions", {})}

        joints = data.get("joints", {})
        region_joints: dict[str, list[str]] = {}
        for name, j in joints.items():
            region_joints.setdefault(j.get("region"), []).append(name)
        for name, j in joints.items():
            signals = {"angle": SignalRef(j["angle"][0], int(j["angle"][1]))}
            if j.get("command"):
                signals["command"] = SignalRef(j["command"][0], int(j["command"][1]))
            siblings = region_joints[j.get("region")]
            i = siblings.index(name)
            neighbours = tuple(f"joint:{siblings[k]}" for k in (i - 1, i + 1) if 0 <= k < len(siblings))
            cid = f"joint:{name}"
            components[cid] = Component(
                id=cid, name=name, cls=j.get("class", "joint"),
                label=j.get("label", name.replace("_", " ") + " joint"),
                region=j.get("region"),
                aliases=tuple(j.get("aliases", (name.replace("_", " "),))),
                commanded="command" in signals, signals=signals,
                lower=j.get("lower"), upper=j.get("upper"), vmax=j.get("vmax"),
                neighbours=neighbours,
            )
            by_region.setdefault(j.get("region"), []).append(cid)
        for name, s in data.get("sensors", {}).items():
            cid = f"sensor:{name}"
            components[cid] = Component(
                id=cid, name=name, cls=s.get("class", "sensor"),
                label=s.get("label", name.replace("_", " ")), region=s.get("region"),
                aliases=tuple(s.get("aliases", (name.replace("_", " "),))),
                signals={"data": SignalRef(s["stream"])},
            )
            by_region.setdefault(s.get("region"), []).append(cid)
        for sid, info in streams.items():
            if info.kind == "frames":
                continue
            cid = f"stream:{sid}"
            components[cid] = Component(
                id=cid, name=sid, cls="stream", label=sid.replace("_", " ") + " stream",
                region=info.region, aliases=(sid, sid.replace("_", " ") + " stream"),
                signals={"data": SignalRef(sid)},
            )
        regions = {}
        for name, r in data.get("regions", {}).items():
            r = r or {}
            regions[name] = Region(
                name=name, label=r.get("label", name.replace("_", " ")),
                aliases=tuple(r.get("aliases", (name.replace("_", " "),))),
                components=tuple(by_region.get(name, ())),
                streams=tuple(s for s, info in streams.items() if info.region == name),
            )
        topo = cls(data.get("robot", "robot"), streams, components, regions)
        topo._validate()
        return topo

    def _validate(self) -> None:
        for c in self.components.values():
            for ref in c.signals.values():
                info = self.streams.get(ref.stream)
                if info is None:
                    raise TopologyError(f"{c.id}: unknown stream {ref.stream!r}")
                if ref.channel is not None and not 0 <= ref.channel < len(info.channels):
                    raise TopologyError(f"{c.id}: channel {ref.channel} outside {ref.stream!r}")
            if c.region is not None and c.region not in self.regions:
                raise TopologyError(f"{c.id}: unknown region {c.region!r}")

    # ---- queries -------------------------------------------------------------------
    def component(self, cid: str) -> Component:
        try:
            return self.components[cid]
        except KeyError:
            raise TopologyError(f"unknown component {cid!r}") from None

    def has(self, target: str) -> bool:
        if target.startswith("region:"):
            return target[7:] in self.regions
        return target in self.components

    def expand(self, target: str) -> list[str]:
        """Component ids named by a target: itself, or the joints, sensors and telemetry
        streams of a region (a stream that carries no component, such as odometry, is still
        part of what "the legs" means to whoever asks)."""
        if target.startswith("region:"):
            region = self.regions.get(target[7:])
            if region is None:
                raise TopologyError(f"unknown region {target[7:]!r}")
            streams = [self.stream_component(s) for s in region.streams]
            return [*region.components, *(s for s in streams if s in self.components)]
        return [self.component(target).id]

    def sorted(self, cids: Iterable[str]) -> list[str]:
        """Topology order: results never depend on the order targets were given in."""
        return sorted(dict.fromkeys(cids), key=self._order.__getitem__)

    def stream_component(self, stream: str) -> str:
        return f"stream:{stream}"

    def classes(self) -> list[str]:
        return sorted({c.cls for c in self.components.values()})

    def first(self, cls: str) -> Component | None:
        return next((c for c in self.components.values() if c.cls == cls), None)

    def label(self, cid: str) -> str:
        c = self.components.get(cid)
        return c.label if c else cid

    def describe(self, region: str | None = None) -> dict:
        """Structured description returned by the topology tool (FR10)."""
        names = [region] if region else list(self.regions)
        out = {"robot": self.robot, "regions": []}
        for name in names:
            r = self.regions.get(name)
            if r is None:
                raise TopologyError(f"unknown region {name!r}")
            out["regions"].append({
                "id": f"region:{r.name}", "label": r.label, "aliases": list(r.aliases),
                "streams": [f"stream:{s}" for s in r.streams],
                "components": [
                    {"id": c.id, "class": c.cls, "label": c.label, "aliases": list(c.aliases),
                     "commanded": c.commanded, "streams": list(c.streams)}
                    for c in (self.components[cid] for cid in r.components)
                ],
            })
        return out
