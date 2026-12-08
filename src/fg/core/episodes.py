"""Recorded episodes on disk.

The native format is a folder with ``meta.json`` (streams, rates, channel names, task)
and ``data.npz`` (``<stream>/src_ts`` and ``<stream>/values`` per stream). Other formats
are added as ``episode_reader`` plugins; the replay adapter only sees this interface.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np

from .plugins import plugin
from .telemetry import Frame, StreamSpec

META, DATA = "meta.json", "data.npz"


class EpisodeReader(Protocol):
    meta: dict

    def stream_specs(self) -> list[StreamSpec]: ...

    def samples(self, stream_id: str) -> tuple[np.ndarray, np.ndarray]:
        """Source timestamps (n,) and values (n, channels) of a sample stream."""

    def frames(self, stream_id: str) -> list[Frame]: ...


@plugin("episode_reader", "npz")
class NpzEpisodeReader:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.meta = json.loads((self.path / META).read_text(encoding="utf-8"))
        self._data = np.load(self.path / DATA)

    def stream_specs(self) -> list[StreamSpec]:
        return [
            StreamSpec(sid, float(s["rate"]), tuple(s.get("channels", ())), s.get("kind", "samples"))
            for sid, s in self.meta["streams"].items()
        ]

    def samples(self, stream_id: str) -> tuple[np.ndarray, np.ndarray]:
        return self._data[f"{stream_id}/src_ts"], self._data[f"{stream_id}/values"]

    def frames(self, stream_id: str) -> list[Frame]:
        key = f"{stream_id}/src_ts"
        if key not in self._data:
            return []
        folder = self.path / "frames"
        out = []
        for i, ts in enumerate(self._data[key]):
            image = folder / f"{i:06d}.jpg"
            out.append(Frame(float(ts), float(ts), image.read_bytes() if image.exists() else None,
                             meta={"index": i}))
        return out

    @property
    def duration(self) -> float:
        return float(self.meta.get("duration", 0.0))


def write_episode(path: Path, meta: dict, streams: dict[str, tuple[StreamSpec, np.ndarray, np.ndarray | None]]) -> Path:
    """Write an episode in the native format. ``values`` is None for frame streams."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    meta = dict(meta)
    meta["format"] = "npz"
    meta["streams"] = {}
    t_end = 0.0
    for sid, (spec, ts, values) in streams.items():
        meta["streams"][sid] = {"rate": spec.rate, "channels": list(spec.channels), "kind": spec.kind}
        arrays[f"{sid}/src_ts"] = np.asarray(ts, dtype=np.float64)
        if values is not None:
            arrays[f"{sid}/values"] = np.asarray(values, dtype=np.float64)
        if len(ts):
            t_end = max(t_end, float(ts[-1]))
    meta.setdefault("duration", t_end)
    (path / META).write_text(json.dumps(meta, indent=1), encoding="utf-8")
    with open(path / DATA, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    return path


def open_episode(path: Path):
    """Open an episode with the reader named in its ``meta.json`` (default: npz)."""
    from .plugins import registry

    path = Path(path)
    fmt = "npz"
    meta_file = path / META
    if meta_file.exists():
        fmt = json.loads(meta_file.read_text(encoding="utf-8")).get("format", "npz")
    return registry.create("episode_reader", fmt, path)
