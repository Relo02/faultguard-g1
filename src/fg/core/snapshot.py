"""Immutable snapshots of telemetry and read-only window views (FR6, FR21)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

Gap = tuple[float, float]


def _frozen(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a)
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class StreamSlice:
    """The samples of one stream inside a snapshot, in source-time order."""

    stream: str
    channels: tuple[str, ...]
    rate: float
    values: np.ndarray  # (n, channels) float64, NaN where invalid
    valid: np.ndarray  # (n, channels) bool
    seq: np.ndarray  # (n,) int64
    src_ts: np.ndarray  # (n,) float64
    rcv_ts: np.ndarray  # (n,) float64
    gaps: tuple[Gap, ...] = ()

    @classmethod
    def build(cls, stream, channels, rate, values, valid, seq, src_ts, rcv_ts, gaps=()):
        width = len(channels)  # explicit: an interval without samples still has a shape
        return cls(
            stream,
            tuple(channels),
            float(rate),
            _frozen(np.array(values, dtype=np.float64).reshape(len(src_ts), width)),
            _frozen(np.array(valid, dtype=bool).reshape(len(src_ts), width)),
            _frozen(np.array(seq, dtype=np.int64)),
            _frozen(np.array(src_ts, dtype=np.float64)),
            _frozen(np.array(rcv_ts, dtype=np.float64)),
            tuple((float(a), float(b)) for a, b in gaps),
        )

    def __len__(self) -> int:
        return int(self.src_ts.shape[0])


class StreamWindow:
    """Views (no copies) of one stream restricted to one window."""

    __slots__ = ("slice", "lo", "hi")

    def __init__(self, sl: StreamSlice, lo: int, hi: int) -> None:
        self.slice, self.lo, self.hi = sl, lo, hi

    @property
    def n(self) -> int:
        return self.hi - self.lo

    @property
    def rate(self) -> float:
        return self.slice.rate

    @property
    def values(self) -> np.ndarray:
        return self.slice.values[self.lo : self.hi]

    @property
    def valid(self) -> np.ndarray:
        return self.slice.valid[self.lo : self.hi]

    @property
    def seq(self) -> np.ndarray:
        return self.slice.seq[self.lo : self.hi]

    @property
    def src_ts(self) -> np.ndarray:
        return self.slice.src_ts[self.lo : self.hi]

    @property
    def rcv_ts(self) -> np.ndarray:
        return self.slice.rcv_ts[self.lo : self.hi]

    def channel(self, index: int) -> np.ndarray:
        return self.slice.values[self.lo : self.hi, index]

    def channel_valid(self, index: int) -> np.ndarray:
        return self.slice.valid[self.lo : self.hi, index]

    def sample_range(self) -> tuple[str, int, int] | None:
        if self.hi <= self.lo:
            return None
        return (self.slice.stream, int(self.slice.seq[self.lo]), int(self.slice.seq[self.hi - 1]))


class WindowView:
    """A read-only slice of a snapshot covering one analysis window ``[t0, t1)``."""

    __slots__ = ("snapshot", "index", "t0", "t1", "_bounds")

    def __init__(self, snapshot: "Snapshot", index: int, t0: float, t1: float, bounds=None):
        self.snapshot, self.index, self.t0, self.t1 = snapshot, index, t0, t1
        self._bounds = bounds

    @property
    def length(self) -> float:
        return self.t1 - self.t0

    def has(self, stream: str) -> bool:
        return stream in self.snapshot.slices

    def stream(self, stream: str) -> StreamWindow | None:
        sl = self.snapshot.slices.get(stream)
        if sl is None:
            return None
        if self._bounds is not None and stream in self._bounds:
            lo, hi = self._bounds[stream]
        else:
            lo = int(np.searchsorted(sl.src_ts, self.t0, side="left"))
            hi = int(np.searchsorted(sl.src_ts, self.t1, side="left"))
        return StreamWindow(sl, lo, hi)

    def gaps(self, stream: str) -> list[Gap]:
        sl = self.snapshot.slices.get(stream)
        if sl is None:
            return []
        return [(max(a, self.t0), min(b, self.t1)) for a, b in sl.gaps if a < self.t1 and b > self.t0]

    def gap_overlap(self, stream: str) -> float:
        return float(sum(b - a for a, b in self.gaps(stream)))


@dataclass(frozen=True)
class Snapshot:
    """An immutable copy of a set of streams over an interval, with a content digest."""

    t0: float
    t1: float
    slices: dict[str, StreamSlice]
    digest: str

    @classmethod
    def build(cls, t0: float, t1: float, slices: dict[str, StreamSlice]) -> "Snapshot":
        h = hashlib.sha256()
        h.update(np.array([t0, t1], dtype=np.float64).tobytes())
        for name in sorted(slices):
            sl = slices[name]
            h.update(name.encode())
            for arr in (sl.values, sl.valid, sl.seq, sl.src_ts, sl.rcv_ts):
                h.update(arr.tobytes())
            h.update(np.array(sl.gaps, dtype=np.float64).tobytes())
        return cls(float(t0), float(t1), dict(slices), h.hexdigest())

    def window(self, t0: float, t1: float, index: int = 0) -> WindowView:
        return WindowView(self, index, t0, t1)

    def windows(self, t0: float, t1: float, length: float, hop: float) -> list[WindowView]:
        """Analysis windows of ``[t0, t1]``; sample bounds are computed once per stream."""
        starts = window_starts(t0, t1, length, hop)
        bounds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name, sl in self.slices.items():
            bounds[name] = (
                np.searchsorted(sl.src_ts, starts, side="left"),
                np.searchsorted(sl.src_ts, starts + length, side="left"),
            )
        return [
            WindowView(
                self,
                k,
                float(s),
                float(s + length),
                {n: (int(b[0][k]), int(b[1][k])) for n, b in bounds.items()},
            )
            for k, s in enumerate(starts)
        ]

    # ---- persistence (the evidence view plots archived snapshots; runs are replayable) ---
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        meta = {"t0": self.t0, "t1": self.t1, "digest": self.digest, "streams": {}}
        for name, sl in self.slices.items():
            meta["streams"][name] = {
                "channels": list(sl.channels),
                "rate": sl.rate,
                "gaps": [list(g) for g in sl.gaps],
            }
            for key in ("values", "valid", "seq", "src_ts", "rcv_ts"):
                arrays[f"{name}/{key}"] = getattr(sl, key)
        arrays["__meta__"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
        with open(path, "wb") as fh:
            np.savez_compressed(fh, **arrays)

    @classmethod
    def load(cls, path: Path) -> "Snapshot":
        with np.load(path) as data:
            meta = json.loads(bytes(data["__meta__"]).decode())
            slices = {
                name: StreamSlice.build(
                    name,
                    info["channels"],
                    info["rate"],
                    *(data[f"{name}/{k}"] for k in ("values", "valid", "seq", "src_ts", "rcv_ts")),
                    gaps=info["gaps"],
                )
                for name, info in meta["streams"].items()
            }
        return cls(meta["t0"], meta["t1"], slices, meta["digest"])


def window_starts(t0: float, t1: float, length: float, hop: float) -> np.ndarray:
    span = t1 - t0
    if span + 1e-9 < length:
        return np.zeros(0)
    n = int(np.floor((span - length) / hop + 1e-9)) + 1
    return t0 + hop * np.arange(n)
