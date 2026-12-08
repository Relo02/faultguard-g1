"""Telemetry value objects and the single source interface (FR1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class StreamSpec:
    id: str
    rate: float
    channels: tuple[str, ...] = ()
    kind: str = "samples"  # "samples" or "frames"


@dataclass(frozen=True)
class RawSample:
    """One multi-channel sample as delivered by a source."""

    seq: int
    src_ts: float
    rcv_ts: float
    values: Any  # sequence of floats; None or non-numeric entries are recorded as invalid

    def replace(self, **changes: Any) -> "RawSample":
        data = {"seq": self.seq, "src_ts": self.src_ts, "rcv_ts": self.rcv_ts, "values": self.values}
        data.update(changes)
        return RawSample(**data)


@dataclass(frozen=True)
class Frame:
    src_ts: float
    rcv_ts: float
    image: bytes | None = None
    media_type: str = "image/jpeg"
    meta: dict = field(default_factory=dict)


@runtime_checkable
class ITelemetrySource(Protocol):
    """Read-only access to the streams of one robot (NFR18). No method sends anything."""

    def open(self, cfg: dict) -> None: ...

    def stream_specs(self) -> list[StreamSpec]: ...

    def stream(self, stream_id: str) -> AsyncIterator[RawSample | Frame]: ...

    def close(self) -> None: ...


def as_values(values: Any, channels: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw values to (float array, validity mask); invalid entries become NaN."""
    out = np.full(channels, np.nan)
    if values is None:
        return out, np.zeros(channels, dtype=bool)
    try:
        arr = np.asarray(values, dtype=float).ravel()
    except (TypeError, ValueError):
        arr = np.full(len(values) if hasattr(values, "__len__") else 0, np.nan)
        for i, v in enumerate(values if hasattr(values, "__iter__") else ()):
            try:
                arr[i] = float(v)
            except (TypeError, ValueError):
                pass
    n = min(channels, arr.size)
    out[:n] = arr[:n]
    valid = np.isfinite(out)
    out[~valid] = np.nan
    return out, valid
