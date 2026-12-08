"""Buffers of the Telemetry Recorder (DD 2.4.1). No diagnostic logic lives here."""

from __future__ import annotations

import heapq
from collections import deque

import numpy as np

from fg.core.snapshot import Gap, StreamSlice
from fg.core.telemetry import Frame, RawSample, StreamSpec, as_values


class ReorderBuffer:
    """Min-heap on source time with a watermark (latest source time minus W_late).

    Samples older than the watermark when they arrive are counted and dropped (FR4).
    """

    def __init__(self, lateness: float) -> None:
        self.lateness = lateness
        self.heap: list[tuple[float, int, RawSample]] = []
        self.latest = float("-inf")
        self.released = float("-inf")
        self.too_late = 0
        self.reordered = 0
        self._tie = 0

    @property
    def watermark(self) -> float:
        return self.latest - self.lateness

    def push(self, s: RawSample) -> bool:
        if s.src_ts <= self.released or s.src_ts < self.watermark:
            self.too_late += 1
            return False
        if s.src_ts < self.latest:
            self.reordered += 1
        self.latest = max(self.latest, s.src_ts)
        self._tie += 1
        heapq.heappush(self.heap, (s.src_ts, self._tie, s))
        return True

    def pop_ready(self) -> list[RawSample]:
        out = []
        wm = self.watermark
        while self.heap and self.heap[0][0] <= wm:
            ts, _, s = heapq.heappop(self.heap)
            self.released = ts
            out.append(s)
        return out


class GapLog:
    """Intervals in which a stream had no sample for longer than T_gap (FR5)."""

    def __init__(self, t_gap: float, horizon: float) -> None:
        self.t_gap = t_gap
        self.horizon = horizon
        self.gaps: deque[Gap] = deque()
        self.last_ts: float | None = None
        self.total = 0

    def observe(self, src_ts: float) -> None:
        if self.last_ts is not None and src_ts - self.last_ts > self.t_gap:
            self.gaps.append((self.last_ts, src_ts))
            self.total += 1
        self.last_ts = src_ts
        while self.gaps and self.gaps[0][1] < src_ts - self.horizon:
            self.gaps.popleft()

    def within(self, t0: float, t1: float, now: float | None = None) -> list[Gap]:
        """Gaps overlapping ``[t0, t1]``, including one still open at ``now``."""
        out = [(a, b) for a, b in self.gaps if a < t1 and b > t0]
        end = t1 if now is None else min(t1, now)
        if self.last_ts is None:
            if end > t0 + self.t_gap:
                out.append((t0, end))
        elif end - self.last_ts > self.t_gap and self.last_ts < t1:
            out.append((self.last_ts, end))
        return out


class StreamBuffer:
    """Preallocated ring for one stream: constant memory (NFR5).

    Samples enter through the reorder buffer and are committed in source-time order.
    Invalid values are masked, never replaced (FR5).
    """

    def __init__(self, spec: StreamSpec, retention: float, lateness: float, t_gap: float) -> None:
        self.spec = spec
        self.channels = max(1, len(spec.channels))
        self.retention = retention
        self.capacity = max(16, int(np.ceil(1.5 * retention * spec.rate)))
        self.values = np.full((self.capacity, self.channels), np.nan)
        self.valid = np.zeros((self.capacity, self.channels), dtype=bool)
        self.seq = np.zeros(self.capacity, dtype=np.int64)
        self.src_ts = np.zeros(self.capacity)
        self.rcv_ts = np.zeros(self.capacity)
        self.reorder = ReorderBuffer(lateness)
        self.gaps = GapLog(t_gap, horizon=1.5 * retention)
        self.head = 0  # next write position
        self.size = 0
        self.received = 0
        self.committed = 0
        self.invalid_values = 0
        self.lost = 0
        self._last_seq: int | None = None

    def push(self, s: RawSample) -> None:
        self.received += 1
        if self.reorder.push(s):
            for ready in self.reorder.pop_ready():
                self._commit(ready)

    def _commit(self, s: RawSample) -> None:
        values, valid = as_values(s.values, self.channels)
        i = self.head
        self.values[i], self.valid[i] = values, valid
        self.seq[i], self.src_ts[i], self.rcv_ts[i] = s.seq, s.src_ts, s.rcv_ts
        self.head = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self.committed += 1
        self.invalid_values += int((~valid).sum())
        if self._last_seq is not None and s.seq > self._last_seq + 1:
            self.lost += s.seq - self._last_seq - 1
        self._last_seq = max(s.seq, self._last_seq or s.seq)
        self.gaps.observe(s.src_ts)

    def _order(self) -> np.ndarray:
        return (self.head - self.size + np.arange(self.size)) % self.capacity

    @property
    def latest(self) -> float | None:
        return float(self.src_ts[(self.head - 1) % self.capacity]) if self.size else None

    @property
    def oldest(self) -> float | None:
        if not self.size:
            return None
        oldest = float(self.src_ts[(self.head - self.size) % self.capacity])
        return max(oldest, self.latest - self.retention)

    def slice(self, t0: float, t1: float, now: float | None = None) -> StreamSlice:
        """An immutable copy of the committed samples with ``t0 <= src_ts < t1``."""
        order = self._order()
        ts = self.src_ts[order]
        lo, hi = np.searchsorted(ts, t0, side="left"), np.searchsorted(ts, t1, side="left")
        idx = order[lo:hi]
        return StreamSlice.build(
            self.spec.id, self.spec.channels or ("value",), self.spec.rate,
            self.values[idx], self.valid[idx], self.seq[idx], self.src_ts[idx], self.rcv_ts[idx],
            gaps=self.gaps.within(t0, t1, now),
        )


class FrameStore:
    """The latest N_f camera frames (FR7)."""

    def __init__(self, n: int) -> None:
        self.ring: deque[Frame] = deque(maxlen=n)
        self.received = 0

    def add(self, f: Frame) -> None:
        self.ring.append(f)
        self.received += 1

    def latest(self, n: int) -> list[Frame]:
        return list(self.ring)[-n:]

    def between(self, t0: float, t1: float, n: int) -> list[Frame]:
        """At most ``n`` retained frames of [t0, t1], spread evenly over it."""
        inside = [f for f in self.ring if t0 <= f.src_ts <= t1]
        if len(inside) <= n:
            return inside
        if n == 1:
            return [inside[len(inside) // 2]]
        return [inside[round(k * (len(inside) - 1) / (n - 1))] for k in range(n)]
