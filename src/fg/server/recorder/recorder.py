"""Telemetry Recorder: continuous buffering and immutable snapshots (FR2-FR8)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Iterable, Protocol

from fg.core.clock import IClock
from fg.core.config import RecorderConfig
from fg.core.snapshot import Snapshot
from fg.core.telemetry import Frame, ITelemetrySource, RawSample, StreamSpec

from .buffers import FrameStore, StreamBuffer


@dataclass
class StreamStatus:
    stream: str
    rate: float
    retained_from: float | None
    retained_to: float | None
    received: int
    committed: int
    too_late: int
    reordered: int
    lost: int
    gaps: int
    invalid_values: int
    recent_gaps: list[tuple[float, float]] = field(default_factory=list)
    active: bool = True


@dataclass
class RecordingStatus:
    source_time: float | None
    retention_s: float
    streams: list[StreamStatus]
    frames: int

    def as_dict(self) -> dict:
        return {
            "source_time": self.source_time, "retention_s": self.retention_s, "frames": self.frames,
            "streams": [vars(s) for s in self.streams],
        }


class ISnapshotProvider(Protocol):
    def snapshot(self, streams: Iterable[str], t0: float, t1: float) -> Snapshot: ...
    def frames(self, n: int, t0: float | None = None, t1: float | None = None) -> list[Frame]: ...
    def status(self) -> RecordingStatus: ...
    def source_time(self) -> float | None: ...
    def retained(self) -> tuple[float, float] | None: ...


class TelemetryRecorder:
    """Ingests every stream into its ring buffer and serves snapshots.

    Two drivers feed it: :meth:`run` (one task per stream, real time) and
    :meth:`pump_until` (lockstep: samples are merged deterministically by receive time).
    It never evaluates a check (FR8).
    """

    def __init__(self, source: ITelemetrySource, cfg: RecorderConfig, clock: IClock) -> None:
        self.source = source
        self.cfg = cfg
        self.clock = clock
        self.buffers: dict[str, StreamBuffer] = {}
        self.frame_store = FrameStore(cfg.frames)
        self._specs: dict[str, StreamSpec] = {}
        self._iters: dict[str, object] = {}
        self._pending: dict[str, RawSample | Frame | None] = {}
        self._tasks: list[asyncio.Task] = []
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        for spec in self.source.stream_specs():
            self._specs[spec.id] = spec
            if spec.kind != "frames":
                self.buffers[spec.id] = StreamBuffer(
                    spec, self.cfg.retention_s, self.cfg.lateness_s, self.cfg.gap_s
                )
        self._started = True

    # ---- ingestion -----------------------------------------------------------------
    def ingest(self, stream_id: str, item: RawSample | Frame) -> None:
        if isinstance(item, Frame):
            self.frame_store.add(item)
            return
        buf = self.buffers.get(stream_id)
        if buf is not None:
            buf.push(item)

    async def run(self) -> None:
        """Real-time ingestion: one task per stream, until cancelled or the source ends."""
        self.start()
        self._tasks = [asyncio.create_task(self._ingest(sid), name=f"ingest:{sid}") for sid in self._specs]
        try:
            await asyncio.gather(*self._tasks)
        finally:
            for task in self._tasks:
                task.cancel()

    async def _ingest(self, stream_id: str) -> None:
        async for item in self.source.stream(stream_id):
            self.ingest(stream_id, item)

    async def pump_until(self, t: float) -> None:
        """Lockstep ingestion of every sample received up to source time ``t``.

        Streams are merged by (receive time, stream order), so the content of the
        buffers depends only on the source, never on task scheduling.
        """
        self.start()
        order = list(self._specs)
        for sid in order:
            if sid not in self._iters:
                self._iters[sid] = self.source.stream(sid).__aiter__()
                self._pending[sid] = await self._next(sid)
        while True:
            best = None
            for sid in order:
                item = self._pending[sid]
                if item is not None and item.rcv_ts <= t and (best is None or item.rcv_ts < self._pending[best].rcv_ts):
                    best = sid
            if best is None:
                break
            self.ingest(best, self._pending[best])
            self._pending[best] = await self._next(best)
        setter = getattr(self.clock, "set", None)
        if setter:
            setter(t)

    async def _next(self, sid: str):
        try:
            return await self._iters[sid].__anext__()
        except StopAsyncIteration:
            return None

    # ---- ISnapshotProvider ---------------------------------------------------------
    def source_time(self) -> float | None:
        """Latest committed source time: the system's notion of *now*.

        It trails the newest received sample by W_late, so everything up to it is final.
        """
        latest = [b.latest for b in self.buffers.values() if b.latest is not None]
        return max(latest) if latest else None

    def retained(self) -> tuple[float, float] | None:
        now = self.source_time()
        if now is None:
            return None
        oldest = [b.oldest for b in self.buffers.values() if b.oldest is not None]
        return (max(min(oldest), now - self.cfg.retention_s), now)

    def snapshot(self, streams: Iterable[str], t0: float, t1: float) -> Snapshot:
        now = self.source_time()
        slices = {
            sid: self.buffers[sid].slice(t0, t1, now) for sid in sorted(set(streams)) if sid in self.buffers
        }
        return Snapshot.build(t0, t1, slices)

    def frames(self, n: int, t0: float | None = None, t1: float | None = None) -> list[Frame]:
        if t0 is None or t1 is None:
            return self.frame_store.latest(n)
        return self.frame_store.between(t0, t1, n)

    def status(self) -> RecordingStatus:
        now = self.source_time()
        streams = []
        for sid, b in self.buffers.items():
            active = b.latest is not None and now is not None and now - b.latest <= max(self.cfg.gap_s, 1.0)
            streams.append(StreamStatus(
                stream=sid, rate=b.spec.rate, retained_from=b.oldest, retained_to=b.latest,
                received=b.received, committed=b.committed, too_late=b.reorder.too_late,
                reordered=b.reorder.reordered, lost=b.lost, gaps=b.gaps.total,
                invalid_values=b.invalid_values, recent_gaps=list(b.gaps.gaps)[-5:], active=active,
            ))
        return RecordingStatus(now, self.cfg.retention_s, streams, len(self.frame_store.ring))

    def stream_ids(self) -> list[str]:
        return list(self.buffers)
