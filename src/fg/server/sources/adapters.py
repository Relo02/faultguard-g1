"""Source adapters behind ``ITelemetrySource`` (FR1, NFR16). All of them are read-only.

A new kind of source is one class registered with ``@plugin("source", "<kind>")``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, AsyncIterator

import numpy as np

from fg.core.clock import IClock
from fg.core.episodes import open_episode
from fg.core.plugins import plugin
from fg.core.telemetry import Frame, RawSample, StreamSpec
from fg.core.topology import RobotTopology

from .synthetic import BLOCK, SyntheticG1


class BaseSource:
    """Common construction: every adapter receives the clock and the topology."""

    def __init__(self, clock: IClock, topology: RobotTopology, episodes_dir: Path | None = None) -> None:
        self.clock = clock
        self.topology = topology
        self.episodes_dir = episodes_dir
        self.latency = 0.004
        self.t_start = 0.0

    def _rebase(self) -> None:
        rebase = getattr(self.clock, "rebase", None)
        if rebase:
            rebase(self.t_start)

    def close(self) -> None:
        pass


@plugin("source", "replay")
class ReplayAdapter(BaseSource):
    """Replays a recorded episode as if it were live, paced by the clock (1-5x).

    ``cfg["episode"]`` names an episode on disk; ``cfg["reader"]`` passes an opened one
    instead (the harness passes an episode with injected faults). A reader may also say
    how its samples are delivered - sequence numbers and arrival times - through an
    optional ``delivery(stream_id)``; otherwise every sample arrives ``latency_s`` after
    its source time, in order.
    """

    def open(self, cfg: dict) -> None:
        reader = cfg.get("reader")
        if reader is None:
            ref = Path(str(cfg["episode"])).expanduser()
            path = ref if ref.is_absolute() or self.episodes_dir is None else self.episodes_dir / ref
            reader = open_episode(path)
        self.reader = reader
        self.latency = float(cfg.get("latency_s", self.latency))
        self._specs = self.reader.stream_specs()
        starts = [self.reader.samples(s.id)[0][0] for s in self._specs if s.kind != "frames" and len(self.reader.samples(s.id)[0])]
        self.t_start = float(min(starts)) if starts else 0.0
        self._rebase()

    def stream_specs(self) -> list[StreamSpec]:
        return list(self._specs)

    async def stream(self, stream_id: str) -> AsyncIterator[RawSample | Frame]:
        spec = next(s for s in self._specs if s.id == stream_id)
        if spec.kind == "frames":
            for frame in self.reader.frames(stream_id):
                await self.clock.sleep_until(frame.src_ts + self.latency)
                yield Frame(frame.src_ts, frame.src_ts + self.latency, frame.image, frame.media_type, frame.meta)
            return
        ts, values = self.reader.samples(stream_id)
        delivery = getattr(self.reader, "delivery", None)
        if delivery is None:
            seq, rcv = np.arange(len(ts)), ts + self.latency
        else:
            seq, delay = delivery(stream_id)
            rcv = ts + self.latency + delay
        for i in np.argsort(rcv, kind="stable"):
            await self.clock.sleep_until(float(rcv[i]))
            yield RawSample(int(seq[i]), float(ts[i]), float(rcv[i]), values[i])


@plugin("source", "sim")
class SimAdapter(BaseSource):
    """Endless nominal telemetry from the synthetic generator; needs no dataset."""

    def open(self, cfg: dict) -> None:
        self.gen = SyntheticG1(self.topology, seed=int(cfg.get("seed", 7)))
        self.duration = cfg.get("duration_s")
        self.t_start = float(cfg.get("origin_s", 0.0))
        self.latency = float(cfg.get("latency_s", self.latency))
        self._rebase()

    def stream_specs(self) -> list[StreamSpec]:
        return self.gen.specs()

    async def stream(self, stream_id: str) -> AsyncIterator[RawSample | Frame]:
        spec = next(s for s in self.gen.specs() if s.id == stream_id)
        limit = None if self.duration is None else int(float(self.duration) * spec.rate)
        n = 0
        while limit is None or n < limit:
            n1 = n + BLOCK if limit is None else min(n + BLOCK, limit)
            ts = self.t_start + self.gen.times(stream_id, n, n1)
            values = None if spec.kind == "frames" else self.gen.values(stream_id, n, n1)
            for i in range(n1 - n):
                t = float(ts[i])
                await self.clock.sleep_until(t + self.latency)
                if values is None:
                    yield Frame(t, t + self.latency, None, meta={"index": n + i, "note": "synthetic source: no image"})
                else:
                    yield RawSample(n + i, t, t + self.latency, values[i])
            n = n1


@plugin("source", "g1")
class G1Adapter(BaseSource):
    """Live Unitree G1 through ``unitree_sdk2py`` (optional dependency).

    It only *subscribes* to state topics and never creates a publisher (NFR18, IC5).
    Experimental: written against the SDK's documented low-state message and not
    exercised in this repository's tests, which run without a robot.
    """

    def open(self, cfg: dict) -> None:
        try:
            from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        except ImportError as exc:  # pragma: no cover - needs the robot SDK
            raise RuntimeError("the g1 source needs the optional dependency 'unitree_sdk2py'") from exc
        import asyncio  # pragma: no cover

        self._loop = asyncio.get_running_loop()  # pragma: no cover
        self._queues: dict[str, Any] = {}  # pragma: no cover
        self._seq = 0  # pragma: no cover
        self._layout = cfg.get("motor_layout", {})  # pragma: no cover  stream id -> motor indices
        ChannelFactoryInitialize(0, cfg.get("interface"))  # pragma: no cover
        self._sub = ChannelSubscriber(cfg.get("topic", "rt/lowstate"), LowState_)  # pragma: no cover
        self._sub.Init(self._on_state, 10)  # pragma: no cover

    def _on_state(self, msg: Any) -> None:  # pragma: no cover - called from the SDK thread
        now = self.clock.now()
        self._seq += 1
        rows = {sid: [msg.motor_state[i].q for i in idx] for sid, idx in self._layout.items()}
        rows["imu"] = list(msg.imu_state.gyroscope) + list(msg.imu_state.accelerometer)
        for sid, row in rows.items():
            queue = self._queues.get(sid)
            if queue is not None:
                self._loop.call_soon_threadsafe(queue.put_nowait, RawSample(self._seq, now, now, np.asarray(row)))

    def stream_specs(self) -> list[StreamSpec]:  # pragma: no cover
        streams = self.topology.streams
        return [StreamSpec(sid, streams[sid].rate, streams[sid].channels) for sid in [*self._layout, "imu"] if sid in streams]

    async def stream(self, stream_id: str) -> AsyncIterator[RawSample | Frame]:  # pragma: no cover
        import asyncio

        queue = self._queues.setdefault(stream_id, asyncio.Queue(maxsize=1024))
        while True:
            yield await queue.get()

    def close(self) -> None:  # pragma: no cover
        sub = getattr(self, "_sub", None)
        if sub is not None:
            sub.Close()
