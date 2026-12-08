"""Episodes on disk as the harness sees them: listing, train/evaluation split, and a
lockstep replay that yields the same analysis windows the server would compute."""

from __future__ import annotations

import asyncio
import fnmatch
import zlib
from pathlib import Path
from typing import Sequence

from fg.core.clock import SimClock
from fg.core.config import AppConfig
from fg.core.episodes import META, open_episode
from fg.core.plugins import registry
from fg.core.snapshot import WindowView
from fg.core.topology import RobotTopology


def list_episodes(episodes_dir: Path, pattern: str | None = None) -> list[str]:
    """Names (paths relative to ``episodes_dir``, with ``/``) of the episodes found."""
    root = Path(episodes_dir)
    names = sorted(p.parent.relative_to(root).as_posix() for p in root.rglob(META))
    return [n for n in names if pattern is None or fnmatch.fnmatch(n, pattern)]


def split(episodes: Sequence[str], eval_share: float = 0.4) -> tuple[list[str], list[str]]:
    """(training, evaluation) episodes. The split is by episode and depends only on each
    episode's name, so models are never evaluated on recordings they were fitted to and
    importing further episodes moves none of the existing ones (DD 2.7.6)."""
    train, held_out = [], []
    for name in episodes:
        (held_out if zlib.crc32(name.encode()) % 1000 < 1000 * eval_share else train).append(name)
    return train, held_out


async def areplay_windows(cfg: AppConfig, topology: RobotTopology, reader) -> list[WindowView]:
    """Record the whole episode in lockstep and cut it into analysis windows."""
    import fg.server.sources  # noqa: F401  (registers the replay adapter)
    from fg.server.recorder import TelemetryRecorder

    clock = SimClock()
    source = registry.create("source", "replay", clock, topology)
    source.open({"reader": reader})
    recorder = TelemetryRecorder(source, cfg.recorder, clock)
    ends = [ts[-1] for ts, _ in (reader.samples(s.id) for s in reader.stream_specs() if s.kind != "frames") if len(ts)]
    await recorder.pump_until(float(max(ends, default=source.t_start)) + 1.0)
    t0, t1 = recorder.retained() or (source.t_start, source.t_start)
    snapshot = recorder.snapshot(recorder.stream_ids(), t0, t1)
    return snapshot.windows(t0, t1, cfg.stage.window_s, cfg.stage.hop_s)


def replay_windows(cfg: AppConfig, topology: RobotTopology, reader) -> list[WindowView]:
    """Synchronous form of :func:`areplay_windows`. Called from inside a running event
    loop (a notebook, an async test) it does the replay on a thread of its own."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(areplay_windows(cfg, topology, reader))
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(1) as pool:
        return pool.submit(asyncio.run, areplay_windows(cfg, topology, reader)).result()


def open_named(episodes_dir: Path, name: str):
    return open_episode(Path(episodes_dir) / name)
