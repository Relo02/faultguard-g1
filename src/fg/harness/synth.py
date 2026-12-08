"""A synthetic recording in the native episode format, for trying the system without any
dataset (closed-form motion, not a robot: use real recordings to judge the checks)."""

from __future__ import annotations

from pathlib import Path

from fg.core.config import AppConfig, load_topology
from fg.core.episodes import write_episode
from fg.core.telemetry import StreamSpec
from fg.server.sources.synthetic import SyntheticG1


def write_synthetic(cfg: AppConfig, name: str, duration: float = 60.0, seed: int = 7) -> Path:
    topology = load_topology(cfg.topology)
    gen = SyntheticG1(topology, seed=seed)
    streams = {}
    for spec in gen.specs():
        if spec.kind == "frames":
            continue
        n = int(duration * spec.rate)
        streams[spec.id] = (StreamSpec(spec.id, spec.rate, spec.channels, "samples"), gen.times(spec.id, 0, n),
                            gen.values(spec.id, 0, n))
    return write_episode(cfg.paths.resolved().episodes_dir / name,
                         {"episode": name, "dataset": "synthetic", "task": "synthetic motion", "nominal": True,
                          "seed": seed}, streams)
