"""Deterministic generator of nominal G1-like telemetry.

It is a kinematic stand-in, not a physics simulation: commanded joints follow smooth
targets with a small lag and sensor noise, uncommanded joints sway, the IMU and the hand
pressure are consistent with them. Every value is a closed-form function of the sample
index and the seed, so any block can be generated independently and reproducibly.
"""

from __future__ import annotations

import numpy as np

from fg.core.telemetry import StreamSpec
from fg.core.topology import RobotTopology

BLOCK = 256
LAG_S = 0.05
NOISE = {"joint_state": 8e-4, "imu": 3e-3, "pressure": 6.0, "odometry": 1e-3}
PRESSURE_LEVEL = 101500.0


class SyntheticG1:
    def __init__(self, topology: RobotTopology, seed: int = 7, camera_rate: float = 5.0) -> None:
        self.topology = topology
        self.seed = int(seed)
        self.camera_rate = camera_rate
        self._index = {sid: i for i, sid in enumerate(topology.streams)}
        rng = np.random.default_rng([self.seed, 99])
        self._joint: dict[str, dict] = {}
        for c in topology.components.values():
            if "angle" not in c.signals:
                continue
            lo, hi = (c.lower if c.lower is not None else -1.0), (c.upper if c.upper is not None else 1.0)
            self._joint[c.name] = {
                "mid": 0.5 * (lo + hi), "amp": min(0.35, 0.12 * (hi - lo)),
                "f": rng.uniform([0.15, 0.5], [0.4, 0.9]), "ph": rng.uniform(0, 2 * np.pi, 2),
                "commanded": c.commanded, "hand": c.cls == "hand_joint",
                "grasp_ph": 0.0 if (c.region or "").startswith("left") else 1.3,
            }

    def specs(self) -> list[StreamSpec]:
        return [
            StreamSpec(sid, self.camera_rate if s.kind == "frames" else s.rate, s.channels,
                       "frames" if s.kind == "frames" else "samples")
            for sid, s in self.topology.streams.items()
        ]

    # ---- signal models -------------------------------------------------------------
    def _target(self, name: str, t: np.ndarray) -> np.ndarray:
        j = self._joint[name]
        own = 0.6 * np.sin(2 * np.pi * j["f"][0] * t + j["ph"][0]) + 0.4 * np.sin(2 * np.pi * j["f"][1] * t + j["ph"][1])
        if j["hand"]:
            own = 0.7 * np.sin(2 * np.pi * 0.08 * t + j["grasp_ph"]) + 0.3 * own
        if not j["commanded"]:
            own = 0.25 * own
        return j["mid"] + j["amp"] * own

    def _noise(self, stream: str, n0: int, n1: int, channels: int) -> np.ndarray:
        out = np.empty((n1 - n0, channels))
        b0, b1 = n0 // BLOCK, (n1 - 1) // BLOCK
        for b in range(b0, b1 + 1):
            block = np.random.default_rng([self.seed, self._index[stream], b]).standard_normal((BLOCK, channels))
            lo, hi = max(n0, b * BLOCK), min(n1, (b + 1) * BLOCK)
            out[lo - n0 : hi - n0] = block[lo - b * BLOCK : hi - b * BLOCK]
        return out

    def times(self, stream: str, n0: int, n1: int) -> np.ndarray:
        info = self.topology.streams[stream]
        rate = self.camera_rate if info.kind == "frames" else info.rate
        return np.arange(n0, n1) / rate

    def values(self, stream: str, n0: int, n1: int) -> np.ndarray:
        """Values (n1-n0, channels) of samples ``n0 .. n1-1`` of a stream."""
        info = self.topology.streams[stream]
        t = self.times(stream, n0, n1)
        ch = len(info.channels)
        z = self._noise(stream, n0, n1, ch)
        if info.kind == "joint_command":
            return np.column_stack([self._target(name, t) for name in info.channels])
        if info.kind == "joint_state":
            clean = np.column_stack([self._target(name, t - LAG_S) for name in info.channels])
            return clean + NOISE["joint_state"] * z
        if info.kind == "imu":
            sway = 0.02 * np.column_stack([np.sin(2 * np.pi * f * t + p) for f, p in ((0.4, 0.0), (0.55, 1.0), (0.3, 2.0))])
            accel = np.column_stack([0.05 * np.sin(2 * np.pi * 0.4 * t), 0.05 * np.cos(2 * np.pi * 0.55 * t), np.full_like(t, 9.81)])
            return np.hstack([sway, accel]) + NOISE["imu"] * z * np.array([1, 1, 1, 6, 6, 6])
        if info.kind == "pressure":  # pads read a steady level with small noise, as the real ones do
            return PRESSURE_LEVEL + NOISE["pressure"] * z
        if info.kind == "odometry":
            pos = np.column_stack([0.05 * np.sin(0.2 * t), 0.05 * np.cos(0.15 * t), np.full_like(t, 0.78)])
            vel = np.column_stack([0.01 * np.cos(0.2 * t), -0.0075 * np.sin(0.15 * t), np.zeros_like(t)])
            return np.hstack([pos, vel])[:, :ch] + NOISE["odometry"] * z
        return z
