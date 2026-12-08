"""Physics simulation behind the robot viewer."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from fg.harness import physics
from fg.harness import viewer


def _assets() -> Path:
    return Path(os.environ.get("FG_DATA_DIR", "data")) / "assets"


def test_base_pose_starts_at_origin_heading_forward(tmp_path):
    # a robot facing +y (yaw 90 degrees) that walks 1 m straight ahead
    n = 50
    half = np.pi / 4
    (tmp_path / "base").mkdir()
    np.savez(tmp_path / "base" / "pose.npz", src_ts=np.linspace(0, 5, n),
             pos=np.column_stack([np.full(n, 3.0), np.linspace(2, 3, n), np.full(n, 0.7)]),
             quat=np.tile([np.cos(half), 0, 0, np.sin(half)], (n, 1)))
    pos, quat = physics.base_track(tmp_path, np.linspace(0, 5, 20))
    assert np.allclose(pos[0], [0, 0, 0.7]) and np.allclose(pos[-1], [1, 0, 0.7], atol=1e-6)
    assert np.allclose(np.abs(quat), [1, 0, 0, 0], atol=1e-6)
    assert physics.base_track(tmp_path / "missing", np.linspace(0, 5, 20)) is None


def test_viewer_says_when_physics_is_unavailable(monkeypatch, tmp_path):
    monkeypatch.setattr(physics, "available", lambda: False)
    out = viewer.physics_scene(object(), tmp_path)
    assert out["state"] == "unavailable" and "sim" in out["hint"]


needs_engine = pytest.mark.skipif(
    not physics.available() or not physics.model_path(_assets()).exists(),
    reason="needs MuJoCo (pip install '.[sim]') and the robot model (fg assets fetch)")


def _reach(n: int, elbow: float) -> dict[str, np.ndarray]:
    return {"left_elbow_joint": np.linspace(0.3, elbow, n), "right_elbow_joint": np.linspace(0.3, elbow, n)}


@needs_engine
def test_joints_follow_a_feasible_motion_and_not_an_impossible_one():
    grid = np.arange(0, 2.0, 1 / 30)
    cfg = physics.load_physics()
    path = physics.model_path(_assets(), cfg)
    smooth = physics.simulate(path, grid, _reach(len(grid), 0.9), None, cfg)
    assert smooth["metrics"]["base"] == "fixed" and not smooth["metrics"]["fell"]
    assert smooth["metrics"]["tracking_rms_rad"] < 0.05 and not smooth["metrics"]["torque_saturated"]
    assert smooth["q"].shape == (len(grid), len(smooth["joints"])) and smooth["pos"].shape == (len(grid), 3)
    # an elbow asked to jump by 1.5 rad between two samples: the motor cannot do it
    jump = _reach(len(grid), 0.3)
    jump["right_elbow_joint"] = np.where(np.arange(len(grid)) % 2 == 0, 0.3, 1.8)
    rough = physics.simulate(path, grid, jump, None, cfg)
    names = [s["joint"] for s in rough["metrics"]["torque_saturated"]]
    assert "right_elbow_joint" in names and rough["metrics"]["tracking_rms_rad"] > smooth["metrics"]["tracking_rms_rad"]


@needs_engine
def test_a_free_base_falls_without_the_balance_controller():
    grid = np.arange(0, 3.0, 1 / 30)
    cfg = {**physics.load_physics(), "base": "free"}
    out = physics.simulate(physics.model_path(_assets(), cfg), grid, {}, None, cfg)
    assert out["metrics"]["base"] == "free" and out["metrics"]["fell"]
