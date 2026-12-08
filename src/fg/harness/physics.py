"""Physics simulation of a run for the robot viewer: the joint trajectory of a run becomes the
target of the robot's joint controllers, and MuJoCo computes what the robot then does under
gravity, inertia, torque limits, joint limits and contacts.

What is and is not simulated is in ``fg/config/physics_g1.yaml``. In short: every joint is
simulated; the pelvis follows the recorded odometry, because the recordings do not contain
the balance controller that kept the robot upright.

MuJoCo is optional (``pip install 'faultguard-g1[sim]'``); without it the viewer replays the
trajectories without physics and says so."""

from __future__ import annotations

import re
from importlib import resources
from pathlib import Path

import numpy as np
import yaml

FLOOR = "floor"
PELVIS = "pelvis"
TARGET = "fg_base_target"
HANDS = {"left": "left_wrist_yaw_link", "right": "right_wrist_yaw_link"}


def load_physics(name: str = "physics_g1") -> dict:
    return yaml.safe_load(resources.files("fg.config").joinpath(f"{name}.yaml").read_text(encoding="utf-8"))


def available() -> bool:
    try:
        import mujoco  # noqa: F401
    except Exception:  # noqa: BLE001 - not installed, or no build for this platform
        return False
    return True


def model_path(assets_dir: Path, cfg: dict | None = None) -> Path:
    return Path(assets_dir) / "g1" / (cfg or load_physics())["model"]


def _first(rules: list[dict], name: str) -> dict:
    for rule in rules:
        if re.search(rule["match"], name):
            return rule
    return {}


def build(path: Path, cfg: dict, base: str):
    """The robot's MuJoCo model with position controllers on every joint and, unless the base
    is free, a constraint that makes the pelvis follow a target pose."""
    import mujoco

    text = Path(path).read_text(encoding="utf-8")
    text = text.replace('meshdir="meshes"', f'meshdir="{(Path(path).parent / "meshes").as_posix()}"', 1)
    if base != "free":
        solref = " ".join(str(v) for v in cfg.get("base_solref", [0.01, 1.0]))
        text = text.replace("</mujoco>", f"""
  <worldbody><body name="{TARGET}" mocap="true" pos="0 0 0.793"/></worldbody>
  <equality><weld name="fg_base" body1="{TARGET}" body2="{PELVIS}" relpose="0 0 0 1 0 0 0" solref="{solref}"/></equality>
</mujoco>""")
    model = mujoco.MjModel.from_xml_string(text)
    model.opt.timestep = float(cfg.get("timestep", 0.002))
    model.opt.iterations = int(cfg.get("solver_iterations", 50))
    model.opt.integrator = {"implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
                            "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
                            "euler": mujoco.mjtIntegrator.mjINT_EULER}[cfg.get("integrator", "implicitfast")]
    for a in range(model.nu):
        joint = int(model.actuator_trnid[a, 0])
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        gain = _first(cfg["gains"], name)
        kp, kd = float(gain.get("kp", 40.0)), float(gain.get("kd", 1.0))
        # torque = kp * (ctrl - q) - kd * dq, clipped to the joint's declared torque range
        model.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED
        model.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_AFFINE
        model.actuator_gainprm[a, :3] = [kp, 0.0, 0.0]
        model.actuator_biasprm[a, :3] = [0.0, -kp, -kd]
        model.dof_armature[model.jnt_dofadr[joint]] = float(_first(cfg.get("armature", []), name).get("value", 0.0))
    return model


def _yaw_frame(pos: np.ndarray, quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The recorded base pose in a frame that starts at the origin, heading along +x."""
    w, x, y, z = quat[0]
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = np.cos(-yaw), np.sin(-yaw)
    p = pos - pos[0]
    out_p = np.column_stack([c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1], pos[:, 2]])
    h = np.array([np.cos(-yaw / 2), 0.0, 0.0, np.sin(-yaw / 2)])  # rotation by -yaw about z
    a, b = h, quat
    out_q = np.column_stack([
        a[0] * b[:, 0] - a[1] * b[:, 1] - a[2] * b[:, 2] - a[3] * b[:, 3],
        a[0] * b[:, 1] + a[1] * b[:, 0] + a[2] * b[:, 3] - a[3] * b[:, 2],
        a[0] * b[:, 2] - a[1] * b[:, 3] + a[2] * b[:, 0] + a[3] * b[:, 1],
        a[0] * b[:, 3] + a[1] * b[:, 2] - a[2] * b[:, 1] + a[3] * b[:, 0]])
    out_q /= np.linalg.norm(out_q, axis=1, keepdims=True)
    for k in range(1, len(out_q)):  # the same rotation has two signs: keep the path continuous
        if np.dot(out_q[k], out_q[k - 1]) < 0:
            out_q[k] *= -1
    return out_p, out_q


def base_track(folder: Path | None, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Recorded pose of the pelvis on the time grid, or None if the recording has none."""
    file = Path(folder) / "base" / "pose.npz" if folder is not None else None
    if file is None or not file.exists():
        return None
    with np.load(file) as z:
        ts, pos, quat = z["src_ts"], z["pos"], z["quat"]
    ok = np.isfinite(pos).all(axis=1) & np.isfinite(quat).all(axis=1) & (np.linalg.norm(quat, axis=1) > 0.5)
    if ok.sum() < 2:
        return None
    ts, pos, quat = ts[ok], pos[ok], quat[ok] / np.linalg.norm(quat[ok], axis=1, keepdims=True)
    for k in range(1, len(quat)):
        if np.dot(quat[k], quat[k - 1]) < 0:
            quat[k] *= -1
    p = np.column_stack([np.interp(grid, ts, pos[:, i]) for i in range(3)])
    q = np.column_stack([np.interp(grid, ts, quat[:, i]) for i in range(4)])
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return _yaw_frame(p, q)


def _ground_offset(model, joint_adr: dict[str, int], targets: dict[str, np.ndarray],
                   pos: np.ndarray, quat: np.ndarray) -> float:
    """Height to add to the recorded pelvis so that the lower foot stands on the floor: the
    odometry's zero height is not the floor's."""
    import mujoco

    data = mujoco.MjData(model)
    feet = [g for g in range(model.ngeom)
            if model.geom_contype[g] and "ankle_roll" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or "")]
    if not feet:
        return 0.0
    lowest = []
    for k in range(0, len(pos), max(1, len(pos) // 60)):
        data.qpos[:3], data.qpos[3:7] = pos[k], quat[k]
        for name, adr in joint_adr.items():
            if name in targets:
                data.qpos[adr] = targets[name][k]
        mujoco.mj_kinematics(model, data)
        lowest.append(min(data.geom_xpos[g][2] - model.geom_size[g][0] for g in feet))
    return -float(np.median(lowest))


def simulate(path: Path, grid: np.ndarray, targets: dict[str, np.ndarray],
             base: tuple[np.ndarray, np.ndarray] | None = None, cfg: dict | None = None,
             ground_offset: float | None = None) -> dict:
    """Simulate one run. ``targets``: joint name of the robot description -> angle on ``grid``
    (seconds). ``base``: pose of the pelvis on ``grid`` (positions, quaternions w x y z).

    Returns, on the same grid: the simulated joint angles ``q``, the pelvis pose ``pos`` /
    ``quat``, the hands' positions, and ``metrics`` of how the physics went."""
    import mujoco

    cfg = cfg or load_physics()
    mode = cfg.get("base", "recorded")
    if mode == "recorded" and base is None:
        mode = "fixed"
    model = build(path, cfg, mode)
    data = mujoco.MjData(model)
    n = len(grid)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.actuator_trnid[a, 0])) for a in range(model.nu)]
    qadr = np.array([model.jnt_qposadr[int(model.actuator_trnid[a, 0])] for a in range(model.nu)])
    vadr = np.array([model.jnt_dofadr[int(model.actuator_trnid[a, 0])] for a in range(model.nu)])
    limits = np.array([model.jnt_range[int(model.actuator_trnid[a, 0])] for a in range(model.nu)])
    # joints without a trajectory hold their rest angle
    want = np.column_stack([np.asarray(targets[name], dtype=np.float64) if name in targets
                            else np.full(n, model.qpos0[qadr[a]]) for a, name in enumerate(names)])
    if mode == "recorded":
        pos, quat = np.array(base[0], dtype=np.float64), np.array(base[1], dtype=np.float64)
        if ground_offset is None:
            ground_offset = _ground_offset(model, dict(zip(names, qadr)), targets, pos, quat)
        pos[:, 2] += ground_offset
    else:
        pos = np.tile(model.qpos0[:3], (n, 1))
        quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (n, 1))
        ground_offset = 0.0
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, FLOOR)
    hands = {side: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body) for side, body in HANDS.items()}
    torque_limit = np.array([model.jnt_actfrcrange[int(model.actuator_trnid[a, 0])][1] for a in range(model.nu)])
    torque_limit[torque_limit <= 0] = np.inf

    # ---- start: the first pose, at rest ---------------------------------------------------
    data.qpos[:3], data.qpos[3:7] = pos[0], quat[0]
    data.qpos[qadr] = np.clip(want[0], limits[:, 0], limits[:, 1])
    data.ctrl[:] = want[0]
    if mode != "free":
        data.mocap_pos[0], data.mocap_quat[0] = pos[0], quat[0]
    dt = model.opt.timestep
    for _ in range(int(float(cfg.get("settle_s", 0.5)) / dt)):
        mujoco.mj_step(model, data)

    out_q = np.zeros((n, model.nu))
    out_pos, out_quat = np.zeros((n, 3)), np.zeros((n, 4))
    out_hand = {side: np.zeros((n, 3)) for side in hands}
    saturated = np.zeros(model.nu)
    peak = np.zeros(model.nu)
    self_contact = np.zeros(n, dtype=bool)
    foot_contact = np.zeros(n, dtype=bool)
    steps = 0
    t0 = float(grid[0])
    for k in range(n):
        t_end = float(grid[k]) - t0
        while steps * dt < t_end - 1e-12:
            t = steps * dt + t0
            j = min(max(int(np.searchsorted(grid, t, side="right")) - 1, 0), n - 2) if n > 1 else 0
            w = 0.0 if n < 2 else min(max((t - grid[j]) / (grid[j + 1] - grid[j]), 0.0), 1.0)
            j1 = min(j + 1, n - 1)
            data.ctrl[:] = (1 - w) * want[j] + w * want[j1]
            if mode != "free":
                data.mocap_pos[0] = (1 - w) * pos[j] + w * pos[j1]
                q = (1 - w) * quat[j] + w * quat[j1]
                data.mocap_quat[0] = q / np.linalg.norm(q)
            mujoco.mj_step(model, data)
            steps += 1
            force = np.abs(data.actuator_force)
            saturated += force >= 0.98 * torque_limit
            peak = np.maximum(peak, force)
            for c in data.contact[:data.ncon]:
                if c.dist >= 0:
                    continue
                if c.geom1 == floor or c.geom2 == floor:
                    foot_contact[k] = True
                else:
                    self_contact[k] = True
        out_q[k] = data.qpos[qadr]
        out_pos[k], out_quat[k] = data.qpos[:3], data.qpos[3:7]
        for side, body in hands.items():
            out_hand[side][k] = data.xpos[body]
    error = out_q - want
    rms = np.sqrt(np.mean(error ** 2, axis=0))
    worst = np.argsort(-rms)[:5]
    fell = bool(out_pos[:, 2].min() < 0.4)
    metrics = {
        "base": mode, "steps": steps, "timestep_s": dt, "ground_offset_m": round(float(ground_offset), 3),
        "tracking_rms_rad": round(float(np.sqrt(np.mean(error ** 2))), 4),
        "worst_tracking": [{"joint": names[i], "rms_rad": round(float(rms[i]), 4),
                            "max_rad": round(float(np.abs(error[:, i]).max()), 4)} for i in worst],
        "torque_saturated": [{"joint": names[i], "share": round(float(saturated[i] / max(steps, 1)), 3),
                              "peak_nm": round(float(peak[i]), 1)}
                             for i in np.argsort(-saturated)[:5] if saturated[i] > 0],
        "self_contact_share": round(float(self_contact.mean()), 3),
        "foot_contact_share": round(float(foot_contact.mean()), 3),
        "fell": fell,
    }
    return {"joints": names, "q": out_q, "pos": out_pos, "quat": out_quat, "hands": out_hand,
            "target": want, "metrics": metrics, "ground_offset": float(ground_offset)}
