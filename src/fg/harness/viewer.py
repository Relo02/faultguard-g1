"""Data of the 3D robot viewer for one analysis: joint trajectories of the analysed run, of
the orchestrator's corrected run and (once the truth is revealed) of the original recording,
the per-link fault likelihood over time, and the camera and depth streams."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from fg.core.topology import Component, RobotTopology

from . import physics as engine
from .assets import describe_assets

RATE = 30.0          # frames per second of the trajectories sent to the page
JOINT_SUFFIX = "_joint"  # topology joint name -> URDF joint name of the Unitree G1 description
LINK_OF = {"sensor:imu": ["torso_link", "pelvis"]}  # components that are not joints -> URDF links to highlight


def urdf_joint(c: Component) -> str:
    return c.name + JOINT_SUFFIX


def _joints(topology: RobotTopology) -> list[Component]:
    return [c for c in topology.components.values() if c.signals.get("angle") is not None]


def _track(reader, joints: list[Component], grid: np.ndarray) -> dict[str, np.ndarray]:
    """Every joint angle of a recording on the common time grid."""
    out = {}
    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for c in joints:
        ref = c.signals["angle"]
        if ref.stream not in cache:
            try:
                cache[ref.stream] = reader.samples(ref.stream)
            except KeyError:
                cache[ref.stream] = (np.zeros(0), np.zeros((0, 0)))
        ts, values = cache[ref.stream]
        if len(ts) < 2:
            continue
        column = np.asarray(values[:, ref.channel or 0], dtype=np.float64)
        ok = np.isfinite(column)
        if ok.sum() >= 2:
            out[urdf_joint(c)] = np.interp(grid, np.asarray(ts)[ok], column[ok])
    return out


def _round(values: np.ndarray) -> list[float]:
    return [round(float(v), 4) for v in values]


def highlight(topology: RobotTopology, component: str) -> dict:
    """URDF joints (their child links are coloured) and links that stand for a component."""
    c = topology.components.get(component)
    if c is None:
        return {"joints": [], "links": []}
    if c.signals.get("angle") is not None:
        return {"joints": [urdf_joint(c)], "links": []}
    if component in LINK_OF:
        return {"joints": [], "links": LINK_OF[component]}
    region = c.region
    if region is None and c.cls == "stream":  # a stream: the joints it carries
        info = topology.streams.get(c.name)
        region = info.region if info else None
    members = [topology.components[i] for i in (topology.regions[region].components if region in topology.regions else ())]
    return {"joints": [urdf_joint(m) for m in members if m.signals.get("angle") is not None],
            "links": [] if members else ["torso_link"]}


def correction_scores(analysis) -> dict[str, dict]:
    """How close each correction comes to the original recording (known to the harness, never
    to the orchestrator): RMS distance to the original before and after the correction, from
    the injected onset on."""
    if analysis.original is None or analysis.app.corrections is None:
        return {}
    topology = analysis.app.topology
    onsets = {t.as_dict().get("component", t.as_dict().get("target")): t.as_dict().get("t0", analysis.t_start)
              for t in analysis.truth}
    out = {}
    _, corrections = analysis.app.corrections.latest()
    for c in corrections:
        if c.corrected is None:
            continue
        ref = topology.component(c.view.component).signals["angle"]
        ts, values = analysis.original.samples(ref.stream)
        truth = np.interp(c.t, ts, np.asarray(values)[:, ref.channel or 0])
        after = c.t >= float(onsets.get(c.view.component, analysis.t_start))
        if not after.any():
            after = np.ones(len(c.t), dtype=bool)
        before_rms = float(np.sqrt(np.mean((c.original - truth)[after] ** 2)))
        after_rms = float(np.sqrt(np.mean((c.corrected - truth)[after] ** 2)))
        out[c.view.finding_id] = {
            "distance_before_rad": round(before_rms, 4), "distance_after_rad": round(after_rms, 4),
            "recovered": round(1.0 - after_rms / before_rms, 3) if before_rms > 1e-6 else None}
    return out


def scene(analysis, assets_dir: Path) -> dict:
    topology: RobotTopology = analysis.app.topology
    joints = _joints(topology)
    grid = np.arange(analysis.t_start, analysis.t_end + 1e-9, 1.0 / RATE)
    analysed = _track(analysis.data, joints, grid)
    out: dict = {
        "assets": describe_assets(assets_dir), "t0": round(analysis.t_start, 4), "rate": RATE, "frames": len(grid),
        "joints": sorted(analysed), "analysed": {name: _round(q) for name, q in analysed.items()},
        "corrected": None, "original": None, "findings": [], "corrections": [], "truth": None,
        "video": None, "depth": None, "revealed": analysis.revealed,
    }
    # ---- what the orchestrator found, as likelihood over time per component ---------------
    if analysis.answers and analysis.answers[-1].report is not None:
        report = analysis.answers[-1].report
        for v in report.verdict_block:
            f = analysis.app.store.get(v.finding_id)
            if f is None:
                continue
            out["findings"].append({
                "finding_id": v.finding_id, "component": v.component, "label": v.component_label,
                "verdict": v.verdict.value, "fault_type": v.fault_type, "fault_label": v.fault_label,
                "confidence": v.confidence, **highlight(topology, v.component),
                "t0": f.t0, "hop_s": f.hop_s, "window_s": f.window_s,
                "fused": [None if x is None else round(float(x), 3) for x in f.fused],
                "first_suspected_s": f.first_suspected_s, "confirmed_s": f.confirmed_s})
        corrected = {}
        scores = correction_scores(analysis) if analysis.revealed else {}
        _, corrections = analysis.app.corrections.latest() if analysis.app.corrections else (None, [])
        shown = {v.finding_id for v in report.verdict_block}
        for c in corrections:
            if c.view.finding_id not in shown:
                continue
            item = c.view.model_dump(mode="json")
            item["score"] = scores.get(c.view.finding_id)
            out["corrections"].append(item)
            if c.corrected is not None:
                name = urdf_joint(topology.component(c.view.component))
                corrected[name] = _round(np.interp(grid, c.t, c.corrected))
        out["corrected"] = corrected  # only the joints the correction changes; the rest as analysed
    # ---- the original recording: only once the operator has asked for the truth ---------
    if analysis.revealed and analysis.original is not None:
        original = _track(analysis.original, joints, grid)
        out["original"] = {name: _round(q) for name, q in original.items()
                           if name not in analysed or float(np.max(np.abs(q - analysed[name]))) > 1e-6}
        out["truth"] = [t.as_dict() for t in analysis.truth]
    # ---- camera and depth -----------------------------------------------------------------
    folder = analysis.folder
    if folder is not None:
        if (folder / "video" / "camera.mp4").exists():
            out["video"] = "/api/viewer/video"
        depth = analysis.meta.get("depth")
        if depth and (folder / depth["file"]).exists():
            with np.load(folder / depth["file"]) as data:
                out["depth"] = {**depth, "url": "/api/viewer/depth", "src_ts": _round(data["src_ts"])}
    return out


_LOCK = threading.Lock()


def _targets(analysis) -> tuple[np.ndarray, dict[str, dict[str, np.ndarray]]]:
    """Joint trajectories of every run that exists, on the viewer's time grid."""
    topology: RobotTopology = analysis.app.topology
    joints = _joints(topology)
    grid = np.arange(analysis.t_start, analysis.t_end + 1e-9, 1.0 / RATE)
    analysed = _track(analysis.data, joints, grid)
    runs = {"analysed": analysed}
    if analysis.answers and analysis.answers[-1].report is not None and analysis.app.corrections:
        shown = {v.finding_id for v in analysis.answers[-1].report.verdict_block}
        changed = {}
        for c in analysis.app.corrections.latest()[1]:
            if c.view.finding_id in shown and c.corrected is not None:
                changed[urdf_joint(topology.component(c.view.component))] = np.interp(grid, c.t, c.corrected)
        if changed:
            runs["corrected"] = {**analysed, **changed}
    if analysis.revealed and analysis.original is not None:
        runs["original"] = _track(analysis.original, joints, grid)
    return grid, runs


def _hand_distance(a: dict, b: dict) -> dict:
    """How far apart two simulated runs carry the hands (metres)."""
    out = {}
    for side in a["hands"]:
        d = np.linalg.norm(a["hands"][side] - b["hands"][side], axis=1)
        out[side] = {"rms_m": round(float(np.sqrt(np.mean(d ** 2))), 4), "max_m": round(float(d.max()), 4)}
    return out


def physics_scene(analysis, assets_dir: Path) -> dict:
    """Every run of the analysis simulated with physics: what the robot does when its joint
    controllers are given that run's trajectory. Simulated once per run, then kept."""
    cfg = engine.load_physics()
    if not engine.available():
        return {"state": "unavailable", "hint": "The physics engine is not installed: pip install 'faultguard-g1[sim]'"}
    path = engine.model_path(assets_dir, cfg)
    if not path.exists():
        return {"state": "unavailable", "hint": "The robot's physics model is not downloaded: run  fg assets fetch"}
    with _LOCK:  # one simulation of an analysis at a time; later callers find the results
        grid, runs = _targets(analysis)
        cache = analysis.__dict__.setdefault("_physics", {})
        keys = {"analysed": "analysed", "original": "original", "corrected": f"corrected-{len(analysis.answers)}"}
        base = engine.base_track(analysis.folder, grid)
        if "analysed" not in cache:
            cache["analysed"] = engine.simulate(path, grid, runs["analysed"], base, cfg)
        offset = cache["analysed"]["ground_offset"]  # the same floor for every run
        missing = [name for name in runs if keys[name] not in cache]
        if missing:
            with ThreadPoolExecutor(max_workers=len(missing)) as pool:
                done = pool.map(lambda name: engine.simulate(path, grid, runs[name], base, cfg, ground_offset=offset), missing)
                for name, result in zip(missing, done):
                    cache[keys[name]] = result
        results = {name: cache[keys[name]] for name in runs}
    out_runs = {}
    for name, r in results.items():
        out_runs[name] = {
            "q": {joint: _round(r["q"][:, i]) for i, joint in enumerate(r["joints"])},
            "pos": [_round(row) for row in r["pos"]], "quat": [_round(row) for row in r["quat"]],
            "metrics": r["metrics"]}
    pairs = [("corrected", "analysed"), ("corrected", "original"), ("analysed", "original")]
    return {"state": "ready", "engine": "MuJoCo", "base": results["analysed"]["metrics"]["base"],
            "timestep_s": results["analysed"]["metrics"]["timestep_s"], "rate": RATE, "frames": len(grid),
            "runs": out_runs,
            "hands": [{"a": a, "b": b, **_hand_distance(results[a], results[b])}
                      for a, b in pairs if a in results and b in results]}


def depth_bytes(analysis) -> bytes | None:
    """All depth frames as little-endian uint16 millimetres, frame after frame, row by row."""
    depth = analysis.meta.get("depth")
    if analysis.folder is None or not depth or not (analysis.folder / depth["file"]).exists():
        return None
    with np.load(analysis.folder / depth["file"]) as data:
        return np.ascontiguousarray(data["mm"], dtype="<u2").tobytes()
