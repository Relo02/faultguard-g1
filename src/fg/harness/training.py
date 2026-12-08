"""``fg train``: everything the checks learn from data, fitted on fault-free *training*
episodes only (DD 2.7.6).

* ``calibration`` - the reference levels each check declares (``FaultCheck.calibration``),
  per component, with pooled per-class values as fallback;
* ``anomaly``     - one Isolation Forest per body region for the unclassified-anomaly check;
* ``shape``       - the models of the hybrid checks that tell encoder noise from oscillation;
* ``classifier``  - the Random Forest of the ``forest`` classification strategy.

The last two learn from faults injected into training episodes.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from fg.core.calibration import FILE_NAME, Calibration
from fg.core.checks import BaseCheck, FaultCheck
from fg.core.config import AppConfig
from fg.core.snapshot import WindowView
from fg.core.topology import RobotTopology

from .episodes import list_episodes, open_named, replay_windows, split
from .faults import FaultSpec, inject

KINDS = ("calibration", "anomaly", "shape", "classifier", "discriminator")
MIN_SAMPLES = 20  # fewer nominal windows than this give no per-component value
SPLIT_FILE = "split.json"

STATISTICS: dict[str, Callable[[np.ndarray], float]] = {
    "mean": lambda x: float(np.mean(x)),
    "max": lambda x: float(np.max(x)),
    "p01": lambda x: float(np.percentile(x, 1)),
    "p05": lambda x: float(np.percentile(x, 5)),
    "p50": lambda x: float(np.median(x)),
    "p95": lambda x: float(np.percentile(x, 95)),
    "p99": lambda x: float(np.percentile(x, 99)),
    # the 99th percentile, but never below half the largest value: a level that rare motion
    # of a mostly still joint reaches is still that joint's nominal level
    "p99max": lambda x: float(max(np.percentile(x, 99), 0.5 * np.max(x))),
    "spread99": lambda x: float(np.percentile(np.abs(x - np.median(x)), 99)),
}


def _usable(check: FaultCheck, c, w: WindowView) -> bool:
    return not isinstance(check, BaseCheck) or check.unusable(c, w) is None


def _catalogue(cfg: AppConfig, topology: RobotTopology, models_dir: Path | None):
    from fg.server.stage.factory import build_catalogue

    return build_catalogue(cfg, topology, models_dir)


def calibrate(cfg: AppConfig, topology: RobotTopology, episodes_dir: Path, episodes: Sequence[str],
              progress: Callable[[str], None] | None = None) -> Calibration:
    """Measure every declared reference level on the given fault-free episodes."""
    catalogue = _catalogue(cfg, topology, None)
    plan = [(check, c) for check in catalogue.checks.values() if check.calibration
            for c in topology.components.values() if check.applies_to(c)]
    values: dict[tuple[str, str, str], list[float]] = defaultdict(list)  # (check, component, feature)
    for name in episodes:
        for w in replay_windows(cfg, topology, open_named(episodes_dir, name)):
            for check, c in plan:
                if _usable(check, c, w):
                    for feature, value in check.nominal(c, w).items():
                        values[(check.id, c.id, feature)].append(value)
        if progress:
            progress(name)
    out = Calibration(meta={"episodes": list(episodes), "windows_s": cfg.stage.window_s})
    pooled: dict[tuple[str, str, str], list[np.ndarray]] = defaultdict(list)
    for (check_id, cid, feature), xs in values.items():
        pooled[(check_id, topology.component(cid).cls, feature)].append(np.asarray(xs))
    for check in catalogue.checks.values():
        for key, (feature, statistic, minimum) in check.calibration.items():
            stat = STATISTICS[statistic]
            for (check_id, cid, feat), xs in values.items():
                if check_id == check.id and feat == feature and len(xs) >= MIN_SAMPLES:
                    out.components.setdefault(cid, {})[key] = max(minimum, stat(np.asarray(xs)))
            for (check_id, cls, feat), groups in pooled.items():
                if check_id == check.id and feat == feature:
                    out.classes.setdefault(cls, {})[key] = max(minimum, stat(np.concatenate(groups)))
    return out


def fit_anomaly(cfg: AppConfig, topology: RobotTopology, episodes_dir: Path, episodes: Sequence[str],
                models_dir: Path, seed: int = 0) -> dict:
    """Isolation Forest per region; ``s50``/``s99`` are the score levels of nominal windows
    that the check maps to likelihoods (99% of nominal windows stay below theta_s)."""
    from sklearn.ensemble import IsolationForest

    from fg.server.stage.checks._features import anomaly_features

    catalogue = _catalogue(cfg, topology, models_dir)
    check = catalogue.get("unclassified_anomaly")
    joints = [c for c in topology.components.values() if check.applies_to(c)]
    rows: dict[str, list[list[float]]] = defaultdict(list)
    for name in episodes:
        for w in replay_windows(cfg, topology, open_named(episodes_dir, name)):
            for c in joints:
                if _usable(check, c, w):
                    rows[c.region].append(anomaly_features(check.ctx, c, w))
    bundles = {}
    for region, data in rows.items():
        x = np.asarray(data)
        if len(x) < 5 * MIN_SAMPLES:
            continue
        model = IsolationForest(n_estimators=100, random_state=seed).fit(x)
        scores = -model.score_samples(x)
        bundles[region] = {"model": model, "s50": float(np.median(scores)), "s99": float(np.percentile(scores, 99)),
                           "windows": int(len(x))}
    return bundles


def training_faults(topology: RobotTopology, catalogue, rng: np.random.Generator, types: Iterable[str],
                    duration: float) -> list[FaultSpec]:
    """One fault of each given type on a random joint, with a randomised magnitude."""
    from .injectors import JOINTS

    joints = [c for c in topology.components.values() if c.cls in JOINTS]
    scale = lambda: float(rng.uniform(0.6, 2.0))  # noqa: E731
    params = {
        "encoder_noise": lambda: {"std": 0.02 * scale()},
        "oscillation": lambda: {"amplitude": 0.04 * scale(), "frequency": float(rng.uniform(2.5, 9.0))},
        "encoder_offset": lambda: {"offset": 0.2 * scale() * float(rng.choice([-1, 1]))},
        "sluggish_tracking": lambda: {"gain": float(rng.uniform(0.15, 0.45))},
    }
    out = []
    for kind in types:
        pool = [c for c in joints if kind not in ("encoder_offset", "sluggish_tracking", "stuck_joint") or c.commanded]
        target = pool[int(rng.integers(len(pool)))]
        out.append(FaultSpec(type=kind, target=target.id, onset=0.0, duration=duration,
                             params=params.get(kind, dict)()))
    return out


def fit_shape(cfg: AppConfig, topology: RobotTopology, episodes_dir: Path, episodes: Sequence[str],
              models_dir: Path, seed: int = 0) -> dict[str, object]:
    """Two classifiers on the same features: is this high-frequency energy sensor noise, or
    a vibration? ``predict_proba(...)[0][1]`` of each is the probability of its own class."""
    from sklearn.ensemble import RandomForestClassifier

    from fg.server.stage.checks._features import shape_features

    catalogue = _catalogue(cfg, topology, models_dir)
    ctx = catalogue.get("encoder_noise").ctx
    rng = np.random.default_rng(seed)
    x, y = [], []
    for k, name in enumerate(episodes):
        for kind in ("encoder_noise", "oscillation"):
            faults = training_faults(topology, catalogue, rng, [kind] * 3, duration=1e9)
            reader, truth = inject(open_named(episodes_dir, name), faults, topology, seed + k)
            targets = [topology.component(cid) for cid in dict.fromkeys(t.component for t in truth)]
            for w in replay_windows(cfg, topology, reader):
                for c in targets:
                    if catalogue.get("encoder_noise").unusable(c, w) is None:
                        x.append(shape_features(ctx, c, w))
                        y.append(kind)
    x, y = np.asarray(x), np.asarray(y)
    models = {}
    for kind, file in (("encoder_noise", "encoder_noise_shape.joblib"), ("oscillation", "oscillation_shape.joblib")):
        models[file] = RandomForestClassifier(n_estimators=60, max_depth=6, random_state=seed).fit(x, (y == kind).astype(int))
    return models


CLASSIFIER_TYPES = ("encoder_noise", "encoder_offset", "frozen_encoder", "stuck_joint", "sluggish_tracking",
                    "oscillation", "range_violation")


def fit_classifier(cfg: AppConfig, topology: RobotTopology, episodes_dir: Path, episodes: Sequence[str],
                   models_dir: Path, seed: int = 0) -> dict:
    """Random Forest from the vector of check likelihoods of a window to the fault type."""
    from sklearn.ensemble import RandomForestClassifier

    catalogue = _catalogue(cfg, topology, models_dir)
    names = catalogue.names()
    rng = np.random.default_rng(seed)
    theta_s = cfg.stage.state_machine.default.theta_s
    x, y = [], []
    for k, name in enumerate(episodes):
        faults = training_faults(topology, catalogue, rng, CLASSIFIER_TYPES, duration=1e9)
        by_target: dict[str, str] = {}
        faults = [f for f in faults if by_target.setdefault(f.target, f.type) == f.type]  # one fault per joint
        reader, truth = inject(open_named(episodes_dir, name), faults, topology, seed + k)
        for w in replay_windows(cfg, topology, reader):
            for t in truth:
                c = topology.component(t.component)
                row = []
                for check_name in names:
                    check = catalogue.get(check_name)
                    value = check.evaluate(c, w).likelihood if check.applies_to(c) else None
                    row.append(-1.0 if value is None else value)
                if max(row) >= theta_s:  # the strategy is only asked about windows that look faulty
                    x.append(row)
                    y.append(t.fault_type)
    if len(set(y)) < 2:
        raise RuntimeError("not enough faulty windows to train the classifier")
    model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=seed).fit(np.asarray(x), np.asarray(y))
    return {"model": model, "checks": names, "classes": list(model.classes_), "windows": len(y)}


def train(cfg: AppConfig, topology: RobotTopology, *, kinds: Sequence[str] = KINDS, pattern: str | None = None,
          eval_share: float = 0.4, seed: int = 0,
          discriminator_kind: str = "binary_classifier", progress: Callable[[str], None] | None = None) -> dict:
    """Fit the requested model kinds on the training episodes; returns a summary."""
    import joblib

    paths = cfg.paths.resolved()
    models_dir = paths.models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    nominal = [n for n in list_episodes(paths.episodes_dir, pattern)
               if open_named(paths.episodes_dir, n).meta.get("nominal", True)]
    training, held_out = split(nominal, eval_share)
    if not training:
        raise RuntimeError(f"no training episodes under {paths.episodes_dir} (import some with 'fg episodes fetch')")
    say = progress or (lambda _: None)
    (models_dir / SPLIT_FILE).write_text(json.dumps({"train": training, "eval": held_out, "eval_share": eval_share},
                                                    indent=1), encoding="utf-8")
    summary: dict = {"models_dir": str(models_dir), "train": len(training), "eval": len(held_out), "written": []}
    for kind in kinds:
        if kind not in KINDS:
            raise ValueError(f"unknown model kind {kind!r}; known: {', '.join(KINDS)}")
    if "calibration" in kinds:
        say(f"calibrating on {len(training)} episodes")
        calibration = calibrate(cfg, topology, paths.episodes_dir, training)
        calibration.save(models_dir / FILE_NAME)
        summary["written"].append(FILE_NAME)
        summary["calibrated_components"] = len(calibration.components)
    if "anomaly" in kinds:
        say("fitting the anomaly models")
        bundles = fit_anomaly(cfg, topology, paths.episodes_dir, training, models_dir, seed)
        joblib.dump(bundles, models_dir / "anomaly_forest.joblib")
        summary["written"].append("anomaly_forest.joblib")
        summary["anomaly_regions"] = sorted(bundles)
    if "shape" in kinds:
        say("fitting the noise/oscillation shape models")
        for file, model in fit_shape(cfg, topology, paths.episodes_dir, training, models_dir, seed).items():
            joblib.dump(model, models_dir / file)
            summary["written"].append(file)
    if "classifier" in kinds:
        say("fitting the fault classifier")
        bundle = fit_classifier(cfg, topology, paths.episodes_dir, training, models_dir, seed)
        joblib.dump(bundle, models_dir / "forest_classifier.joblib")
        summary["written"].append("forest_classifier.joblib")
    if "discriminator" in kinds:
        from .discriminator import MODEL_FILE, fit_discriminator

        say("fitting the discriminator (binary classifier: healthy or faulty)")
        discriminator, info = fit_discriminator(cfg, topology, paths.episodes_dir, training, discriminator_kind, seed)
        discriminator.save(models_dir / MODEL_FILE)
        summary["written"].append(MODEL_FILE)
        summary["discriminator"] = info
    return summary


def held_out_episodes(cfg: AppConfig) -> list[str] | None:
    """Evaluation episodes of the last training run, or None when nothing was trained."""
    path = cfg.paths.resolved().models_dir / SPLIT_FILE
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("eval", [])
