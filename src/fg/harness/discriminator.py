"""The discriminator: is anything wrong in this recording at all?

It is the first stage of an analysis: a binary classifier of time series. It looks only at
the trajectories of the recording it is given and answers *faulty* or *healthy*, with a
score. It names no cause and no location - that is the job of the orchestrator and its
tools, which run only on the recordings it flags.

It never sees the clean original of the recording it judges, nor what (if anything) was
injected into it. It is trained on *training* recordings only and judged on recordings
held out by episode.

Two implementations, both plugins of kind ``discriminator``:

* ``binary_classifier`` (default) - supervised: windows of training recordings, clean
  (label 0) and with randomly injected faults (label 1). The label is only yes/no; the
  kind of fault is never given to the model.
* ``isolation_forest`` - one-class: fitted to clean training recordings only, for when no
  example of a fault should be assumed at all.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from fg.core.config import AppConfig
from fg.core.plugins import plugin
from fg.core.snapshot import WindowView
from fg.core.topology import Component, RobotTopology

from .episodes import open_named, replay_windows

MODEL_FILE = "discriminator.joblib"
JOINTS = ("arm_joint", "hand_joint", "leg_joint", "waist_joint")
SQRT6 = math.sqrt(6.0)


@dataclass(frozen=True)
class Screening:
    """The discriminator's whole answer about one recording."""

    episode: str
    faulty: bool
    score: float        # 1.0 is the decision threshold
    threshold: float = 1.0
    windows: int = 0

    def as_dict(self) -> dict:
        return {"episode": self.episode, "faulty": self.faulty, "score": round(self.score, 3),
                "threshold": self.threshold, "windows": self.windows}


class Discriminator(Protocol):
    def fit(self, cfg: AppConfig, topology: RobotTopology, episodes_dir: Path, training: Sequence[str],
            threshold_on: Sequence[str]) -> dict: ...

    def screen(self, name: str, windows: Sequence[WindowView]) -> Screening: ...


# ---- fault-agnostic descriptions of a window ---------------------------------------------
def joint_features(c: Component, w: WindowView) -> list[float] | None:
    """Shape of one joint's trajectory in a window, in the joint's own units. Nothing here
    is specific to a kind of fault: roughness, extent, speed, flatness, relation to the
    command."""
    ref = c.signals["angle"]
    sw = w.stream(ref.stream)
    if sw is None or sw.n < 8:
        return None
    x = sw.channel(ref.channel)
    if not np.isfinite(x).all():
        return [9.0, 9.0, 9.0, 1.0, 9.0, 0.0, 9.0]  # invalid samples are themselves abnormal
    d1 = np.diff(x)
    d2 = np.diff(d1)
    rough = float(np.sqrt(np.mean(d2 * d2))) / SQRT6
    speed = float(np.abs(d1).max()) * sw.rate
    spread = float(np.ptp(x))
    limit = 0.0
    if c.lower is not None and c.upper is not None:
        limit = max(float(c.lower - x.min()), float(x.max() - c.upper), -0.5)
    error, follow = 0.0, 1.0
    cmd_ref = c.signal("command")
    cw = w.stream(cmd_ref.stream) if cmd_ref else None
    if cw is not None and cw.n == sw.n:
        cmd = cw.channel(cmd_ref.channel)
        if np.isfinite(cmd).all():
            error = float(np.abs(np.mean(x - cmd)))
            moved = float(np.ptp(cmd))
            follow = min(spread / moved, 2.0) if moved > 0.2 else 1.0
    return [math.log10(rough + 1e-6), math.log10(speed + 1e-4), math.log10(spread + 1e-6),
            1.0 if spread == 0.0 else 0.0, limit, follow, math.log10(error + 1e-4)]


def stream_features(w: WindowView, stream: str) -> list[float] | None:
    """Timing of one stream in a window: how full it is, how late, how ordered."""
    sw = w.stream(stream)
    if sw is None:
        return None
    expected = max(1.0, sw.rate * w.length)
    fill = sw.n / expected
    if sw.n < 2:
        return [fill, 0.0, 0.0, 1.0]
    values = sw.values
    return [fill, float(np.mean(sw.rcv_ts - sw.src_ts)), float((np.diff(sw.rcv_ts) < 0).mean()),
            float(1.0 - np.isfinite(values).mean())]


def sensor_features(w: WindowView, stream: str) -> list[float] | None:
    """Level and roughness of every channel of a sensor stream, as one vector."""
    sw = w.stream(stream)
    if sw is None or sw.n < 8:
        return None
    v = np.nan_to_num(sw.values, nan=0.0)
    d2 = np.diff(v, n=2, axis=0)
    return [*np.log10(np.abs(v).mean(axis=0) + 1e-3), *np.log10(np.sqrt((d2 * d2).mean(axis=0)) / SQRT6 + 1e-5)]


@plugin("discriminator", "isolation_forest")
class TrajectoryDiscriminator:
    """One-class variant: an Isolation Forest per group of like signals (the joints of a
    region, each sensor, the timing of all streams), fitted to healthy windows only. A
    recording is flagged when some signal stays abnormal for ``persist`` consecutive
    windows by more than any healthy validation recording did (times ``margin``)."""

    kind = "isolation_forest"

    def __init__(self, persist: int = 4, margin: float = 1.25, seed: int = 0) -> None:
        self.persist, self.margin, self.seed = persist, margin, seed
        self.groups: dict[str, dict] = {}
        self.norm: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # signal -> (median, spread) when healthy
        self.threshold = 1.0
        self.topology: RobotTopology | None = None

    # ---- what is scored ------------------------------------------------------------------
    def _signals(self, topology: RobotTopology):
        """(group, signal id, feature function of a window) for every signal looked at."""
        out = []
        for c in topology.components.values():
            if c.cls in JOINTS:
                out.append((f"joints:{c.region}", c.id, lambda w, c=c: joint_features(c, w)))
            elif c.cls == "stream":
                out.append(("timing", c.id, lambda w, s=c.signals["data"].stream: stream_features(w, s)))
            elif "data" in c.signals:
                out.append((f"sensor:{c.cls}", c.id, lambda w, s=c.signals["data"].stream: sensor_features(w, s)))
        return out

    def _features(self, topology: RobotTopology, windows: Sequence[WindowView], only: str | None = None):
        """{group: {signal: (window indices, feature matrix)}}; ``only`` limits it to one signal."""
        table: dict[str, dict[str, tuple[list[int], np.ndarray]]] = defaultdict(dict)
        for group, sid, fn in self._signals(topology):
            if only is not None and sid != only:
                continue
            idx, rows = [], []
            for i, w in enumerate(windows):
                f = fn(w)
                if f is not None:
                    idx.append(i)
                    rows.append(f)
            if rows:
                table[group][sid] = (idx, np.asarray(rows, dtype=float))
        return table

    def _learn_norm(self, tables) -> None:
        """Each signal's own healthy level: the classifiers see every feature both as it is
        and relative to it, so a quiet joint and a lively one are judged by their own habits."""
        pooled: dict[str, list[np.ndarray]] = defaultdict(list)
        for table in tables:
            for signals in table.values():
                for sid, (_, rows) in signals.items():
                    pooled[sid].append(rows)
        for sid, parts in pooled.items():
            x = np.vstack(parts)
            lo, mid, hi = np.percentile(x, [10, 50, 90], axis=0)
            self.norm[sid] = (mid, np.maximum(hi - lo, 0.05))

    def _x(self, sid: str, rows: np.ndarray) -> np.ndarray:
        mid, spread = self.norm.get(sid, (np.zeros(rows.shape[1]), np.ones(rows.shape[1])))
        return np.hstack([rows, np.clip((rows - mid) / spread, -50, 50)])

    def _window_scores(self, group: str, x: np.ndarray) -> np.ndarray:
        g = self.groups[group]
        return (-g["model"].score_samples(x) - g["s50"]) / g["scale"]

    def _persistent(self, table, n_windows: int) -> float:
        """Largest score that some signal holds over ``persist`` consecutive windows."""
        worst = 0.0
        if n_windows < self.persist:
            return worst
        for group, signals in table.items():
            if group not in self.groups or not signals:
                continue
            sids = list(signals)
            scores = self._window_scores(group, np.vstack([self._x(sid, signals[sid][1]) for sid in sids]))
            at = 0
            for sid in sids:  # one model call per group, split back per signal
                idx = signals[sid][0]
                z = np.zeros(n_windows)
                z[idx] = scores[at:at + len(idx)]
                at += len(idx)
                worst = max(worst, float(np.lib.stride_tricks.sliding_window_view(z, self.persist).min(axis=1).max()))
        return worst

    def _table(self, cfg, topology, episodes_dir, name):
        windows = replay_windows(cfg, topology, open_named(episodes_dir, name))
        return self._features(topology, windows), len(windows)

    # ---- training: healthy recordings only ------------------------------------------------
    def fit(self, cfg, topology, episodes_dir, training, threshold_on=()) -> dict:
        from sklearn.ensemble import IsolationForest

        self.topology = topology
        held = set(threshold_on)
        tables = [self._table(cfg, topology, episodes_dir, n)[0] for n in training if n not in held]
        self._learn_norm(tables)
        pooled: dict[str, list[np.ndarray]] = defaultdict(list)
        for table in tables:
            for group, signals in table.items():
                pooled[group].extend(self._x(sid, rows) for sid, (_, rows) in signals.items())
        for group, parts in pooled.items():
            x = np.vstack(parts)
            model = IsolationForest(n_estimators=120, random_state=self.seed).fit(x)
            raw = -model.score_samples(x)
            s50, s99 = float(np.median(raw)), float(np.percentile(raw, 99))
            self.groups[group] = {"model": model, "s50": s50, "scale": max(s99 - s50, 1e-6)}
        healthy = [self._persistent(*self._table(cfg, topology, episodes_dir, n)) for n in threshold_on]
        self.threshold = self.margin * max(healthy) if healthy else 1.0
        return {"kind": self.kind, "groups": sorted(self.groups), "fit_on": len(tables),
                "validated_on": len(healthy), "threshold": round(self.threshold, 3)}

    # ---- use ------------------------------------------------------------------------------
    def screen(self, name: str, windows: Sequence[WindowView]) -> Screening:
        raw = self._persistent(self._features(self.topology, windows), len(windows))
        return Screening(name, raw >= self.threshold, raw, self.threshold, len(windows))

    def save(self, path: Path) -> None:
        import joblib

        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"kind": self.kind, "persist": self.persist, "margin": self.margin, "seed": self.seed,
                     "groups": self.groups, "norm": self.norm, "threshold": self.threshold}, path)

    @classmethod
    def load(cls, path: Path, topology: RobotTopology) -> "TrajectoryDiscriminator":
        import joblib

        from fg.core.plugins import registry

        data = joblib.load(path)
        self = registry.get("discriminator", data.get("kind", "isolation_forest"))(
            persist=data["persist"], margin=data["margin"], seed=data["seed"])
        self.groups, self.norm, self.threshold, self.topology = data["groups"], data["norm"], data["threshold"], topology
        return self


def load_discriminator(cfg: AppConfig, topology: RobotTopology) -> TrajectoryDiscriminator | None:
    path = cfg.paths.resolved().models_dir / MODEL_FILE
    return TrajectoryDiscriminator.load(path, topology) if path.exists() else None


def screen_reader(cfg: AppConfig, topology: RobotTopology, discriminator, name: str, reader) -> Screening:
    """Screen one recording (clean or corrupted - the discriminator is not told which)."""
    return discriminator.screen(name, replay_windows(cfg, topology, reader))


@plugin("discriminator", "binary_classifier")
class BinaryTimeseriesClassifier(TrajectoryDiscriminator):
    """Binary classification of windowed time series, one Random Forest per group of like
    signals. A window's score is the probability that it is faulty; a recording's score is
    the highest probability some signal holds over ``persist`` consecutive windows. The
    decision threshold maximises balanced accuracy on validation recordings (a part of the
    training episodes the classifiers were not fitted to)."""

    kind = "binary_classifier"

    def __init__(self, persist: int = 4, margin: float = 1.0, seed: int = 0, copies: int = 6,
                 validation_share: float = 0.25) -> None:
        super().__init__(persist, margin, seed)
        self.copies, self.validation_share = copies, validation_share

    def _window_scores(self, group: str, x: np.ndarray) -> np.ndarray:
        return self.groups[group]["model"].predict_proba(x)[:, 1]

    def _corrupted(self, cfg, topology, episodes_dir, name: str, k: int, only_target: bool):
        """A copy of a recording with one random fault: (feature table, windows, ground truth)."""
        from .faults import inject, random_fault

        reader = open_named(episodes_dir, name)
        rng = np.random.default_rng([self.seed, k, sum(name.encode())])
        spec = random_fault(topology, rng, float(reader.meta.get("duration", 20.0)))
        corrupted, truth = inject(reader, [spec], topology, seed=self.seed + k)
        windows = replay_windows(cfg, topology, corrupted)
        return self._features(topology, windows, truth[0].component if only_target else None), windows, truth[0]

    def _training_copy(self, cfg, topology, episodes_dir, name: str, k: int):
        """A training copy with many independent faults at once, each on its own signal, so
        that few recordings give many labelled examples. Two copies in three carry faults of
        joints and sensors (without their side effects on other signals); the third carries
        faults of streams. Returns (feature table, windows, {signal: ground truth})."""
        from .faults import inject, random_fault

        reader = open_named(episodes_dir, name)
        rng = np.random.default_rng([self.seed, 7, k, sum(name.encode())])
        duration = float(reader.meta.get("duration", 20.0))
        streams = k % 3 == 2
        specs = []
        for c in topology.components.values():
            if (c.cls == "stream") != streams or rng.random() > self.train_share:
                continue
            try:
                spec = random_fault(topology, rng, duration, target=c.id)
            except ValueError:
                continue
            if spec.type == "oscillation":
                spec.params.update(coupling=0.0, imu=0.0)
            specs.append(spec)
        corrupted, truth = inject(reader, specs, topology, seed=self.seed + k)
        windows = replay_windows(cfg, topology, corrupted)
        return self._features(topology, windows), windows, {t.component: t for t in truth}

    train_share = 0.4  # share of the signals that carry a fault in a training copy

    def fit(self, cfg, topology, episodes_dir, training, threshold_on=()) -> dict:
        from sklearn.ensemble import RandomForestClassifier

        self.topology = topology
        training = list(training)
        n_val = max(1, int(round(self.validation_share * len(training)))) if len(training) > 3 else 0
        fit_on, validate_on = training[: len(training) - n_val], training[len(training) - n_val:]
        healthy = [self._table(cfg, topology, episodes_dir, n)[0] for n in fit_on]
        self._learn_norm(healthy)
        x: dict[str, list[np.ndarray]] = defaultdict(list)
        y: dict[str, list[np.ndarray]] = defaultdict(list)
        for table in healthy:
            for group, signals in table.items():
                for sid, (_, rows) in signals.items():
                    x[group].append(self._x(sid, rows))
                    y[group].append(np.zeros(len(rows), dtype=int))
        for name in fit_on:
            for k in range(self.copies):
                table, windows, truths = self._training_copy(cfg, topology, episodes_dir, name, k)
                for group, signals in table.items():
                    for sid, (idx, rows) in signals.items():
                        truth = truths.get(sid)
                        if truth is None:
                            continue
                        # only windows wholly inside the fault are examples of "faulty"
                        inside = [j for j, i in enumerate(idx) if windows[i].t0 >= truth.t0 and windows[i].t1 <= truth.t1]
                        if inside:
                            x[group].append(self._x(sid, rows[inside]))
                            y[group].append(np.ones(len(inside), dtype=int))
        counts = {}
        for group in x:
            labels = np.concatenate(y[group])
            counts[group] = [int((labels == 0).sum()), int((labels == 1).sum())]
            if labels.min() == labels.max():
                continue  # no example of a fault in this group: nothing to classify
            model = RandomForestClassifier(n_estimators=150, min_samples_leaf=3, random_state=self.seed, n_jobs=1)
            self.groups[group] = {"model": model.fit(np.vstack(x[group]), labels)}
        scores, labels = [], []
        for name in validate_on:
            scores.append(self._persistent(*self._table(cfg, topology, episodes_dir, name)))
            labels.append(0)
            for k in range(self.copies):
                table, windows, _ = self._corrupted(cfg, topology, episodes_dir, name, 1000 + k, only_target=False)
                scores.append(self._persistent(table, len(windows)))
                labels.append(1)
        self.threshold, balanced = best_threshold(np.asarray(scores), np.asarray(labels))
        return {"kind": self.kind, "groups": sorted(self.groups), "windows_healthy_faulty": counts,
                "fit_on": len(fit_on), "validated_on": len(validate_on), "threshold": round(self.threshold, 3),
                "validation_balanced_accuracy": round(balanced, 3)}


def best_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Threshold between two neighbouring scores with the best balanced accuracy."""
    if len(scores) == 0 or labels.min() == labels.max():
        return 0.5, float("nan")
    order = np.unique(scores)
    candidates = np.concatenate([[order[0] - 1e-6], (order[1:] + order[:-1]) / 2.0])
    best = (0.5, -1.0)
    for t in candidates:
        flagged = scores >= t
        value = 0.5 * (flagged[labels == 1].mean() + (~flagged[labels == 0]).mean())
        if value > best[1] + 1e-12:
            best = (float(t), float(value))
    return best


def fit_discriminator(cfg: AppConfig, topology: RobotTopology, episodes_dir: Path, training: Sequence[str],
                      kind: str = "binary_classifier", seed: int = 0, registry=None):
    from fg.core.plugins import registry as default_registry

    discriminator = (registry or default_registry).create("discriminator", kind, seed=seed)
    cut = max(1, len(training) // 4)
    summary = discriminator.fit(cfg, topology, episodes_dir, training, training[-cut:]) \
        if kind != "binary_classifier" else discriminator.fit(cfg, topology, episodes_dir, training)
    return discriminator, summary
