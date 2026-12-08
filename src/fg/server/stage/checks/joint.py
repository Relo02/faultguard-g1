"""Joint and actuator layer checks: F6 stuck joint, F7 sluggish tracking, F8 oscillation,
F9 range violation, F10 unclassified anomaly (RASD Table 2.3)."""

from __future__ import annotations

import numpy as np

from fg.core.checks import CheckResult, HybridCheck, MLCheck, NotEvaluable, RuleCheck, Score, joint_signals, lin, loglin
from fg.core.plugins import plugin
from fg.core.snapshot import WindowView
from fg.core.topology import Component

from ._features import DEFAULTS, MOVE_MIN, anomaly_features, band_features, follow_ratio, measured, shape_features
from .sensor import COMMANDED, JOINTS, _angle_and_command

ANOMALY_FILE = "anomaly_forest.joblib"


def _tracking(self: RuleCheck, c: Component, w: WindowView) -> tuple[float, float]:
    """(commanded excursion, share of it the measured angle covered) of an excited window."""
    angle, cmd = joint_signals(c, w)
    if cmd is None:
        raise NotEvaluable("no commanded target")
    fr = follow_ratio(angle, cmd, self.param("move_min", MOVE_MIN))
    if fr is None:
        raise NotEvaluable("command not moving")
    return fr


def _follow_features(c: Component, w: WindowView) -> dict[str, float]:
    angle, cmd = joint_signals(c, w)
    fr = None if cmd is None else follow_ratio(angle, cmd)
    return {} if fr is None else {"follow": fr[1], "blocked": 1.0 if fr[1] < BLOCKED else 0.0}


BLOCKED = 0.06        # share of the commanded motion below which a joint counts as not following
CONTACT_SHARE = 0.01  # joints blocked more often than this when healthy are held by what they grasp
CONTACT_CAP = 0.65    # ... so not following is a suspicion for them, never a confirmation by itself


def _contact_cap(self: RuleCheck, c: Component, likelihood: float, facts: dict) -> float:
    facts["contact"] = self.cal(c, "blocked_share", 0.0) > self.param("contact_share", CONTACT_SHARE)
    return min(likelihood, self.param("contact_cap", CONTACT_CAP)) if facts["contact"] else likelihood


@plugin("check", "stuck_joint")
class StuckJointCheck(RuleCheck):
    id = "stuck_joint"
    code = "F6"
    fault_type = "stuck_joint"
    label = "Stuck joint"
    applies_classes = COMMANDED
    indistinguishable_from = ("frozen_encoder",)
    inputs_description = "Joint angle and command. Arm and hand joints."
    description = ("Measured angle constant while the command moves (indistinguishable from a frozen "
                   "encoder without other evidence).")
    typical_effect = "the joint does not move when commanded, so the limb stays in place or moves only with its other joints"
    synonyms = ("stuck joint", "joint stuck", "jammed joint", "blocked joint")

    inputs = staticmethod(_angle_and_command)

    calibration = {"blocked_share": ("blocked", "mean", 0.0)}

    def nominal(self, c: Component, w: WindowView) -> dict[str, float]:
        return _follow_features(c, w)

    def score(self, c: Component, w: WindowView) -> Score:
        moved, followed = _tracking(self, c, w)
        facts = {"moved": moved, "followed": followed}
        likelihood = 1.0 - lin(followed, self.param("stuck_lo", 0.02), self.param("stuck_hi", BLOCKED))
        return Score(_contact_cap(self, c, likelihood, facts), facts)

    def explain(self, c: Component, w: WindowView, s: Score) -> str:
        text = (f"measured angle covered {100 * s.facts['followed']:.0f}% of the commanded motion "
                f"of {s.facts['moved']:.3f} rad")
        if s.facts.get("contact") and s.likelihood > 0:
            text += "; this joint is also held still by grasped objects in fault-free recordings"
        return text


@plugin("check", "sluggish_tracking")
class SluggishTrackingCheck(RuleCheck):
    """Teleoperated joints follow their targets loosely even when healthy, so the reference
    is the joint's own record: the share of a commanded motion it covers in a window is
    compared with the least it covers in fault-free recordings."""

    id = "sluggish_tracking"
    code = "F7"
    fault_type = "sluggish_tracking"
    label = "Sluggish tracking"
    applies_classes = COMMANDED
    inputs_description = "Joint angle and command. Arm and hand joints."
    description = ("The joint covers a smaller share of its commanded motion than it does in "
                   "fault-free recordings, without being still.")
    typical_effect = "the joint follows its command late or only partly, so the limb moves slowly and misses its targets"
    synonyms = ("sluggish tracking", "slow tracking", "tracking lag", "sluggish joint")
    calibration = {"follow_min": ("follow", "p01", 0.05), "blocked_share": ("blocked", "mean", 0.0)}

    inputs = staticmethod(_angle_and_command)

    def nominal(self, c: Component, w: WindowView) -> dict[str, float]:
        return _follow_features(c, w)

    def score(self, c: Component, w: WindowView) -> Score:
        moved, followed = _tracking(self, c, w)
        ref = self.cal(c, "follow_min", DEFAULTS["follow_min"])
        facts = {"moved": moved, "followed": followed, "ref": ref}
        if followed < self.param("stuck_lo", 0.02):  # not following at all is a stuck joint, not a slow one
            return Score(0.0, facts)
        likelihood = 1.0 - lin(followed / ref, self.param("ratio_lo", 0.5), self.param("ratio_hi", 1.0))
        return Score(_contact_cap(self, c, likelihood, facts), facts)

    def explain(self, c: Component, w: WindowView, s: Score) -> str:
        f = s.facts
        return (f"measured angle covered {100 * f['followed']:.0f}% of the commanded motion of "
                f"{f['moved']:.3f} rad (at least {100 * f['ref']:.0f}% in fault-free recordings)")


@plugin("check", "oscillation")
class OscillationCheck(HybridCheck):
    id = "oscillation"
    code = "F8"
    fault_type = "oscillation"
    label = "Oscillation"
    applies_classes = JOINTS
    inputs_description = "Joint angle; IMU, neighbours. All joints."
    description = ("Narrowband peak in the spectrum of the measured angle (up to 15 Hz), coherent with "
                   "neighbouring joints or the IMU.")
    typical_effect = "the joint really vibrates at one frequency, so the limb and the parts attached to it shake"
    synonyms = ("oscillation", "oscillating", "vibration", "resonance")
    model_file = "oscillation_shape.joblib"
    calibration = {"osc_floor": ("amp", "p99max", 3e-4)}

    def nominal(self, c: Component, w: WindowView) -> dict[str, float]:
        return {"amp": band_features(*measured(c, w))[0]}

    def score(self, c: Component, w: WindowView) -> Score:
        x, rate = measured(c, w)
        floor = self.cal(c, "osc_floor", DEFAULTS["osc_floor"])
        amp, freq, share = band_features(x, rate)
        facts = {"amp": amp, "freq": freq, "share": share, "ratio": amp / floor, "floor": floor}
        amplitude = loglin(facts["ratio"], self.param("ratio_lo", 1.5), self.param("ratio_hi", 3.0))
        if amplitude <= 0.0:
            return Score(0.0, facts)
        model = self.model()
        if model is not None:
            shape = float(model.predict_proba([shape_features(self.ctx, c, w)])[0][1])
            facts["model"] = shape
        else:
            shape = lin(share, 0.5, 0.8)
        return Score(amplitude * shape, facts)

    def explain(self, c: Component, w: WindowView, s: Score) -> str:
        f = s.facts
        if f["share"] < 0.5 or f["ratio"] < 1.0:
            return f"no dominant peak between 2 and 15 Hz (largest component {f['ratio']:.1f}x calibrated floor)"
        return (f"narrowband peak at {f['freq']:.0f} Hz, amplitude {f['amp']:.4f} rad "
                f"({f['ratio']:.1f}x calibrated floor)")


@plugin("check", "range_violation")
class RangeViolationCheck(RuleCheck):
    id = "range_violation"
    code = "F9"
    fault_type = "range_violation"
    label = "Range violation"
    applies_classes = JOINTS
    inputs_description = "Joint angle. All joints."
    description = "Measured angle outside the joint limits, or angular velocity physically impossible."
    typical_effect = "the reported posture is impossible, so motion planning and limits protection work on wrong data"
    synonyms = ("range violation", "out of range", "limit violation", "joint limit")

    def score(self, c: Component, w: WindowView) -> Score:
        angle, _ = joint_signals(c, w)
        rate = w.stream(c.signals["angle"].stream).rate
        margin = self.param("margin", 0.05)
        outside = np.zeros(angle.shape[0], dtype=bool)
        if c.lower is not None:
            outside |= angle < c.lower - margin
        if c.upper is not None:
            outside |= angle > c.upper + margin
        speed = float(np.abs(np.diff(angle)).max() * rate) if angle.shape[0] > 1 else 0.0
        too_fast = c.vmax is not None and speed > c.vmax
        n = int(outside.sum())
        facts = {"outside": n, "samples": int(angle.shape[0]), "speed": speed, "vmax": c.vmax,
                 "lower": c.lower, "upper": c.upper, "extreme": float(angle[np.argmax(np.abs(angle))])}
        return Score(1.0 if n >= 2 or too_fast else (0.75 if n == 1 else 0.0), facts)

    def explain(self, c: Component, w: WindowView, s: Score) -> str:
        f = s.facts
        if f["outside"]:
            return (f"{f['outside']} of {f['samples']} samples outside the joint limits "
                    f"[{f['lower']:.2f}, {f['upper']:.2f}] rad (extreme value {f['extreme']:.2f} rad)")
        if f["vmax"] is not None and f["speed"] > f["vmax"]:
            return f"angular velocity {f['speed']:.1f} rad/s above the physical limit of {f['vmax']:.1f} rad/s"
        return "angle within the joint limits"


@plugin("check", "unclassified_anomaly")
class UnclassifiedAnomalyCheck(MLCheck):
    """Isolation Forest per body region, trained on fault-free windows (``fg train``) and
    calibrated so that a nominal window scores below theta_s with probability 0.99."""

    id = "unclassified_anomaly"
    code = "F10"
    fault_type = "unclassified_anomaly"
    label = "Unclassified anomaly"
    generic = True
    applies_classes = JOINTS
    inputs_description = "All joint streams of the region."
    description = ("Distance of the window's features from the nominal behaviour of the body region "
                   "(Isolation Forest); suggests no specific fault type.")
    typical_effect = "the joint behaves unlike its nominal recordings, in a way no specific check recognises"
    synonyms = ("unclassified anomaly", "anomaly", "abnormal behaviour", "unusual behaviour")
    model_file = ANOMALY_FILE

    def _likelihood(self, bundle: dict, raw: float) -> Score:
        s50, s99 = bundle["s50"], bundle["s99"]
        spread = max(s99 - s50, 1e-6)
        likelihood = lin(raw, s99, s99 + 2.0 * spread)  # nothing below what 99% of nominal windows reach
        return Score(likelihood, {"raw": raw, "s99": s99})

    def score(self, c: Component, w: WindowView) -> Score:
        bundle = (self.model() or {}).get(c.region)
        if bundle is None:
            raise NotEvaluable("model not trained")
        raw = float(-bundle["model"].score_samples([anomaly_features(self.ctx, c, w)])[0])
        return self._likelihood(bundle, raw)

    def evaluate_series(self, c: Component, windows) -> list:
        """One model call for all windows of the target (same results as ``evaluate``)."""
        bundle = (self.model() or {}).get(c.region)
        if bundle is None:
            return [self.evaluate(c, w) for w in windows]
        out: list = [None] * len(windows)
        rows, features = [], []
        for i, w in enumerate(windows):
            reason = self.unusable(c, w)
            if reason is not None:
                out[i] = self._ne(c, w, reason)
            else:
                rows.append(i)
                features.append(anomaly_features(self.ctx, c, w))
        if rows:
            raws = -bundle["model"].score_samples(np.asarray(features))
            for i, raw in zip(rows, raws):
                w = windows[i]
                s = self._likelihood(bundle, float(raw))
                ranges = tuple(r for r in (w.stream(ref.stream).sample_range() for ref in self.inputs(c)) if r is not None)
                out[i] = CheckResult(self.id, c.id, w.index, s.likelihood, None, self.explain(c, w, s), ranges)
        return out

    def explain(self, c: Component, w: WindowView, s: Score) -> str:
        return (f"anomaly score {s.facts['raw']:.3f} (99% of nominal windows of this region "
                f"score below {s.facts['s99']:.3f})")
