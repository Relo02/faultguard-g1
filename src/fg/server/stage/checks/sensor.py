"""Sensor-layer checks: F1 encoder noise, F2 encoder offset, F3 frozen encoder,
F4 IMU inconsistency, F5 tactile dropout (RASD Table 2.3)."""

from __future__ import annotations

import numpy as np

from fg.core.checks import (HybridCheck, NotEvaluable, RuleCheck, Score, imu_window, joint_signals,
                            lin, loglin, rms)
from fg.core.plugins import plugin
from fg.core.snapshot import WindowView
from fg.core.topology import Component, SignalRef

from ._features import (DEFAULTS, SETTLE, band_features, context_ratios, hf_rms, measured, settled_offset,
                        shape_features)

JOINTS = ("arm_joint", "hand_joint", "leg_joint", "waist_joint")
COMMANDED = ("arm_joint", "hand_joint")


def _angle_and_command(c: Component) -> list[SignalRef]:
    return [c.signals["angle"], c.signals["command"]]


@plugin("check", "encoder_noise")
class EncoderNoiseCheck(HybridCheck):
    id = "encoder_noise"
    code = "F1"
    fault_type = "encoder_noise"
    label = "Encoder noise"
    layer = "sensor"
    applies_classes = JOINTS
    inputs_description = "Joint angle; IMU and neighbouring joints if present. All joints."
    description = ("High-frequency energy of the measured angle above the joint's calibrated level, "
                   "broadband and not coherent with the IMU.")
    typical_effect = ("the controller reacts to the noisy feedback of this joint, so the limb jitters "
                      "while the command is smooth")
    synonyms = ("encoder noise", "noisy encoder", "sensor noise", "noisy feedback")
    model_file = "encoder_noise_shape.joblib"
    calibration = {"hf_floor": ("hf", "p99max", 2e-4)}

    def nominal(self, c: Component, w: WindowView) -> dict[str, float]:
        return {"hf": hf_rms(measured(c, w)[0])}

    def score(self, c: Component, w: WindowView) -> Score:
        x, rate = measured(c, w)
        floor = self.cal(c, "hf_floor", DEFAULTS["hf_floor"])
        level = hf_rms(x)
        ratio = level / floor
        _, _, share = band_features(x, rate)
        facts = {"ratio": ratio, "level": level, "floor": floor, "share": share}
        amplitude = loglin(ratio, self.param("ratio_lo", 1.5), self.param("ratio_hi", 3.0))
        if amplitude <= 0.0:
            return Score(0.0, facts)
        model = self.model()
        if model is not None:
            shape = float(model.predict_proba([shape_features(self.ctx, c, w)])[0][1])
            facts["model"] = shape
        else:
            imu_ratio, _ = context_ratios(self.ctx, c, w)
            shape = (1.0 - lin(share, 0.6, 0.9)) * (1.0 - 0.5 * lin(imu_ratio, 3.0, 6.0))
        return Score(amplitude * shape, facts)

    def explain(self, c: Component, w: WindowView, s: Score) -> str:
        f = s.facts
        kind = "broadband" if f["share"] < 0.6 else "narrowband"
        return (f"high-frequency RMS of the measured angle {f['ratio']:.1f}x its calibrated level "
                f"({f['level']:.4f} rad vs {f['floor']:.4f} rad); {kind} between 2 and 15 Hz")


@plugin("check", "encoder_offset")
class EncoderOffsetCheck(RuleCheck):
    id = "encoder_offset"
    code = "F2"
    fault_type = "encoder_offset"
    label = "Encoder offset or drift"
    layer = "sensor"
    applies_classes = COMMANDED
    inputs_description = "Joint angle and command. Arm and hand joints."
    description = ("Constant or growing difference between the measured angle and the command while "
                   "the joint is settled, beyond the joint's calibrated tolerance.")
    typical_effect = ("the joint is held away from where it is commanded, so the limb is misplaced "
                      "by a constant or slowly growing amount")
    synonyms = ("encoder offset", "encoder drift", "offset", "drift", "bias")
    calibration = {"offset_ref": ("offset", "p50", -1e9), "offset_tol": ("offset", "spread99", 0.02)}

    inputs = staticmethod(_angle_and_command)

    def nominal(self, c: Component, w: WindowView) -> dict[str, float]:
        angle, cmd = joint_signals(c, w)
        offset = None if cmd is None else settled_offset(angle, cmd)
        return {} if offset is None else {"offset": offset}

    def score(self, c: Component, w: WindowView) -> Score:
        angle, cmd = joint_signals(c, w)
        if cmd is None:
            raise NotEvaluable("no commanded target")
        offset = settled_offset(angle, cmd, self.param("settle", SETTLE))
        if offset is None:
            raise NotEvaluable("joint not settled")
        ref = self.cal(c, "offset_ref", DEFAULTS["offset_ref"])
        tol = self.cal(c, "offset_tol", DEFAULTS["offset_tol"])
        return Score(loglin(abs(offset - ref) / tol, self.param("ratio_lo", 1.3), self.param("ratio_hi", 2.5)),
                     {"offset": offset, "ref": ref, "tol": tol})

    def explain(self, c: Component, w: WindowView, s: Score) -> str:
        f = s.facts
        return (f"settled difference between measured and commanded angle {f['offset']:+.4f} rad "
                f"(usual {f['ref']:+.4f} rad, tolerance {f['tol']:.4f} rad)")


@plugin("check", "frozen_encoder")
class FrozenEncoderCheck(RuleCheck):
    id = "frozen_encoder"
    code = "F3"
    fault_type = "frozen_encoder"
    label = "Frozen encoder"
    layer = "sensor"
    applies_classes = JOINTS
    indistinguishable_from = ("stuck_joint",)
    inputs_description = "Joint angle; command or IMU. All joints."
    description = "Bit-identical values over the window while the command or the body is moving."
    typical_effect = ("the controller receives a constant angle, so it keeps pushing the joint and the "
                      "limb overshoots or does not follow")
    synonyms = ("frozen encoder", "frozen sensor", "encoder frozen")
    calibration = {"constant_share": ("constant", "mean", 0.0)}

    def nominal(self, c: Component, w: WindowView) -> dict[str, float]:
        return {"constant": 1.0 if float(np.ptp(measured(c, w)[0])) == 0.0 else 0.0}

    def score(self, c: Component, w: WindowView) -> Score:
        angle, cmd = joint_signals(c, w)
        spread = float(np.ptp(angle))
        if spread > 0.0:
            return Score(0.0, {"spread": spread})
        usual = self.cal(c, "constant_share", -1.0)  # -1: not calibrated
        if usual > self.param("constant_ok", 0.05):
            raise NotEvaluable("constant readings are normal for this joint")
        if 0.0 <= usual <= self.param("constant_never", 0.001):
            # a live encoder of this joint always flickers: identical values need no other witness
            return Score(1.0, {"spread": 0.0, "by": "calibration"})
        if cmd is not None:
            moved = float(np.ptp(cmd))
            if moved > self.param("move_tol", 0.10):
                return Score(1.0, {"spread": 0.0, "moved": moved, "by": "command"})
        imu = imu_window(self.ctx, w)
        if imu is not None:
            motion = rms(imu[:, :3] - imu[:, :3].mean(axis=0))
            if motion > self.param("imu_move", 0.05):
                return Score(1.0, {"spread": 0.0, "moved": motion, "by": "imu"})
        raise NotEvaluable("no motion in window")

    def explain(self, c: Component, w: WindowView, s: Score) -> str:
        if s.likelihood <= 0.0:
            return f"values vary (range {s.facts['spread']:.4f} rad)"
        if s.facts["by"] == "calibration":
            return "values identical over the window; in fault-free recordings this joint never reads a constant value"
        if s.facts["by"] == "command":
            return f"values identical over the window while the command moved {s.facts['moved']:.3f} rad"
        return f"values identical over the window while the IMU measured motion ({s.facts['moved']:.3f} rad/s RMS)"


@plugin("check", "imu_inconsistency")
class ImuInconsistencyCheck(RuleCheck):
    """Optional check (F4). Only the accelerometer part is implemented: the recorded
    streams carry no orientation estimate to compare the gyroscope integral against."""

    id = "imu_inconsistency"
    code = "F4"
    fault_type = "imu_inconsistency"
    label = "IMU inconsistency"
    layer = "sensor"
    applies_classes = ("imu",)
    inputs_description = "IMU."
    description = "Accelerometer magnitude at rest different from g."
    typical_effect = "the balance estimate is biased, so the robot leans or corrects its posture without reason"
    synonyms = ("imu inconsistency", "imu fault", "imu bias")
    calibration = {"imu_hf_floor": ("gyro_hf", "p99", 1e-3), "gravity": ("magnitude", "p50", 0.0),
                   "gravity_tol": ("magnitude", "spread99", 0.2)}

    def nominal(self, c: Component, w: WindowView) -> dict[str, float]:
        data = w.stream(c.signals["data"].stream).values
        out = {"gyro_hf": max(hf_rms(data[:, k]) for k in range(3))}
        if rms(data[:, :3]) <= self.param("rest_gyro", 0.2):
            out["magnitude"] = float(np.linalg.norm(data[:, 3:6], axis=1).mean())
        return out

    def score(self, c: Component, w: WindowView) -> Score:
        data = w.stream(c.signals["data"].stream).values
        gyro, accel = data[:, :3], data[:, 3:6]
        if rms(gyro) > self.param("rest_gyro", 0.2):
            raise NotEvaluable("robot not at rest")
        magnitude = float(np.linalg.norm(accel, axis=1).mean())
        expected, tol = self.cal(c, "gravity", 9.81), self.cal(c, "gravity_tol", 0.5)
        error = abs(magnitude - expected)
        return Score(loglin(error / tol, 1.3, 2.5), {"magnitude": magnitude, "expected": expected, "tol": tol})

    def explain(self, c: Component, w: WindowView, s: Score) -> str:
        f = s.facts
        return (f"accelerometer magnitude at rest {f['magnitude']:.2f} m/s^2 "
                f"(expected {f['expected']:.2f} m/s^2, tolerance {f['tol']:.2f})")


@plugin("check", "tactile_dropout")
class TactileDropoutCheck(RuleCheck):
    """A pad that normally reads a live level and now reads nothing. Which pads are live,
    and at which level, comes from calibration (``fg train`` with kind ``calibration``)."""

    id = "tactile_dropout"
    code = "F5"
    fault_type = "tactile_dropout"
    label = "Tactile dropout"
    layer = "sensor"
    applies_classes = ("pressure",)
    inputs_description = "Hand pressure pads. Hands."
    description = "Pressure readings vanishing: a pad that is live in nominal recordings reads zero."
    typical_effect = "the hand does not feel the object, so a grasp is not detected or is too weak or too strong"
    synonyms = ("tactile dropout", "pressure dropout", "tactile fault")
    PADS = 16  # calibration keys are declared up to this many pads per sensor
    calibration = {f"level_{k}": (f"level_{k}", "p50", 0.0) for k in range(PADS)}

    def nominal(self, c: Component, w: WindowView) -> dict[str, float]:
        pressure = w.stream(c.signals["data"].stream).values
        return {f"level_{k}": float(np.abs(pressure[:, k]).mean()) for k in range(min(pressure.shape[1], self.PADS))}

    def score(self, c: Component, w: WindowView) -> Score:
        pressure = w.stream(c.signals["data"].stream).values
        eps = self.param("zero_eps", 1e-6)
        live = [k for k in range(pressure.shape[1]) if self.cal(c, f"level_{k}", 0.0) > self.param("live_min", 10.0)]
        if not live:
            raise NotEvaluable("pads not calibrated")
        dead = [k for k in live if float(np.abs(pressure[:, k]).max()) <= eps]
        return Score(1.0 if dead else 0.0, {"dead": len(dead), "live": len(live)})

    def explain(self, c: Component, w: WindowView, s: Score) -> str:
        return f"{s.facts['dead']} of {s.facts['live']} live pressure pads read zero over the window"
