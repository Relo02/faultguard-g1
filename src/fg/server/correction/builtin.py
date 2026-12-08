"""Repairs of the fault types of the built-in checks."""

from __future__ import annotations

import numpy as np

from fg.core.plugins import plugin

from .base import Repair, RepairInput, RepairOutput, blend, command_model, follow_command, lowpass


class _Filter(Repair):
    cutoff = 3.0
    what = ""

    def apply(self, data: RepairInput) -> RepairOutput:
        smooth = lowpass(data.measured, data.rate, self.cutoff)
        return RepairOutput(blend(data.measured, smooth, data.t, data.onset),
                            f"{self.what}: kept the motion slower than {self.cutoff:g} Hz")


@plugin("repair", "encoder_noise")
class DenoiseEncoder(_Filter):
    """The joint moves as before; only its reading is noisy."""

    cutoff, what = 3.0, "removed the noise of the reading"


@plugin("repair", "oscillation")
class RemoveOscillation(_Filter):
    """The vibration is taken out; the slow, intended motion stays."""

    cutoff, what = 2.0, "removed the vibration"


@plugin("repair", "unclassified_anomaly")
class RemoveOutliers(Repair):
    """Isolated jumps are replaced by the local median."""

    def apply(self, data: RepairInput) -> RepairOutput:
        from scipy.signal import medfilt

        median = medfilt(data.measured, 5)
        spread = np.median(np.abs(data.measured - median)) * 1.4826 + 1e-4
        jump = np.abs(data.measured - median) > 6.0 * spread
        out = np.where(jump & (data.t >= data.onset - 0.5), median, data.measured)
        return RepairOutput(out, f"replaced {int(jump.sum())} outlying samples by the local median")


@plugin("repair", "encoder_offset")
class RemoveOffset(Repair):
    """The reading is shifted; the shift is estimated against the command and taken off."""

    def apply(self, data: RepairInput) -> RepairOutput:
        if data.command is None:
            return RepairOutput(None, "no correction", "the joint has no command to estimate the offset against")
        lag, bias = command_model(data)
        # the usual difference between reading and command of this joint, from fault-free
        # recordings if calibrated, else from this recording before the fault
        usual = data.nominal("offset_ref", None)
        known = usual is not None and abs(usual) < 1e6
        residual = data.measured - np.interp(data.t - lag, data.t, data.command) - (usual if known else bias)
        width = max(3, int(2.0 * data.rate) | 1)
        pad = np.pad(residual, width // 2, mode="edge")
        running = np.array([np.median(pad[i:i + width]) for i in range(len(residual))])
        if known:  # the offset is taken off wherever it shows, whenever the check first noticed it
            tolerance = max(float(data.nominal("offset_tol", 0.06) or 0.06), 0.02)
            out = data.measured - running * np.clip(np.abs(running) / (0.5 * tolerance), 0.0, 1.0)
        else:
            out = blend(data.measured, data.measured - running, data.t, data.onset)
        size = float(running[np.argmax(np.abs(running))])
        return RepairOutput(out, f"subtracted the estimated offset of the reading (up to {size:+.3f} rad against the command)")


class _FollowCommand(Repair):
    what = ""

    def apply(self, data: RepairInput) -> RepairOutput:
        if data.command is None:
            return RepairOutput(None, "no correction", "the joint has no command to rebuild its motion from")
        # the checks notice such a fault some time after it began: walk back to where the joint
        # first left the motion its command predicts, then fit the joint's lag on what precedes
        for _ in range(2):
            error = np.abs(data.measured - follow_command(data))
            width = max(3, int(data.rate) | 1)
            mean = np.convolve(np.pad(error, width // 2, mode="edge"), np.ones(width) / width, mode="valid")
            i = int(np.searchsorted(data.t, data.onset))
            while i > 0 and mean[i - 1] > 0.06:
                i -= 1
            earlier = float(data.t[min(i, len(data.t) - 1)])
            if earlier >= data.onset - 0.1:
                break
            data = RepairInput(data.component, data.t, data.measured, data.command, earlier, data.rate,
                               data.fault_type, data.nominal)
        lag, _ = command_model(data)
        out = blend(data.measured, follow_command(data), data.t, data.onset)
        return RepairOutput(out, f"{self.what}: motion rebuilt from the command, with the {lag:.2f} s lag "
                                 f"this joint had before the fault")


@plugin("repair", "frozen_encoder")
class UnfreezeEncoder(_FollowCommand):
    what = "the reading is stuck, the joint is assumed to follow its command"


@plugin("repair", "stuck_joint")
class FreeJoint(_FollowCommand):
    what = "the joint is assumed free again"


@plugin("repair", "sluggish_tracking")
class RestoreTracking(_FollowCommand):
    what = "the joint is assumed to track as before"


@plugin("repair", "range_violation")
class BackInRange(Repair):
    """Readings beyond the joint's limits are replaced."""

    def apply(self, data: RepairInput) -> RepairOutput:
        c = data.component
        lower = -np.inf if c.lower is None else c.lower
        upper = np.inf if c.upper is None else c.upper
        outside = (data.measured < lower) | (data.measured > upper)
        if data.command is not None:
            guess = np.clip(follow_command(data), lower, upper)
            how = "by the motion expected from the command"
        else:
            guess = np.clip(data.measured, lower, upper)
            how = "by the limit"
        return RepairOutput(np.where(outside, guess, data.measured),
                            f"replaced {int(outside.sum())} readings outside the joint's limits {how}")


class _NoMotionEffect(Repair):
    kinematic = False
    where = ""

    def apply(self, data: RepairInput) -> RepairOutput:
        return RepairOutput(None, "no change of the motion",
                            f"the fault is in {self.where}, not in how the joints move: the corrected run moves "
                            f"like the analysed one")


for _fault, _where in (("imu_inconsistency", "the inertial unit"), ("tactile_dropout", "the pressure pads"),
                       ("stream_gap", "the delivery of a stream"), ("stream_latency", "the delivery of a stream"),
                       ("timestamp_anomaly", "the timestamps of a stream")):
    plugin("repair", _fault)(type(f"NoMotionEffect_{_fault}", (_NoMotionEffect,), {"where": _where}))
