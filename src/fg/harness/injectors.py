"""Built-in fault injectors, one per fault of the catalogue (RASD Table 2.3) plus a few that
no check is written for. Each corrupts only the series the fault would show in.

Magnitudes are parameters of the campaign case; the defaults are moderate faults, a few
times the level seen in fault-free recordings of the robot.
"""

from __future__ import annotations

import numpy as np

from fg.core.plugins import plugin
from fg.core.topology import Component

from .faults import EpisodeData, FaultSpec, Injector

JOINTS = ("arm_joint", "hand_joint", "leg_joint", "waist_joint")


class JointInjector(Injector):
    target_classes = JOINTS

    def series(self, ep: EpisodeData, target: Component, t0: float, t1: float):
        stream, channel = ep.signal(target, "angle")
        rows = stream.rows(t0, t1)
        return stream, channel, rows


@plugin("injector", "encoder_noise")
class EncoderNoise(JointInjector):
    """White noise added to the measured angle."""

    fault_type = "encoder_noise"
    defaults = {"std": 0.02}

    def apply(self, ep, spec, target, t0, t1, rng):
        stream, ch, rows = self.series(ep, target, t0, t1)
        stream.values[rows, ch] += rng.normal(0.0, float(self.param(spec, "std")), len(rows))


@plugin("injector", "encoder_offset")
class EncoderOffset(JointInjector):
    """A constant offset of the measured angle, optionally growing (``drift`` rad/s)."""

    fault_type = "encoder_offset"
    defaults = {"offset": 0.20, "drift": 0.0}

    def apply(self, ep, spec, target, t0, t1, rng):
        stream, ch, rows = self.series(ep, target, t0, t1)
        elapsed = stream.ts[rows] - t0
        stream.values[rows, ch] += float(self.param(spec, "offset")) + float(self.param(spec, "drift")) * elapsed


@plugin("injector", "frozen_encoder")
class FrozenEncoder(JointInjector):
    """The measured angle repeats its last value exactly."""

    fault_type = "frozen_encoder"
    also = ("stuck_joint",)

    def apply(self, ep, spec, target, t0, t1, rng):
        stream, ch, rows = self.series(ep, target, t0, t1)
        if len(rows):
            stream.values[rows, ch] = stream.values[max(rows[0] - 1, 0), ch]


@plugin("injector", "stuck_joint")
class StuckJoint(JointInjector):
    """The joint stops where it is; its encoder keeps reading, with its usual small noise."""

    fault_type = "stuck_joint"
    also = ("frozen_encoder",)
    defaults = {"noise": 3e-4}

    def apply(self, ep, spec, target, t0, t1, rng):
        stream, ch, rows = self.series(ep, target, t0, t1)
        if len(rows):
            held = stream.values[max(rows[0] - 1, 0), ch]
            stream.values[rows, ch] = held + rng.normal(0.0, float(self.param(spec, "noise")), len(rows))


@plugin("injector", "sluggish_tracking")
class SluggishTracking(JointInjector):
    """The joint covers only ``gain`` of its motion and lags by a further ``tau`` seconds."""

    fault_type = "sluggish_tracking"
    defaults = {"gain": 0.3, "tau": 0.5}

    def apply(self, ep, spec, target, t0, t1, rng):
        stream, ch, rows = self.series(ep, target, t0, t1)
        if not len(rows):
            return
        x = stream.values[rows, ch]
        gain, tau = float(self.param(spec, "gain")), float(self.param(spec, "tau"))
        dt = np.diff(stream.ts[rows], prepend=stream.ts[rows[0]])
        y = np.empty_like(x)
        y[0] = x[0]
        for i in range(1, len(x)):
            alpha = dt[i] / (tau + dt[i])
            y[i] = y[i - 1] + alpha * (x[0] + gain * (x[i] - x[0]) - y[i - 1])
        stream.values[rows, ch] = y


@plugin("injector", "oscillation")
class Oscillation(JointInjector):
    """A real vibration at one frequency: it shows in the joint, more weakly in its
    neighbours (``coupling``) and in the gyroscope (``imu`` rad/s per rad)."""

    fault_type = "oscillation"
    defaults = {"amplitude": 0.04, "frequency": 5.0, "coupling": 0.3, "imu": 1.0}

    def apply(self, ep, spec, target, t0, t1, rng):
        stream, ch, rows = self.series(ep, target, t0, t1)
        amp, freq = float(self.param(spec, "amplitude")), float(self.param(spec, "frequency"))
        phase = rng.uniform(0, 2 * np.pi)
        wave = lambda ts, shift=0.0: np.sin(2 * np.pi * freq * (ts - t0) + phase + shift)  # noqa: E731
        stream.values[rows, ch] += amp * wave(stream.ts[rows])
        coupling = float(self.param(spec, "coupling"))
        for other in target.neighbours:
            n_stream, n_ch = ep.signal(self.topology.component(other), "angle")
            n_rows = n_stream.rows(t0, t1)
            n_stream.values[n_rows, n_ch] += coupling * amp * wave(n_stream.ts[n_rows], 0.6)
        imu = self.topology.first("imu")
        gain = float(self.param(spec, "imu"))
        if imu is not None and gain > 0 and imu.signals["data"].stream in ep.streams:
            i_stream = ep.streams[imu.signals["data"].stream]
            i_rows = i_stream.rows(t0, t1)
            i_stream.values[i_rows, 1] += gain * amp * wave(i_stream.ts[i_rows], 1.2)


@plugin("injector", "range_violation")
class RangeViolation(JointInjector):
    """The encoder reports an angle beyond the joint's limit."""

    fault_type = "range_violation"
    defaults = {"beyond": 0.2, "side": "upper"}

    def apply(self, ep, spec, target, t0, t1, rng):
        stream, ch, rows = self.series(ep, target, t0, t1)
        beyond = float(self.param(spec, "beyond"))
        side = self.param(spec, "side")
        limit = target.upper if side == "upper" else target.lower
        if limit is None:
            raise ValueError(f"{target.id} has no {side} limit")
        stream.values[rows, ch] = limit + beyond if side == "upper" else limit - beyond


@plugin("injector", "spikes")
class Spikes(JointInjector):
    """Isolated jumps of single samples: a fault no specific check is written for, so the
    expected diagnosis is the unclassified anomaly (or the encoder noise it resembles)."""

    fault_type = "unclassified_anomaly"
    also = ("encoder_noise", "range_violation")
    defaults = {"size": 0.3, "rate": 2.0}

    def apply(self, ep, spec, target, t0, t1, rng):
        stream, ch, rows = self.series(ep, target, t0, t1)
        hit = rows[rng.random(len(rows)) < float(self.param(spec, "rate")) / stream.spec.rate]
        stream.values[hit, ch] += float(self.param(spec, "size")) * rng.choice([-1.0, 1.0], len(hit))


@plugin("injector", "imu_inconsistency")
class ImuBias(Injector):
    """The accelerometer reads a scaled magnitude."""

    fault_type = "imu_inconsistency"
    target_classes = ("imu",)
    defaults = {"scale": 1.25}

    def apply(self, ep, spec, target, t0, t1, rng):
        stream, _ = ep.signal(target, "data")
        rows = stream.rows(t0, t1)
        stream.values[np.ix_(rows, [3, 4, 5])] *= float(self.param(spec, "scale"))


@plugin("injector", "tactile_dropout")
class TactileDropout(Injector):
    """Pressure pads read zero (all of them, or the indices in ``pads``)."""

    fault_type = "tactile_dropout"
    target_classes = ("pressure",)
    defaults = {"pads": None}

    def apply(self, ep, spec, target, t0, t1, rng):
        stream, _ = ep.signal(target, "data")
        rows = stream.rows(t0, t1)
        pads = self.param(spec, "pads")
        cols = list(range(stream.values.shape[1])) if pads is None else [int(p) for p in pads]
        stream.values[np.ix_(rows, cols)] = 0.0


class StreamInjector(Injector):
    target_classes = ("stream",)
    signal = "data"


@plugin("injector", "stream_gap")
class StreamGap(StreamInjector):
    """Samples of a stream are lost: all of them (``loss`` 1.0, a gap) or a share of them."""

    fault_type = "stream_gap"
    defaults = {"loss": 1.0}

    def apply(self, ep, spec, target, t0, t1, rng):
        stream, _ = ep.signal(target, "data")
        rows = stream.rows(t0, t1)
        stream.keep[rows[rng.random(len(rows)) < float(self.param(spec, "loss"))]] = False


@plugin("injector", "stream_latency")
class StreamLatency(StreamInjector):
    """Samples arrive ``delay`` seconds later than usual."""

    fault_type = "stream_latency"
    defaults = {"delay": 0.3}

    def apply(self, ep, spec, target, t0, t1, rng):
        stream, _ = ep.signal(target, "data")
        stream.delay[stream.rows(t0, t1)] += float(self.param(spec, "delay"))


@plugin("injector", "timestamp_anomaly")
class TimestampAnomaly(StreamInjector):
    """A share of the samples arrives after later ones (``mode: reorder``), or samples are
    stamped ahead of their arrival (``mode: future``)."""

    fault_type = "timestamp_anomaly"
    defaults = {"mode": "reorder", "share": 0.3, "ahead": 0.5}

    def apply(self, ep, spec, target, t0, t1, rng):
        stream, _ = ep.signal(target, "data")
        rows = stream.rows(t0, t1)
        hit = rows[rng.random(len(rows)) < float(self.param(spec, "share"))]
        if self.param(spec, "mode") == "future":
            stream.ts[hit] += float(self.param(spec, "ahead"))
        else:
            stream.delay[hit] += 2.5 / stream.spec.rate
