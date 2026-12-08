"""Signal features shared by the check plugins (pure functions of NumPy arrays).

They are tuned to what recorded teleoperation looks like: the measured angle follows its
commanded target loosely (0.1-0.5 s behind, and the command is the noisier of the two), so
noise-like faults are looked for in the measured angle itself against the joint's own
calibrated level, not in the difference from the command.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from fg.core.checks import CheckContext, imu_window, joint_signals
from fg.core.snapshot import WindowView
from fg.core.topology import Component

SQRT6 = math.sqrt(6.0)
BAND = (2.0, 15.0)  # Hz: above the motion band, up to Nyquist of the 30 Hz streams

# class defaults used until ``fg train`` has measured the robot's own nominal levels
DEFAULTS = {
    "hf_floor": 4.0e-3,    # rad: high-frequency RMS of the measured angle
    "osc_floor": 4.0e-3,   # rad: largest narrowband amplitude in the band
    "offset_ref": 0.0,     # rad: usual settled difference between angle and command
    "offset_tol": 6.0e-2,  # rad: largest usual deviation from it
    "follow_min": 0.05,    # share of a commanded motion the joint covers at least
    "imu_hf_floor": 2.0e-2,  # rad/s
    "latency_s": 0.004,
}
SETTLE = 0.03     # rad: a joint whose command and angle move less than this is settled
MOVE_MIN = 0.30   # rad: a command that moves at least this much in a window excites tracking


def hf_rms(x: np.ndarray) -> float:
    """RMS of the second difference, scaled so that white noise of std s gives s."""
    if x.shape[0] < 3:
        return 0.0
    d2 = x[2:] - 2.0 * x[1:-1] + x[:-2]
    return float(np.sqrt(np.mean(d2 * d2))) / SQRT6


MOTION_HZ = (0.5, 1.0)  # commanded and voluntary motion lives below about 1 Hz


@lru_cache(maxsize=16)
def _window(n: int, rate: float) -> tuple[np.ndarray, float, np.ndarray]:
    """Hann window, its sum, and the projector onto the slow-motion subspace
    (constant, slope, and sinusoids at the motion frequencies)."""
    w = np.hanning(n)
    t = (np.arange(n) - (n - 1) / 2.0) / rate
    cols = [np.ones(n), t]
    for f in MOTION_HZ:
        cols += [np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t)]
    q, _ = np.linalg.qr(np.column_stack(cols))
    return w, float(w.sum()), q


def detrend(x: np.ndarray, rate: float) -> np.ndarray:
    """Remove slow motion, so that its spectral leakage is not read as vibration."""
    _, _, q = _window(x.shape[0], rate)
    return x - q @ (q.T @ x)


def band_features(x: np.ndarray, rate: float) -> tuple[float, float, float]:
    """(peak amplitude, peak frequency, share of band power in the peak and its neighbours)."""
    n = x.shape[0]
    if n < 12:
        return 0.0, 0.0, 0.0
    w, wsum, q = _window(n, rate)
    detrended = x - q @ (q.T @ x)
    spec = np.abs(np.fft.rfft(detrended * w)) * (2.0 / wsum)
    freqs = np.fft.rfftfreq(n, 1.0 / rate)
    band = (freqs >= BAND[0]) & (freqs <= BAND[1])
    if not band.any():
        return 0.0, 0.0, 0.0
    amp = np.where(band, spec, 0.0)
    k = int(np.argmax(amp))
    power = amp * amp
    total = float(power.sum())
    if total <= 0.0:
        return 0.0, float(freqs[k]), 0.0
    share = float(power[max(k - 1, 0) : k + 2].sum()) / total
    return float(amp[k]), float(freqs[k]), share


def measured(c: Component, w: WindowView) -> tuple[np.ndarray, float]:
    """Measured angle of a joint and its sampling rate."""
    ref = c.signals["angle"]
    sw = w.stream(ref.stream)
    return sw.channel(ref.channel), sw.rate


def settled_offset(angle: np.ndarray, cmd: np.ndarray, settle: float = SETTLE) -> float | None:
    """Mean difference between angle and command while both are at rest, else None.
    Only then is the difference free of the tracking lag."""
    if float(np.ptp(cmd)) > settle or float(np.ptp(angle)) > settle:
        return None
    return float(np.mean(angle - cmd))


def follow_ratio(angle: np.ndarray, cmd: np.ndarray, move_min: float = MOVE_MIN) -> tuple[float, float] | None:
    """(commanded excursion, share of it the measured angle covered), or None when the
    command does not move enough in the window to tell."""
    moved = float(np.ptp(cmd))
    if moved < move_min:
        return None
    return moved, float(np.ptp(angle)) / moved


def context_ratios(ctx: CheckContext, c: Component, w: WindowView) -> tuple[float, float]:
    """High-frequency level of the IMU and of the neighbouring joints, relative to their floors.

    Motion that is physically there shows in both; a fault of one sensor shows in neither.
    """
    imu_ratio = 1.0
    imu = imu_window(ctx, w)
    if imu is not None:
        gyro = imu[:, :3]
        imu_floor = ctx.calibration.classes.get("imu", {}).get("imu_hf_floor", DEFAULTS["imu_hf_floor"])
        imu_ratio = max(hf_rms(gyro[:, k]) for k in range(gyro.shape[1])) / imu_floor
    neighbour_ratio = 0.0
    for other in c.neighbours:
        n = ctx.topology.component(other)
        ref = n.signals["angle"]
        sw = w.stream(ref.stream)
        if sw is None or sw.n < 8 or not sw.channel_valid(ref.channel).all():
            continue
        n_floor = ctx.calibration.get(n, "hf_floor", DEFAULTS["hf_floor"])
        neighbour_ratio = max(neighbour_ratio, hf_rms(sw.channel(ref.channel)) / n_floor)
    return imu_ratio, neighbour_ratio


def shape_features(ctx: CheckContext, c: Component, w: WindowView) -> list[float]:
    """Feature vector of the hybrid models that separate encoder noise from oscillation."""
    x, rate = measured(c, w)
    floor = ctx.calibration.get(c, "hf_floor", DEFAULTS["hf_floor"])
    _, freq, share = band_features(x, rate)
    imu_ratio, neighbour_ratio = context_ratios(ctx, c, w)
    return [share, freq / rate, math.log1p(imu_ratio), math.log1p(neighbour_ratio),
            math.log1p(hf_rms(x) / floor)]


def anomaly_features(ctx: CheckContext, c: Component, w: WindowView) -> list[float]:
    """Calibration-normalised features of one joint window for the Isolation Forest."""
    x, rate = measured(c, w)
    _, cmd = joint_signals(c, w)
    cal = ctx.calibration
    hf_floor = cal.get(c, "hf_floor", DEFAULTS["hf_floor"])
    amp, _, share = band_features(x, rate)
    offset, follow = 0.0, 1.0
    if cmd is not None:
        off = settled_offset(x, cmd)
        if off is not None:
            offset = (off - cal.get(c, "offset_ref", DEFAULTS["offset_ref"])) / cal.get(c, "offset_tol", DEFAULTS["offset_tol"])
        fr = follow_ratio(x, cmd)
        if fr is not None:
            follow = min(fr[1], 2.0)
    speed = float(np.abs(np.diff(x)).max()) * rate if x.shape[0] > 1 else 0.0
    return [
        math.log1p(hf_rms(x) / hf_floor),
        math.log1p(amp / cal.get(c, "osc_floor", DEFAULTS["osc_floor"])),
        share,
        math.log1p(speed / (c.vmax or 20.0) * 10.0),
        float(np.clip(offset, -10, 10)),
        follow,
    ]
