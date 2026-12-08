"""The repair plugin contract.

A repair turns the recorded signal of one component, plus the diagnosis, into the signal
the component would have shown without the fault. It sees what the checks saw (measured
angle, command, the finding) and nothing else: in particular no fault-free copy of the
recording. To add one, subclass :class:`Repair`, decorate it with
``@plugin("repair", "<fault type>")`` and it is used for findings of that type.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, ClassVar

import numpy as np

from fg.core.topology import Component


@dataclass
class RepairInput:
    component: Component
    t: np.ndarray                    # (n,) source times of the measured signal
    measured: np.ndarray             # (n,) the signal as recorded (gaps filled by interpolation)
    command: np.ndarray | None       # (n,) the commanded target at the same times, if the joint has one
    onset: float                     # source time at which the fault is estimated to begin
    rate: float
    fault_type: str
    #: calibrated nominal value of this joint by key (as the checks use it), or the default given
    nominal: Callable[[str, float | None], float | None] = lambda key, default=None: default


@dataclass
class RepairOutput:
    corrected: np.ndarray | None     # None: the fault does not change how the robot moves
    method: str                      # one line: what was done
    note: str = ""


class Repair(ABC):
    #: False for faults of sensors and streams that do not carry the joint's motion
    kinematic: ClassVar[bool] = True

    @abstractmethod
    def apply(self, data: RepairInput) -> RepairOutput: ...


# ---- numeric helpers shared by repairs -----------------------------------------------------
def lowpass(y: np.ndarray, rate: float, cutoff: float) -> np.ndarray:
    """Zero-phase low-pass: removes what is faster than ``cutoff`` Hz without delaying the rest."""
    from scipy.signal import butter, filtfilt

    if len(y) < 16 or cutoff >= 0.45 * rate:
        return y.copy()
    b, a = butter(3, cutoff / (0.5 * rate))
    return filtfilt(b, a, y, padlen=min(3 * max(len(a), len(b)), len(y) - 1))


def blend(original: np.ndarray, repaired: np.ndarray, t: np.ndarray, onset: float, ramp: float = 0.3) -> np.ndarray:
    """``original`` before the onset, ``repaired`` after it, with a short cross-fade."""
    weight = np.clip((t - onset) / max(ramp, 1e-6), 0.0, 1.0)
    return (1.0 - weight) * original + weight * repaired


def command_model(data: RepairInput, default_lag: float = 0.2) -> tuple[float, float]:
    """How this joint follows its command when it works: (lag in seconds, constant offset),
    measured on the part of the recording before the fault."""
    before = data.t < data.onset - 0.2
    step = 1.0 / data.rate
    if data.command is None:
        return 0.0, 0.0
    if before.sum() < 1.5 * data.rate or np.ptp(data.command[before]) < 0.05:
        k = int(round(default_lag / step))
        i = int(np.searchsorted(data.t, data.onset))
        j = max(i - k, 0)
        return default_lag, float(data.measured[max(i - 1, 0)] - data.command[max(j - 1, 0)])
    best = (np.inf, 0, 0.0)
    y, u = data.measured[before], data.command[before]
    for k in range(0, int(0.6 / step) + 1):
        d = y[k:] - u[:len(u) - k] if k else y - u
        bias = float(np.median(d))
        cost = float(np.mean(np.abs(d - bias)))
        if cost < best[0]:
            best = (cost, k, bias)
    return best[1] * step, best[2]


def follow_command(data: RepairInput) -> np.ndarray:
    """The joint's motion predicted from its command, with the lag and offset it had before the fault."""
    lag, bias = command_model(data)
    shifted = np.interp(data.t - lag, data.t, data.command)
    return shifted + bias
