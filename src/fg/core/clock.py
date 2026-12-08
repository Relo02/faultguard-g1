"""Clocks. All diagnostic times are *source time* in seconds (the robot's clock)."""

from __future__ import annotations

import asyncio
import time
from typing import Protocol


class IClock(Protocol):
    def now(self) -> float:
        """Current source time."""

    async def sleep_until(self, t: float) -> None:
        """Return when source time has reached ``t``."""


class WallClock:
    """Source time advancing ``rate`` times faster than real time, from ``origin``."""

    def __init__(self, origin: float = 0.0, rate: float = 1.0) -> None:
        self.origin = origin
        self.rate = rate
        self._m0 = time.monotonic()

    def now(self) -> float:
        return self.origin + (time.monotonic() - self._m0) * self.rate

    def rebase(self, origin: float) -> None:
        """Restart the clock at a source's first timestamp."""
        self.origin = origin
        self._m0 = time.monotonic()

    async def sleep_until(self, t: float) -> None:
        delay = (t - self.now()) / self.rate
        if delay > 0:
            await asyncio.sleep(delay)


class SimClock:
    """Simulated source time for lockstep runs: it never waits and only moves forward.

    Time advances when a source asks for a later instant or when the driver calls
    :meth:`set`; nothing depends on the wall clock, so runs are reproducible.
    """

    def __init__(self, origin: float = 0.0) -> None:
        self._now = origin

    def now(self) -> float:
        return self._now

    def set(self, t: float) -> None:
        self._now = max(self._now, t)

    def rebase(self, origin: float) -> None:
        self._now = origin

    async def sleep_until(self, t: float) -> None:
        self.set(t)
