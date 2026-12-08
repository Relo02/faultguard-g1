"""Time Resolver (FR12): relative expressions of a prompt become an interval relative to
the prompt time. The absolute interval is fixed later, by the Request Validator."""

from __future__ import annotations

import re
from dataclasses import dataclass

from fg.schemas import IntervalSpec

_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
          "eight": 8, "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40,
          "forty-five": 45, "fifty": 50, "sixty": 60, "ninety": 90, "half a": 0.5, "half an": 0.5,
          "a couple of": 2, "couple of": 2, "a few": 3, "few": 3, "several": 4}
_UNITS = {"s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0, "seconds": 1.0,
          "m": 60.0, "min": 60.0, "mins": 60.0, "minute": 60.0, "minutes": 60.0}
_NUM = r"(\d+(?:\.\d+)?|" + "|".join(sorted(map(re.escape, _WORDS), key=len, reverse=True)) + r")"
_UNIT = r"(seconds?|secs?|s|minutes?|mins?|m)\b"
_QTY = _NUM + r"\s*" + _UNIT
_APPROX = r"(?:about|around|roughly|approximately|maybe|some|nearly|almost|like)?\s*"

_BETWEEN = re.compile(r"between\s+" + _APPROX + _QTY + r"\s+and\s+" + _APPROX + _QTY + r"\s+ago", re.I)
_BETWEEN_SHARED = re.compile(r"between\s+" + _NUM + r"\s+and\s+" + _QTY + r"\s+ago", re.I)
_SINCE = re.compile(r"(?:since|starting|started|began|for)\s+" + _APPROX + _QTY + r"\s+(?:ago|now)", re.I)
_LAST = re.compile(r"(?:in|over|during|for|within)?\s*(?:the\s+)?(?:last|past|previous)\s+" + _APPROX
                   + r"(?:" + _QTY + r"|" + _UNIT + r")", re.I)
_AGO = re.compile(_APPROX + _QTY + r"\s+ago", re.I)
_NOW = re.compile(r"\b(?:right now|just now|at the moment|currently|a moment ago|a second ago)\b", re.I)


def _seconds(number: str, unit: str) -> float:
    n = _WORDS.get(number.lower())
    return (float(number) if n is None else float(n)) * _UNITS[unit.lower()]


@dataclass(frozen=True)
class ResolvedTime:
    interval: IntervalSpec
    matched: str | None  # the expression that was understood, or None for the default


class TimeResolver:
    def __init__(self, default_s: float, max_s: float, min_s: float = 10.0, margin: float = 1.25,
                 around_s: float = 15.0) -> None:
        self.default_s, self.max_s, self.min_s = default_s, max_s, min_s
        self.margin, self.around_s = margin, around_s

    def _clamp(self, duration: float) -> float:
        return round(min(self.max_s, max(self.min_s, duration)), 1)

    def resolve(self, prompt: str) -> ResolvedTime:
        m = _BETWEEN.search(prompt)
        if m:
            a, b = _seconds(m[1], m[2]), _seconds(m[3], m[4])
            return self._window(max(a, b), min(a, b), m[0])
        m = _BETWEEN_SHARED.search(prompt)
        if m:
            a, b = _seconds(m[1], m[3]), _seconds(m[2], m[3])
            return self._window(max(a, b), min(a, b), m[0])
        m = _SINCE.search(prompt)
        if m:  # the fault began then and may still be present: up to the prompt, with a margin before
            return ResolvedTime(IntervalSpec(duration_s=self._clamp(self.margin * _seconds(m[1], m[2]))), m[0].strip())
        m = _LAST.search(prompt)
        if m:
            seconds = _seconds(m[1], m[2]) if m[1] else _UNITS[m[3].lower()]
            return ResolvedTime(IntervalSpec(duration_s=self._clamp(seconds)), m[0].strip())
        m = _AGO.search(prompt)
        if m:  # something happened then: examine from a little before it up to the prompt
            return ResolvedTime(IntervalSpec(duration_s=self._clamp(_seconds(m[1], m[2]) + self.around_s)), m[0].strip())
        m = _NOW.search(prompt)
        if m:
            return ResolvedTime(IntervalSpec(duration_s=self._clamp(min(self.default_s, 30.0))), m[0])
        return ResolvedTime(IntervalSpec(), None)

    def _window(self, start_ago: float, end_ago: float, matched: str) -> ResolvedTime:
        return ResolvedTime(IntervalSpec(offset_s=round(end_ago, 1),
                                         duration_s=self._clamp(start_ago - end_ago)), matched.strip())
