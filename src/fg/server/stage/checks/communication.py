"""Communication-layer checks on streams: F11 stream gap, F12 stream latency,
F13 timestamp anomaly (RASD Table 2.3)."""

from __future__ import annotations

import numpy as np

from fg.core.checks import NotEvaluable, RuleCheck, Score, lin
from fg.core.plugins import plugin
from fg.core.snapshot import WindowView
from fg.core.topology import Component

from ._features import DEFAULTS


class _StreamCheck(RuleCheck):
    layer = "communication"
    applies_classes = ("stream",)
    gap_sensitive = False  # these checks are *about* gaps and timing: a gap is their evidence


@plugin("check", "stream_gap")
class StreamGapCheck(_StreamCheck):
    id = "stream_gap"
    code = "F11"
    fault_type = "stream_gap"
    label = "Stream gap"
    inputs_description = "Gap log. Streams."
    description = "Gaps and lost samples recorded by the Recorder in the window."
    typical_effect = ("telemetry of this stream is missing, so the components it carries cannot be "
                      "observed during the gap")
    synonyms = ("stream gap", "communication fault", "packet loss", "lost samples", "dropout", "gap")

    def score(self, c: Component, w: WindowView) -> Score:
        stream = c.signals["data"].stream
        sw = w.stream(stream)
        overlap = w.gap_overlap(stream)
        lost = int((np.diff(sw.seq) - 1).clip(min=0).sum()) if sw.n > 1 else 0
        expected = max(1.0, sw.rate * w.length)
        by_gap = min(1.0, overlap / (0.5 * w.length))
        by_loss = lin(lost / expected, 0.1, 0.5)
        return Score(max(by_gap, by_loss), {"overlap": overlap, "lost": lost, "samples": sw.n})

    def explain(self, c: Component, w: WindowView, s: Score) -> str:
        f = s.facts
        return f"{f['overlap']:.2f} s of the window without samples; {f['lost']} samples lost by sequence number"


@plugin("check", "stream_latency")
class StreamLatencyCheck(_StreamCheck):
    id = "stream_latency"
    code = "F12"
    fault_type = "stream_latency"
    label = "Stream latency"
    inputs_description = "Timestamps. Streams."
    description = "Receive time minus source time above its calibrated value."
    typical_effect = "telemetry of this stream arrives late, so what is displayed and diagnosed lags the robot"
    synonyms = ("stream latency", "latency", "delayed telemetry", "communication delay")

    def score(self, c: Component, w: WindowView) -> Score:
        sw = w.stream(c.signals["data"].stream)
        if sw.n == 0:
            raise NotEvaluable("no samples")
        latency = float(np.mean(sw.rcv_ts - sw.src_ts))
        ref = self.cal(c, "latency_s", DEFAULTS["latency_s"])
        return Score(lin(latency - ref, self.param("excess_lo", 0.05), self.param("excess_hi", 0.20)),
                     {"latency": latency, "ref": ref})

    def explain(self, c: Component, w: WindowView, s: Score) -> str:
        return f"mean latency {1000 * s.facts['latency']:.0f} ms (calibrated {1000 * s.facts['ref']:.0f} ms)"


@plugin("check", "timestamp_anomaly")
class TimestampAnomalyCheck(_StreamCheck):
    id = "timestamp_anomaly"
    code = "F13"
    fault_type = "timestamp_anomaly"
    label = "Timestamp anomaly"
    inputs_description = "Timestamps. Streams."
    description = "Non-monotonic or future source timestamps."
    typical_effect = "samples of this stream carry wrong times, so they are ordered or dated incorrectly"
    synonyms = ("timestamp anomaly", "out-of-order samples", "clock fault", "reordered samples")

    def score(self, c: Component, w: WindowView) -> Score:
        sw = w.stream(c.signals["data"].stream)
        if sw.n < 2:
            raise NotEvaluable("no samples")
        out_of_order = int((np.diff(sw.rcv_ts) < 0).sum())  # arrived before an earlier sample
        future = int((sw.src_ts > sw.rcv_ts + 1e-3).sum())
        bad = out_of_order + future
        return Score(0.0 if bad == 0 else min(1.0, 0.5 + 5.0 * bad / sw.n),
                     {"out_of_order": out_of_order, "future": future, "samples": sw.n})

    def explain(self, c: Component, w: WindowView, s: Score) -> str:
        f = s.facts
        return (f"{f['out_of_order']} of {f['samples']} samples arrived out of order; "
                f"{f['future']} carry a source time later than their arrival")
