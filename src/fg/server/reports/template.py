"""Deterministic narrative built from findings only (FR37, FR53). Its wording follows the
verdict (FR38) and it always passes the Grounding Validator."""

from __future__ import annotations

from typing import Protocol, Sequence

from fg.core.topology import RobotTopology
from fg.schemas import EvidenceItem, Finding, Verdict


class CatalogueLike(Protocol):
    fault_types: dict

    def fault_label(self, fault_type: str) -> str: ...


def _sentence(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    return text[0].upper() + text[1:] + ("" if text.endswith((".", "!", "?")) else ".")


def top_evidence(f: Finding) -> EvidenceItem | None:
    """The evidence of the top hypothesis, or else the strongest check."""
    top = f.top()
    items = [e for e in f.evidence if e.max_likelihood is not None]
    if not items:
        return None
    for e in items:
        if top is not None and e.fault_type == top.fault_type:
            return e
    return max(items, key=lambda e: (e.windows_above_conf, e.max_likelihood))


class TemplateRenderer:
    def __init__(self, topology: RobotTopology, catalogue: CatalogueLike) -> None:
        self.topology = topology
        self.catalogue = catalogue

    def _where(self, f: Finding) -> str:
        label = self.topology.label(f.component)
        region = self.topology.regions.get(f.region or "")
        return f"the {label}" + (f" ({region.label})" if region and region.label not in label else "")

    def _reasons(self, f: Finding) -> str:
        reasons: dict[str, int] = {}
        for item in f.not_evaluable:
            for reason, n in item.reasons.items():
                reasons[reason] = reasons.get(reason, 0) + n
        ranked = sorted(reasons, key=lambda r: (-reasons[r], r))[:2]
        return ", ".join(ranked)

    # ---- the three parts of a report ---------------------------------------------------
    def effect(self, shown: Sequence[Finding]) -> str:
        for f in shown:
            top = f.top()
            if f.verdict in (Verdict.CONFIRMED, Verdict.SUSPECTED) and top is not None:
                info = self.catalogue.fault_types.get(top.fault_type)
                if info is not None and info.typical_effect:
                    return _sentence(info.typical_effect)
        return ""

    def reason(self, shown: Sequence[Finding]) -> str:
        for f in shown:
            if f.verdict not in (Verdict.CONFIRMED, Verdict.SUSPECTED):
                continue
            e = top_evidence(f)
            if e is None:
                continue
            return (f"{_sentence(self.catalogue.fault_label(e.fault_type) + ' check on ' + self._where(f))[:-1]}: "
                    f"{e.explanation}; {e.windows_above_conf} of {e.windows} windows above the confirmation threshold.")
        return ""

    def narrative(self, shown: Sequence[Finding], examined: Sequence[Finding]) -> str:
        parts: list[str] = []
        for f in shown:
            top = f.top()
            label = self.catalogue.fault_label(top.fault_type) if top else "A fault of unknown type"
            if f.verdict is Verdict.CONFIRMED:
                text = f"{label} is confirmed on {self._where(f)}"
                if top:
                    text += f", confidence {top.confidence:.2f}"
                others = [f"{self.catalogue.fault_label(h.fault_type)} (confidence {h.confidence:.2f})"
                          for h in f.hypotheses[1:]]
                if others:
                    text += "; the data fit also " + " and ".join(others)
                parts.append(_sentence(text))
                if f.confirmed_s is not None and f.first_suspected_s is not None:
                    parts.append(f"It was first suspected at {f.first_suspected_s:.1f} s and met the "
                                 f"confirmation rule at {f.confirmed_s:.1f} s of source time.")
            elif f.verdict is Verdict.SUSPECTED:
                text = f"A possible fault on {self._where(f)}: {label}"
                if top:
                    text += f", confidence {top.confidence:.2f}"
                parts.append(_sentence(text + "; the evidence did not last long enough to establish it"))
            elif f.verdict is Verdict.INCONCLUSIVE:
                why = self._reasons(f)
                parts.append(_sentence(f"Insufficient data for {self._where(f)}: the checks could be evaluated "
                                       f"on {100 * f.coverage:.0f}% of the interval" + (f" ({why})" if why else "")))
            if f.attributed_to:
                parts.append(_sentence(f"Part of its interval was not evaluated because telemetry of "
                                       f"{self.topology.label(f.attributed_to)} was missing"))
        shown_ids = {f.finding_id for f in shown}
        healthy = [f for f in examined if f.verdict is Verdict.HEALTHY and f.finding_id not in shown_ids] + \
                  [f for f in shown if f.verdict is Verdict.HEALTHY]
        if healthy:
            n = len(healthy)
            what = "component" if n == 1 else "components"
            if any(f.verdict is not Verdict.HEALTHY for f in shown):
                parts.append(f"No evidence of a fault on the other {n} {what} examined.")
            else:
                span = max(f.t1 for f in healthy) - min(f.t0 for f in healthy)
                parts.append(f"No evidence of a fault within what was examined: {n} {what} over {span:.1f} s.")
        if not parts:
            parts.append("No finding is available for this prompt.")
        return " ".join(parts)
