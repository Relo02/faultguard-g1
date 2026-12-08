"""Plain-text rendering of a report (CLI, logs, the harness). The verdict lines come from
the verdict block, never from the narrative."""

from __future__ import annotations

from fg.schemas import Report, Verdict


def render_text(report: Report) -> str:
    lines: list[str] = []
    for v in report.verdict_block:
        head = f"[{v.verdict.value}] "
        if v.verdict in (Verdict.CONFIRMED, Verdict.SUSPECTED) and v.fault_label:
            head += f"{v.fault_label} - {v.component_label}"
        else:
            head += v.component_label
        detail = []
        if v.region:
            detail.append(v.region.replace("_", " "))
        if v.confidence is not None:
            detail.append(f"confidence {v.confidence:.2f}")
        if v.other_hypotheses:
            detail.append("also: " + ", ".join(f"{h.fault_type.replace('_', ' ')} {h.confidence:.2f}"
                                                for h in v.other_hypotheses))
        detail.append(f"coverage {100 * v.coverage:.0f}%")
        if v.record_id:
            detail.append(f"record {v.record_id} {v.record_state.value if v.record_state else ''}".strip())
        lines.append(head)
        lines.append("    " + "  |  ".join(detail))
    if not report.verdict_block:
        lines.append("[HEALTHY] no evidence of a fault within what was examined")
    if report.effect:
        lines.append(f"Effect.   {report.effect}")
    if report.reason:
        lines.append(f"Reason.   {report.reason}")
    if report.narrative:
        lines.append(report.narrative)
    for v in report.visual_checks:
        lines.append(f"Camera.   {v.component_label}: {v.agreement.replace('_', ' ')}"
                     + (f" - {v.note}" if v.note else "")
                     + f"  (the language model's reading of the pictures; verdict unchanged)  [{v.finding_id}]")
    for c in report.corrections:
        lines.append(f"Correction. {c.component_label}: {c.method}" + (f" ({c.note})" if c.note else "")
                     + (f"; changed by {c.changed_rms_rad} rad RMS" if c.changed_rms_rad is not None else ""))
    for e in report.evidence_refs:
        ranges = "; ".join(f"samples {a}-{b} of {s}" for s, a, b in e.sample_ranges[:3])
        lines.append(f"Evidence. {e.check}: {e.windows_above_conf} of {e.windows} windows above the "
                     f"confirmation threshold" + (f"; {ranges}" if ranges else "") + f"  [{e.finding_id}]")
    if report.scope is not None:
        s = report.scope
        counts = ", ".join(f"{n} {v}" for v, n in s.verdict_counts.items())
        lines.append(f"Scope.    {len(s.targets)} targets, source time {s.t0:.1f}-{s.t1:.1f} s, "
                     f"coverage {100 * s.coverage:.0f}% ({counts})")
        for c in s.checks:
            why = "; ".join(f"{reason}: {n}" for reason, n in c.not_evaluable.items())
            lines.append(f"            {c.check}: coverage {100 * c.coverage:.0f}%" + (f" (not evaluable - {why})" if why else ""))
    if report.missing_context:
        lines.append("Missing context: " + "; ".join(report.missing_context))
    lines.append(f"How this answer was obtained (composed by: {report.composed_by.value}"
                 + (", without the language model" if report.without_language_model else "") + ")")
    for t in report.tool_trace:
        lines.append(f"  {t.seq}. {t.tool}: {t.summary or t.error or ('ok' if t.ok else 'failed')}")
    outcome = {"validated": "Narrative validated against the findings (no violation).",
               "revised": "Narrative revised once after a grounding violation.",
               "templated": "Narrative built from the findings by template."}[report.validation]
    lines.append(outcome)
    return "\n".join(lines)
