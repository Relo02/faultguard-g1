"""Scoring of a case against its ground truth, and the campaign metrics (RASD 2.4.10).

Three things are scored separately, because they fail separately:

* the **discriminator** - was the recording flagged, and should it have been;
* the **stage** - what the checks find when asked about everything (the oracle request),
  independent of any planner: detection, classification, localisation, false confirmations;
* the **answer** - what the operator was told after the orchestrator chose what to examine.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from fg.core.config import AppConfig
from fg.schemas import Finding, Verdict

from .faults import GroundTruth


def _accepts(truth: GroundTruth) -> set[str]:
    return {truth.fault_type, *truth.also}


def _affected(truth: GroundTruth, topology) -> set[str]:
    """Components on which a confirmation is not a false one: the faulty component itself,
    and for a faulty stream everything the stream carries (and the reverse)."""
    out = {truth.component}
    target = topology.component(truth.component)
    streams = {target.signals["data"].stream} if target.cls == "stream" else set()
    for c in topology.components.values():
        if streams & set(c.streams):
            out.add(c.id)
    out.update(target.neighbours)  # a real vibration shakes the neighbouring joints too
    if truth.injector == "oscillation":
        imu = topology.first("imu")
        if imu is not None:
            out.add(imu.id)
    return out


def score_findings(truth: list[GroundTruth], findings: Iterable[Finding], topology, hop_s: float) -> dict:
    by_component = {f.component: f for f in findings}
    confirmed = [f for f in by_component.values() if f.verdict is Verdict.CONFIRMED]
    allowed: set[str] = set()
    faults = []
    for t in truth:
        allowed |= _affected(t, topology)
        f = by_component.get(t.component)
        detected = f is not None and f.verdict is Verdict.CONFIRMED
        suspected = f is not None and f.verdict in (Verdict.CONFIRMED, Verdict.SUSPECTED)
        top = f.top().fault_type if f is not None and f.top() else None
        named = {h.fault_type for h in f.hypotheses} if f is not None else set()
        region_hit = any(c.region == t.region and c.region is not None for c in confirmed)
        faults.append({
            "fault_type": t.fault_type, "injector": t.injector, "component": t.component, "region": t.region,
            "verdict": f.verdict.value if f is not None else None,
            "detected": detected, "suspected": suspected,
            "classified": detected and top in _accepts(t),
            "among_hypotheses": detected and bool(named & _accepts(t)),
            "top": top, "localized_component": detected, "localized_region": detected or region_hit,
            "windows_to_confirm": (round((f.confirmed_s - t.t0) / hop_s, 1)
                                   if detected and f.confirmed_s is not None else None),
        })
    false = [f.component for f in confirmed if f.component not in allowed]
    return {"faults": faults, "false_confirmations": false, "confirmed": [f.component for f in confirmed]}


def score_answer(truth: list[GroundTruth], answer, topology) -> dict | None:
    """Did the delivered report say the right thing: the faulty component with the right
    fault type when there is a fault, no confirmed fault when there is none."""
    if answer is None:
        return None
    if answer.report is None:
        return {"kind": answer.kind, "correct": False, "target_recall": 0.0 if truth else None,
                "machine_time_s": answer.machine_time_s, "composed_by": None}
    block = answer.report.verdict_block
    confirmed = [v for v in block if v.verdict is Verdict.CONFIRMED]
    named = {v.component for v in block}
    allowed: set[str] = set()
    hits = 0
    for t in truth:
        allowed |= _affected(t, topology)
        if any(v.component == t.component and (v.fault_type in _accepts(t) or
               {h.fault_type for h in v.other_hypotheses} & _accepts(t)) for v in confirmed):
            hits += 1
    spurious = [v.component for v in confirmed if v.component not in allowed]
    correct = (hits == len(truth) and not spurious) if truth else not confirmed
    return {"kind": answer.kind, "correct": correct,
            "target_recall": (sum(t.component in named for t in truth) / len(truth)) if truth else None,
            "confirmed": [f"{v.component}:{v.fault_type}" for v in confirmed], "spurious": spurious,
            "machine_time_s": answer.machine_time_s, "composed_by": answer.report.composed_by.value
            if hasattr(answer.report, "composed_by") else None}


def case_result(name: str, analysis, cfg: AppConfig) -> dict:
    topology = analysis.app.topology
    log = analysis.app.log
    validations = log.entries("validation")
    answers = log.entries("answer")
    has_fault = bool(analysis.truth)
    flagged = analysis.screening.faulty if analysis.screening else None
    answer = analysis.answers[-1] if analysis.answers else None
    scored = score_answer(analysis.truth, answer, topology)
    # the pipeline as a whole: a healthy recording passed, or a faulty one flagged and explained
    if flagged is False and not analysis.answers:
        pipeline_correct = not has_fault
    else:
        pipeline_correct = bool(scored and scored["correct"])
    return {
        "case": name, "episode": analysis.episode, "task": analysis.meta.get("task", ""),
        "duration_s": round(analysis.duration, 2), "truth": [t.as_dict() for t in analysis.truth],
        "has_fault": has_fault,
        "screening": analysis.screening.as_dict() if analysis.screening else None,
        "flagged": flagged, "diagnosed": bool(analysis.answers),
        "stage": score_findings(analysis.truth, analysis.oracle, topology, cfg.stage.hop_s),
        "answer": scored, "pipeline_correct": pipeline_correct,
        "drafts": len(validations), "draft_violations": sum(1 for v in validations if not v.get("ok", True)),
        "requests": [a.get("requests", 0) for a in answers],
        "records": [{"record_id": r["record_id"], "component": r["component"], "fault_type": r["fault_type"],
                     "state": r["state"]} for r in analysis.app.gateway.list_records()],
        "session": analysis.app.session_dir.name if analysis.app.session_dir else None,
    }


def _rate(hits: int, total: int) -> float | None:
    return round(hits / total, 4) if total else None


def summarise(results: list[dict]) -> dict:
    faulty = [r for r in results if r["has_fault"]]
    healthy = [r for r in results if not r["has_fault"]]
    screened = [r for r in results if r["flagged"] is not None]
    tp = sum(1 for r in screened if r["has_fault"] and r["flagged"])
    fn = sum(1 for r in screened if r["has_fault"] and not r["flagged"])
    fp = sum(1 for r in screened if not r["has_fault"] and r["flagged"])
    tn = sum(1 for r in screened if not r["has_fault"] and not r["flagged"])
    faults = [f for r in results for f in r["stage"]["faults"]]
    detected = [f for f in faults if f["detected"]]
    hours = sum(r["duration_s"] for r in results) / 3600.0
    false = sum(len(r["stage"]["false_confirmations"]) for r in results)
    per_type: dict[str, dict] = defaultdict(lambda: {"n": 0, "detected": 0, "classified": 0})
    for f in faults:
        row = per_type[f["injector"]]
        row["n"] += 1
        row["detected"] += f["detected"]
        row["classified"] += f["classified"]
    answered = [r for r in results if r["answer"] is not None]
    reports = [r for r in answered if r["answer"]["kind"] == "report"]
    times = sorted(r["answer"]["machine_time_s"] for r in answered if r["answer"]["machine_time_s"] is not None)
    waits = sorted(f["windows_to_confirm"] for f in detected if f["windows_to_confirm"] is not None)
    drafts = sum(r["drafts"] for r in results)
    requests = [n for r in results for n in r["requests"]]
    return {
        "cases": len(results), "faulty": len(faulty), "healthy": len(healthy),
        "discriminator": {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "recall": _rate(tp, tp + fn),
                          "specificity": _rate(tn, tn + fp), "precision": _rate(tp, tp + fp),
                          "accuracy": _rate(tp + tn, len(screened))},
        "stage": {"faults": len(faults), "detection_rate": _rate(len(detected), len(faults)),
                  "classification_accuracy": _rate(sum(f["classified"] for f in detected), len(detected)),
                  "true_type_among_hypotheses": _rate(sum(f["among_hypotheses"] for f in detected), len(detected)),
                  "localization_component": _rate(sum(f["localized_component"] for f in faults), len(faults)),
                  "localization_region": _rate(sum(f["localized_region"] for f in faults), len(faults)),
                  "false_confirmations": false,
                  "false_confirmations_per_hour": round(false / hours, 2) if hours else None,
                  "median_windows_to_confirm": waits[len(waits) // 2] if waits else None,
                  "per_fault": {k: dict(v) for k, v in sorted(per_type.items())}},
        "answers": {"prompts_answered": len(answered),
                    "answer_accuracy": _rate(sum(r["answer"]["correct"] for r in answered), len(answered)),
                    "target_recall": _rate(sum(1 for r in answered if r["answer"]["target_recall"] == 1.0),
                                           sum(1 for r in answered if r["answer"]["target_recall"] is not None)),
                    "draft_violation_rate": _rate(sum(r["draft_violations"] for r in results), drafts),
                    "reports_delivered": len(reports),
                    "requests_per_prompt": round(sum(requests) / len(requests), 2) if requests else None,
                    "median_machine_time_s": times[len(times) // 2] if times else None,
                    "max_machine_time_s": times[-1] if times else None},
        "pipeline": {"accuracy": _rate(sum(r["pipeline_correct"] for r in results), len(results)),
                     "faulty_explained": _rate(sum(r["pipeline_correct"] for r in faulty), len(faulty)),
                     "healthy_passed": _rate(sum(r["pipeline_correct"] for r in healthy), len(healthy))},
    }
