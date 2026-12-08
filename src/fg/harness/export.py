"""Campaign results on disk: ``report.json`` (everything), ``metrics.csv`` (one row per
metric, for spreadsheets and side-by-side comparisons), ``summary.html`` (for people)."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path


def flatten(metrics: dict, prefix: str = "") -> list[tuple[str, object]]:
    rows = []
    for key, value in metrics.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            rows.extend(flatten(value, name + "."))
        else:
            rows.append((name, value))
    return rows


def export(report: dict, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    (out_dir / "report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["metric", "value"])
        writer.writerows(flatten(report["metrics"]))
    (out_dir / "summary.html").write_text(render_html(report), encoding="utf-8")


def _pct(value) -> str:
    return "n/a" if value is None else f"{100 * value:.0f}%"


def render_html(report: dict) -> str:
    m = report["metrics"]
    e = html.escape
    d, s, a, p = m["discriminator"], m["stage"], m["answers"], m["pipeline"]
    tiles = [
        ("Recordings", f"{m['cases']}", f"{m['faulty']} with a fault, {m['healthy']} healthy"),
        ("Discriminator", _pct(d["accuracy"]), f"recall {_pct(d['recall'])}, specificity {_pct(d['specificity'])}"),
        ("Fault detected", _pct(s["detection_rate"]), f"of {s['faults']} injected faults (all checks)"),
        ("Fault type right", _pct(s["classification_accuracy"]), "of the detected faults"),
        ("Answer right", _pct(a["answer_accuracy"]), f"of {a['prompts_answered']} answers"),
        ("Whole pipeline", _pct(p["accuracy"]), "healthy passed or fault explained"),
    ]
    rows = []
    for r in report["cases"]:
        truth = ", ".join(f"{t['injector']} on {t['component']}" for t in r["truth"]) or "none"
        flag = "n/a" if r["flagged"] is None else ("faulty" if r["flagged"] else "healthy")
        said = ", ".join(r["answer"]["confirmed"]) if r["answer"] and r["answer"].get("confirmed") else \
            ("not asked" if r["answer"] is None else "no confirmed fault")
        ok = "ok" if r["pipeline_correct"] else "miss"
        rows.append(f"<tr class='{ok}'><td>{e(r['case'])}</td><td>{e(r['task'])}</td><td>{e(truth)}</td>"
                    f"<td>{flag}</td><td>{e(said)}</td><td>{ok}</td></tr>")
    per = "".join(f"<tr><td>{e(k)}</td><td>{v['n']}</td><td>{v['detected']}</td><td>{v['classified']}</td></tr>"
                  for k, v in s["per_fault"].items())
    tiles_html = "".join(f"<div class='tile'><div class='k'>{e(k)}</div><div class='v'>{e(v)}</div>"
                         f"<div class='n'>{e(n)}</div></div>" for k, v, n in tiles)
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>{e(report['campaign'])}</title>
<style>
body{{font:14px/1.45 system-ui,sans-serif;margin:2rem auto;max-width:1100px;padding:0 1rem;color:#1c2330}}
h1{{font-size:1.4rem}} h2{{font-size:1.05rem;margin-top:2rem}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:.75rem}}
.tile{{border:1px solid #d6dbe3;border-radius:8px;padding:.75rem}}
.k{{color:#566;font-size:.8rem}} .v{{font-size:1.6rem;font-weight:600}} .n{{color:#566;font-size:.78rem}}
table{{border-collapse:collapse;width:100%}} th,td{{text-align:left;padding:.3rem .5rem;border-bottom:1px solid #e3e7ee}}
tr.miss td:last-child{{color:#b3261e;font-weight:600}} tr.ok td:last-child{{color:#1e7a3c}}
</style>
<h1>Campaign {e(report['campaign'])}</h1>
<p>Planner: {e(str(report['planner']))}. Checks: {e(str(report['checks_mode']))}. Orchestrator asked about:
{e('every recording' if report['diagnose'] == 'all' else 'recordings the discriminator flagged')}.</p>
<div class="tiles">{tiles_html}</div>
<h2>By injected fault (stage, all checks)</h2>
<table><tr><th>Fault</th><th>Injected</th><th>Detected</th><th>Type right</th></tr>{per}</table>
<p>False confirmations: {s['false_confirmations']} ({s['false_confirmations_per_hour']} per hour of recording).
Draft violation rate: {_pct(a['draft_violation_rate'])}. Median machine time per answer: {a['median_machine_time_s']} s.</p>
<h2>Cases</h2>
<table><tr><th>Case</th><th>Task</th><th>Injected</th><th>Discriminator</th><th>Report confirmed</th><th></th></tr>
{''.join(rows)}</table></html>"""
