// FaultGuard-G1 operator interface. Everything shown comes from the server's API; text is
// always inserted as text, never as markup.
"use strict";

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  for (const child of children) node.append(child);
  return node;
};
const api = async (path, body) => {
  const response = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : `request failed (${response.status})`);
  return data;
};
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

const state = {workbench: false, recordings: [], injectors: [], selected: null, analysis: null, open: false};

// ---- steps ------------------------------------------------------------------------------
function setStep(active) {
  for (const li of document.querySelectorAll("#steps li")) {
    const n = Number(li.dataset.step);
    li.classList.toggle("active", n === active);
    li.classList.toggle("done", n < active);
  }
}

// ---- step 1: recordings -------------------------------------------------------------------
function renderRecordings() {
  const task = $("task-filter").value, heldOut = $("held-out-only").checked;
  const body = $("recordings").tBodies[0];
  body.replaceChildren();
  const shown = state.recordings.filter((r) => (!task || r.task === task) && (!heldOut || r.held_out));
  for (const r of shown) {
    const radio = el("input", {type: "radio", name: "recording", checked: state.selected === r.episode});
    radio.setAttribute("aria-label", `Select ${r.episode}`);
    const row = el("tr", {}, el("td", {}, radio), el("td", {textContent: r.task || "-"}),
      el("td", {textContent: r.episode}), el("td", {textContent: `${r.duration_s} s`}),
      el("td", {textContent: r.held_out ? "held out" : "training"}));
    row.classList.toggle("selected", state.selected === r.episode);
    row.title = r.instruction || "";
    row.addEventListener("click", () => { state.selected = r.episode; $("analyze").disabled = false; renderRecordings(); });
    body.append(row);
  }
  $("recording-count").textContent = `${shown.length} of ${state.recordings.length} recordings`;
  if (!state.recordings.length) {
    body.append(el("tr", {}, el("td", {colSpan: 5, textContent:
      "No recordings imported yet. Run: fg episodes fetch --limit 30   then: fg train"})));
  }
}

function renderInjectors() {
  const type = $("inject-type");
  type.replaceChildren(...state.injectors.map((i) => el("option", {value: i.name, textContent: i.name.replaceAll("_", " ")})));
  renderTargets();
}
function renderTargets() {
  const injector = state.injectors.find((i) => i.name === $("inject-type").value);
  $("inject-target").replaceChildren(...(injector ? injector.targets : []).map((t) => el("option", {value: t, textContent: t})));
  $("inject-help").textContent = injector ? injector.description : "";
}

async function analyze() {
  const mode = document.querySelector("input[name=inject]:checked").value;
  const inject = {mode};
  if (mode === "chosen") Object.assign(inject, {type: $("inject-type").value, target: $("inject-target").value,
    onset: Number($("inject-onset").value) || 0});
  $("analyze").disabled = true;
  $("analyze-note").textContent = "Loading the recording and running the discriminator…";
  try {
    state.analysis = await api("/api/analysis", {episode: state.selected, inject});
    state.open = true;
    $("answer").replaceChildren(); $("evidence").hidden = true;
    renderAnalysis();
    await refreshSide();
    if (state.analysis.screening && state.analysis.screening.faulty) await diagnose();
  } catch (error) {
    $("analyze-note").textContent = error.message;
  } finally {
    $("analyze").disabled = !state.selected;
    if ($("analyze-note").textContent.startsWith("Loading")) $("analyze-note").textContent = "";
  }
}

// ---- step 2: discriminator ------------------------------------------------------------------
function renderAnalysis() {
  const a = state.analysis;
  $("step2").hidden = !a;
  if (!a) return;
  $("recording-title").textContent = `${a.episode} - ${a.task || "task not named"} - ${a.duration_s} s` +
    (a.instruction ? ` - "${a.instruction}"` : "");
  const box = $("screening");
  box.replaceChildren();
  const s = a.screening;
  if (!s) {
    box.append(el("p", {className: "notice", textContent:
      "The discriminator is not trained yet (run: fg train). You can still ask the orchestrator."}));
  } else {
    const span = Math.max(s.threshold * 1.5, s.score, 1e-9);
    const meter = el("div", {className: "meter"});
    meter.append(el("i", {style: `width:${Math.min(100, 100 * s.score / span)}%`}),
                 el("u", {style: `left:${100 * s.threshold / span}%`}));
    meter.setAttribute("role", "img");
    meter.setAttribute("aria-label", `score ${s.score} against threshold ${s.threshold.toFixed(3)}`);
    box.append(el("div", {className: "screen"},
      el("span", {className: `big ${s.faulty ? "faulty" : "clean"}`, textContent: s.faulty ? "Faulty" : "Healthy"}),
      meter, el("span", {className: "muted", textContent:
        `score ${s.score.toFixed(3)}, threshold ${s.threshold.toFixed(3)}, ${s.windows} windows`})));
    box.append(el("p", {className: "muted", textContent: s.faulty
      ? "The trajectories look abnormal. The discriminator does not say what or where: the orchestrator does."
      : "The trajectories look like those of fault-free recordings. Nothing is sent to the orchestrator unless you ask."}));
  }
  $("diagnose").textContent = a.diagnosed ? "Ask the orchestrator again" : (s && !s.faulty ? "Diagnose anyway" : "Ask the orchestrator");
  $("reveal").hidden = a.inject_mode !== "random" || a.truth !== null;
  const truth = $("truth");
  truth.hidden = a.truth === null;
  if (a.truth !== null) {
    truth.textContent = a.truth.length
      ? "Injected: " + a.truth.map((t) => `${t.injector.replaceAll("_", " ")} on ${t.component} from ${t.t0.toFixed(1)} s`).join("; ")
      : "Nothing was injected: this is the recording as it was made.";
  }
  setStep(a.diagnosed ? 4 : (s && !s.faulty ? 2 : 3));
}

async function diagnose(prompt) {
  $("busy").hidden = false;
  try {
    if (state.workbench) {
      state.analysis = await api("/api/analysis/diagnose", {prompt: prompt || null});
      renderAnalysis();
      renderAnswer(state.analysis.answer);
    } else {
      renderAnswer(await api("/api/prompts", {text: prompt}));
    }
  } catch (error) {
    $("answer").replaceChildren(el("p", {className: "notice", textContent: error.message}));
  } finally {
    $("busy").hidden = true;
    await refreshSide();
  }
}

// ---- step 3: the report -----------------------------------------------------------------------
function renderAnswer(answer) {
  const box = $("answer");
  box.replaceChildren();
  if (!answer) return;
  if (answer.kind !== "report") {
    box.append(el("p", {className: "notice", textContent: answer.text}));
    if (answer.form_defaults) { $("form-box").open = true; }
    return;
  }
  const r = answer.report, report = el("div", {className: "report"});
  report.append(el("p", {className: "muted", textContent: `"${r.prompt}"`}));
  if (!r.verdict_block.length) report.append(el("p", {textContent: "No finding to show."}));
  for (const v of r.verdict_block) {
    const what = v.fault_label ? `${v.fault_label} - ${v.component_label}` : v.component_label;
    const meta = [v.region ? v.region.replaceAll("_", " ") : null,
      v.confidence != null ? `confidence ${v.confidence.toFixed(2)}` : null,
      v.other_hypotheses.length ? "also: " + v.other_hypotheses.map((h) => `${h.fault_type.replaceAll("_", " ")} ${h.confidence.toFixed(2)}`).join(", ") : null,
      `coverage ${Math.round(100 * v.coverage)}%`,
      v.record_id ? `record ${v.record_id} ${v.record_state}` : null].filter(Boolean).join("  |  ");
    const open = el("button", {textContent: "Evidence", type: "button"});
    open.addEventListener("click", () => showEvidence(v.finding_id));
    report.append(el("div", {className: "verdict"},
      el("div", {}, el("span", {className: `badge ${v.verdict}`, textContent: v.verdict})),
      el("div", {}, el("div", {className: "what", textContent: what}), el("div", {className: "meta", textContent: meta}), open)));
  }
  for (const [label, text] of [["Effect", r.effect], ["Reason", r.reason], ["Summary", r.narrative]]) {
    if (text) report.append(el("p", {}, el("span", {className: "label", textContent: label}), text));
  }
  if (r.evidence_refs.length) {
    const list = el("ul");
    for (const e of r.evidence_refs) {
      const item = el("li", {textContent: `${e.check.replaceAll("_", " ")}: ${e.explanation} (${e.windows_above_conf} of ${e.windows} windows above the confirmation threshold)`});
      const open = el("button", {textContent: "Plot", type: "button"});
      open.addEventListener("click", () => showEvidence(e.finding_id));
      item.append(open);
      list.append(item);
    }
    report.append(el("p", {}, el("span", {className: "label", textContent: "Evidence"})), list);
  }
  if (r.scope) {
    const s = r.scope, counts = Object.entries(s.verdict_counts).map(([k, n]) => `${n} ${k}`).join(", ");
    const scope = el("details", {}, el("summary", {textContent:
      `Scope: ${s.targets.length} targets, source time ${s.t0.toFixed(1)}-${s.t1.toFixed(1)} s, coverage ${Math.round(100 * s.coverage)}% (${counts})`}));
    const list = el("ul");
    for (const c of s.checks) {
      const why = Object.entries(c.not_evaluable).map(([k, n]) => `${k}: ${n}`).join("; ");
      list.append(el("li", {textContent: `${c.check.replaceAll("_", " ")}: coverage ${Math.round(100 * c.coverage)}%` + (why ? ` (not evaluable - ${why})` : "")}));
    }
    scope.append(list);
    report.append(scope);
  }
  if (r.tool_trace.length) {
    const trace = el("details", {}, el("summary", {textContent: `Tool calls of the orchestrator (${r.tool_trace.length})`}));
    const list = el("ol");
    for (const t of r.tool_trace) list.append(el("li", {textContent: `${t.tool}(${JSON.stringify(t.args)}) -> ${t.ok ? t.summary : "failed: " + t.error}`}));
    trace.append(list);
    report.append(trace);
  }
  const how = {validated: "explanation validated against the findings", revised: "explanation revised after validation",
               templated: "explanation written from the findings by template"}[r.validation] || r.validation;
  report.append(el("p", {className: "muted", textContent:
    `Composed by ${r.composed_by.replaceAll("_", " ")}; ${how}` +
    (answer.machine_time_s != null ? `; machine time ${answer.machine_time_s.toFixed(2)} s` : "") + "."}));
  box.append(report);
}

// ---- step 4: evidence, records, status ----------------------------------------------------------
function plot(canvas, series, {bands = [], yMin, yMax, lines = []} = {}) {
  const ctx = canvas.getContext("2d"), W = canvas.width, H = canvas.height, pad = {l: 52, r: 10, t: 10, b: 22};
  ctx.clearRect(0, 0, W, H);
  const xs = series.flatMap((s) => s.t), ys = series.flatMap((s) => s.v).filter((v) => v != null);
  if (!xs.length || !ys.length) return;
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  let y0 = yMin ?? Math.min(...ys), y1 = yMax ?? Math.max(...ys);
  if (y1 - y0 < 1e-9) { y0 -= 0.5; y1 += 0.5; }
  const X = (t) => pad.l + (W - pad.l - pad.r) * (t - x0) / Math.max(x1 - x0, 1e-9);
  const Y = (v) => H - pad.b - (H - pad.t - pad.b) * (v - y0) / (y1 - y0);
  ctx.font = "11px system-ui"; ctx.fillStyle = css("--muted"); ctx.strokeStyle = css("--line"); ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const v = y0 + (y1 - y0) * i / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(W - pad.r, Y(v)); ctx.stroke();
    ctx.fillText(v.toFixed(Math.abs(y1 - y0) < 1 ? 3 : 2), 4, Y(v) + 4);
  }
  for (let i = 0; i <= 5; i++) { const t = x0 + (x1 - x0) * i / 5; ctx.fillText(`${t.toFixed(1)} s`, X(t) - 12, H - 6); }
  for (const b of bands) { ctx.fillStyle = b.color; ctx.globalAlpha = 0.15; ctx.fillRect(X(b.t0), pad.t, Math.max(1, X(b.t1) - X(b.t0)), H - pad.t - pad.b); ctx.globalAlpha = 1; }
  for (const l of lines) { ctx.strokeStyle = l.color; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(pad.l, Y(l.y)); ctx.lineTo(W - pad.r, Y(l.y)); ctx.stroke(); ctx.setLineDash([]); }
  for (const s of series) {
    ctx.strokeStyle = s.color; ctx.lineWidth = 1.6; ctx.beginPath();
    let pen = false;
    s.t.forEach((t, i) => {
      if (s.v[i] == null) { pen = false; return; }
      pen ? ctx.lineTo(X(t), Y(s.v[i])) : ctx.moveTo(X(t), Y(s.v[i]));
      pen = true;
    });
    ctx.stroke();
  }
}

async function showEvidence(findingId) {
  let data;
  try { data = await api(`/api/findings/${encodeURIComponent(findingId)}/evidence`); } catch (error) { return; }
  const f = data.finding;
  $("evidence").hidden = false;
  $("evidence-title").textContent = `${data.component_label}: ${f.verdict} (finding ${f.finding_id})`;
  const palette = [css("--accent"), css("--suspected"), css("--healthy"), css("--confirmed")];
  const shown = data.signals.slice(0, 4).map((s, i) => ({t: s.t, v: s.v, color: palette[i % palette.length], name: s.name}));
  const gaps = (data.signals[0]?.gaps || []).map((g) => ({t0: g[0], t1: g[1], color: css("--confirmed")}));
  plot($("plot-signal"), shown, {bands: gaps});
  const starts = f.fused.map((_, k) => f.t0 + k * f.hop_s + f.window_s / 2);
  plot($("plot-likelihood"), [{t: starts, v: f.fused, color: css("--ink")}], {yMin: 0, yMax: 1, lines: [
    {y: data.thresholds.theta_c, color: css("--confirmed")}, {y: data.thresholds.theta_s, color: css("--suspected")},
    {y: data.thresholds.theta_h, color: css("--healthy")}]});
  $("evidence-legend").textContent = "Top: " + (shown.map((s) => s.name).join(", ") || "no signal archived") +
    " (shaded: gaps). Bottom: fused fault likelihood per window, with the confirmation, suspicion and health thresholds.";
  const list = $("evidence-list");
  list.replaceChildren();
  for (const e of f.evidence) list.append(el("li", {textContent:
    `${data.labels[e.check] || e.check}: ${e.explanation} - ${e.windows_above_conf} of ${e.windows_evaluable} evaluable windows above the confirmation threshold`}));
  for (const n of f.not_evaluable) list.append(el("li", {className: "muted", textContent:
    `${n.check.replaceAll("_", " ")} not evaluable in ${n.windows} windows: ` + Object.entries(n.reasons).map(([k, c]) => `${k} (${c})`).join(", ")}));
  $("evidence").scrollIntoView({behavior: "smooth", block: "nearest"});
  if (state.workbench) setStep(4);
}

async function refreshSide() {
  for (const id of ["step3", "step4"]) $(id).hidden = state.workbench && !state.open;
  if (state.workbench && !state.open) { $("status").textContent = "no recording open"; return; }
  try {
    const {records} = await api("/api/records");
    const body = $("records").tBodies[0];
    body.replaceChildren();
    for (const r of records) {
      const actions = el("td");
      if (r.state === "CONFIRMED") {
        for (const [label, decision] of [["Accept", "ACCEPT"], ["Dismiss", "DISMISS"]]) {
          const button = el("button", {textContent: label, type: "button"});
          button.addEventListener("click", async () => {
            try { await api(`/api/records/${r.record_id}/decision`, {decision}); } catch (error) { alert(error.message); }
            refreshSide();
          });
          actions.append(button, " ");
        }
      } else {
        actions.textContent = r.decided_by ? `by ${r.decided_by}` : "";
      }
      body.append(el("tr", {}, el("td", {textContent: r.record_id}), el("td", {textContent: r.component_label}),
        el("td", {textContent: r.fault_label}), el("td", {}, el("span", {className: `badge ${r.state}`, textContent: r.state})),
        el("td", {textContent: `${r.opened_at_s.toFixed(1)} s`}), actions));
    }
    if (!records.length) body.append(el("tr", {}, el("td", {colSpan: 6, className: "muted", textContent: "No fault record."})));
    const status = await api("/api/status");
    $("status").textContent = status.source_time == null ? "no telemetry"
      : `source time ${status.source_time.toFixed(1)} s` + (status.orchestrator_connected === false ? " - orchestrator not connected" : "");
    const streams = $("streams").tBodies[0];
    streams.replaceChildren(...status.streams.map((s) => el("tr", {}, el("td", {textContent: s.stream ?? s.id ?? ""}),
      el("td", {textContent: s.rate != null ? `${s.rate} Hz` : ""}), el("td", {textContent: s.committed ?? ""}),
      el("td", {textContent: s.invalid_values ?? 0}), el("td", {textContent: (s.recent_gaps || []).length}))));
    if ($("log-box").open) {
      const {entries} = await api("/api/log?tail=80");
      $("log").textContent = entries.map((e) => JSON.stringify(e)).join("\n");
    }
  } catch (error) { /* the next refresh will try again */ }
}

async function loadForm() {
  try {
    const options = await api("/api/form/options");
    const targets = $("form-targets");
    targets.replaceChildren();
    for (const region of options.topology.regions) {
      targets.append(el("option", {value: region.id, textContent: `${region.label} (whole region)`}));
      for (const c of region.components) targets.append(el("option", {value: c.id, textContent: `  ${c.label}`}));
    }
    $("form-checks").replaceChildren(...options.checks.map((c) => el("option", {value: c.id, textContent: `${c.code} ${c.label}`, title: c.description})));
  } catch (error) { /* no recording open yet */ }
}

// ---- wiring ----------------------------------------------------------------------------------
async function start() {
  const session = await api("/api/session");
  state.workbench = Boolean(session.workbench);
  for (const node of document.querySelectorAll(".workbench-only")) node.hidden = !state.workbench || node.id === "step2";
  $("steps").hidden = !state.workbench;
  $("mode").textContent = state.workbench
    ? `recorded tasks - planner: ${String(session.planner).replaceAll("_", " ")} - discriminator: ${session.discriminator ? session.discriminator.replaceAll("_", " ") : "not trained"}`
    : `live source: ${session.source}`;
  if (state.workbench) {
    const [recordings, injectors, current] = await Promise.all([api("/api/recordings"), api("/api/injectors"), api("/api/analysis")]);
    state.recordings = recordings.recordings; state.injectors = injectors.injectors;
    $("task-filter").append(...recordings.tasks.map((t) => el("option", {value: t, textContent: t})));
    renderRecordings(); renderInjectors(); setStep(1);
    if (current.analysis) { state.analysis = current.analysis; state.open = true; state.selected = current.analysis.episode;
      renderRecordings(); renderAnalysis(); renderAnswer(current.analysis.answer); $("analyze").disabled = false; }
  } else {
    state.open = true;
  }
  await loadForm();
  await refreshSide();
  if (location.hash.startsWith("#evidence=")) showEvidence(decodeURIComponent(location.hash.slice(10)));
  setInterval(refreshSide, state.workbench ? 5000 : 2000);
}

$("task-filter").addEventListener("change", renderRecordings);
$("held-out-only").addEventListener("change", renderRecordings);
$("inject-type").addEventListener("change", renderTargets);
for (const radio of document.querySelectorAll("input[name=inject]")) {
  radio.addEventListener("change", () => { $("chosen").hidden = document.querySelector("input[name=inject]:checked").value !== "chosen"; });
}
$("analyze").addEventListener("click", async () => { await analyze(); await loadForm(); });
$("diagnose").addEventListener("click", () => diagnose());
$("reveal").addEventListener("click", async () => { state.analysis = await api("/api/analysis/reveal", {}); renderAnalysis(); });
$("prompt-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = $("prompt").value.trim();
  if (!text) return;
  if (state.workbench && !state.open) { $("answer").replaceChildren(el("p", {className: "notice", textContent: "Choose a recording first."})); return; }
  diagnose(text);
});
$("request-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const pick = (id) => [...$(id).selectedOptions].map((o) => o.value);
  const targets = pick("form-targets");
  if (!targets.length) { $("answer").replaceChildren(el("p", {className: "notice", textContent: "Select at least one target."})); return; }
  $("busy").hidden = false;
  try {
    renderAnswer(await api("/api/form", {targets, checks: pick("form-checks"),
      interval: {end: "prompt", offset_s: Number($("form-offset").value) || 0, duration_s: Number($("form-duration").value) || 30}}));
  } catch (error) {
    $("answer").replaceChildren(el("p", {className: "notice", textContent: error.message}));
  } finally { $("busy").hidden = true; refreshSide(); }
});
$("log-box").addEventListener("toggle", refreshSide);
start().catch((error) => { $("status").textContent = error.message; });
