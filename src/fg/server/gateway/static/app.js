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
const words = (text) => String(text ?? "").replaceAll("_", " ");
const short = (id) => String(id ?? "").split("/").pop();  // "dataset/ep-000123" -> "ep-000123"
const taskName = (task) => task ? words(short(task)) : "";

const state = {workbench: false, session: {}, recordings: [], injectors: [], selected: null, analysis: null, open: false,
               step: 1, page: "dashboard", tab: "chat"};
window.fgState = state;  // read by the robot viewer module
const announce = () => document.dispatchEvent(new CustomEvent("fg:analysis"));

// ---- pages and tabs -------------------------------------------------------------------------
function switchPage(page) {
  state.page = page;
  for (const name of ["dashboard", "evidence", "status"]) {
    $(`page-${name}`).hidden = name !== page;
    $(`nav-${name}`).classList.toggle("on", name === page);
  }
  if (page === "status") refreshSide();
}
function switchTab(tab) {
  state.tab = tab;
  for (const name of ["chat", "robot", "form"]) {
    $(`view-${name}`).hidden = name !== tab;
    $(`tab-${name}`).classList.toggle("on", name === tab);
  }
  if (state.page !== "dashboard") switchPage("dashboard");
  window.dispatchEvent(new Event("resize"));  // the robot view sizes itself when it becomes visible
}

// ---- agent activity -------------------------------------------------------------------------
function logActivity(kind, title, text) {
  const list = $("activity");
  const when = new Date().toLocaleTimeString([], {hour12: false});
  const item = el("li", {className: kind}, el("span", {className: "when", textContent: when}));
  if (title) item.append(el("code", {textContent: title}));
  if (text) item.append(el("span", {className: "what", textContent: text}));
  list.append(item);
  list.scrollTop = list.scrollHeight;
}
let loggedTools = 0;
function logTools(trace) {
  // the tool calls of the prompt in progress, each logged once as it appears
  if (trace.length < loggedTools) loggedTools = 0;
  for (const t of trace.slice(loggedTools)) {
    logActivity(t.ok ? "tool" : "failed", t.tool, t.ok ? (t.summary || "done") : `failed: ${t.error || ""}`);
  }
  loggedTools = trace.length;
}

// ---- task flow ------------------------------------------------------------------------------
const RAIL = ["recording", "discriminator", "orchestrator", "correction", "report"];
function renderRail(stage, trace = []) {
  // which node is running, from the server's own stage and the tool trace of the prompt
  const corrected = trace.some((t) => t.tool === "simulate_correction");
  const a = state.analysis;
  const busy = ["loading", "screening", "recording", "diagnosing"].includes(stage);
  const at = {loading: 0, screening: 1, recording: 1, screened: 2, diagnosing: corrected ? 3 : 2, diagnosed: 5}[stage]
    ?? (a ? (a.diagnosed ? 5 : 2) : (state.workbench ? -1 : 2));
  const healthy = a && a.screening && !a.screening.faulty && !a.diagnosed && stage !== "diagnosing";
  for (const li of document.querySelectorAll("#rail > li")) {
    const i = RAIL.indexOf(li.dataset.node);
    const noCorrection = li.dataset.node === "correction" && at === 5 && !corrected;
    li.classList.toggle("done", i < at && !noCorrection);
    li.classList.toggle("active", busy && i === at);
    li.classList.toggle("skipped", (Boolean(healthy) && i >= 2) || noCorrection);
  }
  const tools = $("flow-tools");
  if (trace.length < tools.children.length) tools.replaceChildren();
  for (const t of trace.slice(tools.children.length)) {
    tools.append(el("li", {className: t.ok ? "" : "failed", textContent: t.tool, title: t.ok ? t.summary : t.error}));
  }
  $("flow-goal").textContent = a ? `${short(a.episode)}${a.task ? " · " + taskName(a.task) : ""}` : "From a recording to a grounded report";
}

async function watching(promise, label) {
  // while a request runs, show the server's stage and the tool calls as they happen
  let running = true, last = null;
  $("busy-text").textContent = label;
  $("busy").hidden = false;
  scrollChat();
  const labels = {loading: "Loading the recording…", screening: "The discriminator is reading the trajectories…",
                  recording: "Replaying the recording into the diagnostic server…", diagnosing: "The orchestrator is calling its tools…"};
  const poll = async () => {
    while (running) {
      try {
        const now = await api("/api/analysis/activity");
        if (!running) break;
        renderRail(now.stage, now.stage === "diagnosing" ? now.trace : []);
        if (labels[now.stage]) $("busy-text").textContent = labels[now.stage];
        if (now.stage !== last && labels[now.stage]) logActivity("stage", null, labels[now.stage].replace("…", ""));
        last = now.stage;
        if (now.stage === "diagnosing") logTools(now.trace);
      } catch (error) { /* keep waiting for the request itself */ }
      await new Promise((resolve) => setTimeout(resolve, 250));
    }
  };
  if (state.workbench) poll();
  try { return await promise; } finally { running = false; $("busy").hidden = true; }
}

// ---- guide: what to do before anything is asked ---------------------------------------------
function renderGuide() {
  const a = state.analysis;
  const tools = state.session.tools || [];
  $("guide-tools").textContent = tools.length
    ? `The orchestrator works only through these tools of the diagnostic server: ${tools.join(", ")}. None of them moves the robot or changes a fault record.`
    : "";
  const steps = $("guide-steps");
  steps.replaceChildren();
  if (state.workbench) {
    $("guide-lead").textContent = "This assistant diagnoses recorded tasks of the G1. Follow the steps in order; each one unlocks the next.";
    const rows = [
      ["Choose a recording and what is analysed (the Change button on the left).", Boolean(a)],
      ["Read the discriminator's answer: does the recording look faulty at all?", Boolean(a && a.diagnosed)],
      ["Ask the orchestrator which fault and where, in your own words or with a suggestion below.", Boolean(a && a.diagnosed)],
      ["Open ROBOT VIEW to replay the run with the fault located on the robot, next to the corrected run.", false],
    ];
    const current = rows.findIndex(([, done]) => !done);
    rows.forEach(([text, done], i) => steps.append(el("li", {className: done ? "done" : (i === current ? "now" : ""), textContent: text})));
  } else {
    $("guide-lead").textContent = "This assistant diagnoses the robot from its live telemetry, on demand: nothing is analysed until you ask.";
    for (const text of ["Describe what you see, naming the part of the robot and when (for example: the right arm has been shaking for ten seconds).",
                        "The orchestrator chooses fault checks, runs them on the recorded telemetry and explains the findings.",
                        "Confirmed faults open a record under Evidence & records, where you accept or dismiss them."]) {
      steps.append(el("li", {textContent: text}));
    }
  }
  const ready = !state.workbench || state.open;
  $("prompt").disabled = !ready;
  $("prompt").placeholder = ready ? "Describe what you see on the robot…" : "Choose a recording first";
  $("composer-note").textContent = ready ? "" : "The orchestrator can be asked once a recording is open.";
  const box = $("suggestions");
  box.replaceChildren();
  for (const text of ["Check the whole robot: is there a fault, and where?", "Is the right arm fine?",
                      "The left hand is shaking, what is wrong?", "Are the sensor streams arriving on time?"]) {
    const chip = el("button", {type: "button", textContent: text, disabled: !ready});
    chip.addEventListener("click", () => diagnose(text));
    box.append(chip);
  }
}

// ---- setup dialog ---------------------------------------------------------------------------
function openSetup() {
  setWizard(1);
  $("setup-modal").hidden = false;
  $("close-setup").hidden = !state.open;
}
function closeSetup() { $("setup-modal").hidden = true; }
function injection() {
  const mode = document.querySelector("input[name=inject]:checked").value;
  const inject = {mode};
  if (mode === "chosen") Object.assign(inject, {type: $("inject-type").value, target: $("inject-target").value,
    onset: Number($("inject-onset").value) || 0});
  return inject;
}
function setWizard(step) {
  state.step = step;
  for (const li of document.querySelectorAll("#wizard li")) {
    const n = Number(li.dataset.step);
    li.classList.toggle("on", n === step);
    li.classList.toggle("done", n < step);
  }
  for (const pane of document.querySelectorAll(".wizard-step")) pane.hidden = Number(pane.dataset.step) !== step;
  $("setup-back").hidden = step === 1;
  $("setup-next").hidden = step === 3;
  $("setup-next").disabled = !state.selected;
  $("analyze").hidden = step !== 3;
  $("analyze").disabled = !state.selected;
  if (step === 3) {
    const r = state.recordings.find((x) => x.episode === state.selected);
    const inject = injection();
    const what = {none: "as recorded", random: "with a hidden test (a fault may or may not be injected)",
                  chosen: `with ${words(inject.type)} injected on ${inject.target} from ${inject.onset} s`}[inject.mode];
    $("setup-summary").textContent = r ? `You are about to analyse ${short(r.episode)} (${taskName(r.task) || "task not named"}, ${r.duration_s} s) ${what}.` : "";
    const tools = state.session.tools || [];
    $("setup-tools").textContent = tools.length ? `Its tools: ${tools.join(", ")}.` : "";
  }
}

function renderRecordings() {
  const task = $("task-filter").value, heldOut = $("held-out-only").checked;
  const body = $("recordings").tBodies[0];
  body.replaceChildren();
  const shown = state.recordings.filter((r) => (!task || r.task === task) && (!heldOut || r.held_out));
  for (const r of shown) {
    const radio = el("input", {type: "radio", name: "recording", checked: state.selected === r.episode});
    radio.setAttribute("aria-label", `Select ${r.episode}`);
    const row = el("tr", {}, el("td", {}, radio), el("td", {textContent: taskName(r.task) || "-"}),
      el("td", {textContent: short(r.episode), title: r.episode}), el("td", {textContent: `${r.duration_s} s`}),
      el("td", {textContent: r.held_out ? "held out" : "training"}));
    row.classList.toggle("selected", state.selected === r.episode);
    row.title = r.instruction || "";
    row.addEventListener("click", () => { state.selected = r.episode; $("setup-next").disabled = false; renderRecordings(); });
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
  type.replaceChildren(...state.injectors.map((i) => el("option", {value: i.name, textContent: words(i.name)})));
  renderTargets();
}
function renderTargets() {
  const injector = state.injectors.find((i) => i.name === $("inject-type").value);
  $("inject-target").replaceChildren(...(injector ? injector.targets : []).map((t) => el("option", {value: t, textContent: t})));
  $("inject-help").textContent = injector ? injector.description : "";
}

async function analyze() {
  const inject = injection();
  $("analyze").disabled = true;
  closeSetup();
  switchTab("chat");
  $("answers").replaceChildren();
  $("screen-card").hidden = true;
  $("flow-tools").replaceChildren();
  loggedTools = 0;
  state.analysis = null;
  renderRail("loading");
  logActivity("stage", null, `Analysis of ${short(state.selected)} requested`);
  try {
    state.analysis = await watching(api("/api/analysis", {episode: state.selected, inject}), "Loading the recording…");
    state.open = true;
    $("evidence").hidden = true; $("evidence-empty").hidden = false;
    const s = state.analysis.screening;
    logActivity(s && s.faulty ? "failed" : "ok", "discriminator", s
      ? `${s.faulty ? "FAULTY" : "healthy"}: score ${s.score.toFixed(3)} against threshold ${s.threshold.toFixed(3)}`
      : "not trained: the recording is passed on unscreened");
    renderAnalysis();
    announce();
    await loadForm();
    await refreshSide();
    if (s && s.faulty) await diagnose();
  } catch (error) {
    note(error.message);
    logActivity("failed", null, error.message);
    renderRail(null);
  } finally {
    $("analyze").disabled = !state.selected;
  }
}

// ---- chat -----------------------------------------------------------------------------------
function scrollChat() {
  const box = $("chat-history");
  requestAnimationFrame(() => { box.scrollTop = box.scrollHeight; });
}
function note(text) {
  $("answers").append(el("div", {className: "bubble note", textContent: text}));
  scrollChat();
}

function renderAnalysis() {
  const a = state.analysis;
  $("screen-card").hidden = !a;
  renderGuide();
  renderSidebar();
  if (!a) return;
  $("recording-title").textContent = `${short(a.episode)} · ${taskName(a.task) || "task not named"} · ${a.duration_s} s` +
    (a.instruction ? ` · "${a.instruction}"` : "");
  const box = $("screening");
  box.replaceChildren();
  const s = a.screening;
  if (!s) {
    box.append(el("p", {className: "faint", textContent:
      "The discriminator is not trained yet (run: fg train). You can still ask the orchestrator."}));
  } else {
    const span = Math.max(s.threshold * 1.5, s.score, 1e-9);
    const meter = el("div", {className: "meter"});
    const fill = el("i", {style: "width:0"});
    meter.append(fill, el("u", {style: `left:${100 * s.threshold / span}%`}));
    requestAnimationFrame(() => requestAnimationFrame(() => { fill.style.width = `${Math.min(100, 100 * s.score / span)}%`; }));
    meter.setAttribute("role", "img");
    meter.setAttribute("aria-label", `score ${s.score} against threshold ${s.threshold.toFixed(3)}`);
    box.append(el("div", {className: "screen"},
      el("span", {className: `big ${s.faulty ? "faulty" : "clean"}`, textContent: s.faulty ? "Faulty" : "Healthy"}),
      meter, el("span", {className: "faint mono", textContent:
        `score ${s.score.toFixed(3)} · threshold ${s.threshold.toFixed(3)} · ${s.windows} windows`})));
    box.append(el("p", {className: "faint", textContent: s.faulty
      ? "The trajectories look abnormal. The discriminator does not say what or where: the orchestrator does."
      : "The trajectories look like those of fault-free recordings. Nothing is sent to the orchestrator unless you ask."}));
  }
  $("diagnose").textContent = a.diagnosed ? "Ask the orchestrator again" : (s && !s.faulty ? "Diagnose anyway" : "Ask the orchestrator");
  $("reveal").hidden = a.inject_mode !== "random" || a.truth !== null;
  const truth = $("truth");
  truth.hidden = a.truth === null;
  if (a.truth !== null) {
    truth.textContent = a.truth.length
      ? "Injected: " + a.truth.map((t) => `${words(t.injector)} on ${t.component} from ${t.t0.toFixed(1)} s`).join("; ")
      : "Nothing was injected: this is the recording as it was made.";
  }
  renderRail(a.diagnosed ? "diagnosed" : "screened", a.answer && a.answer.report ? a.answer.report.tool_trace : []);
}

function renderSidebar() {
  const a = state.analysis, session = state.session;
  $("header-context").textContent = state.workbench ? (a ? short(a.episode) : "select a recording") : `live source: ${session.source || "robot"}`;
  $("side-rec-name").textContent = a ? short(a.episode) : "not selected";
  $("side-rec-name").title = a ? a.episode : "";
  $("side-rec-task").textContent = `task: ${a && a.task ? taskName(a.task) : "—"}`;
  const tag = (id, text, cls) => { const t = $(id); t.hidden = !text; t.textContent = text || ""; t.className = `tag ${cls || ""}`; };
  const s = a && a.screening;
  tag("badge-screen", s ? (s.faulty ? "FAULTY" : "HEALTHY") : "", s && s.faulty ? "bad" : "ok");
  const recording = a && state.recordings.find((r) => r.episode === a.episode);
  tag("badge-set", recording ? (recording.held_out ? "HELD OUT" : "TRAINING SET") : "", recording && !recording.held_out ? "warn" : "");
  tag("badge-planner", session.planner ? `PLANNER: ${words(session.planner).toUpperCase()}` : "", "");
  const line = (cls, label, value) => el("div", {}, el("i", {className: cls}), el("b", {textContent: label}), ` ${value}`);
  const rows = [];
  if (state.workbench) {
    rows.push(line(session.discriminator ? (s ? (s.faulty ? "bad" : "ok") : "") : "warn", "discriminator",
      session.discriminator ? (s ? (s.faulty ? "faulty" : "healthy") : words(session.discriminator)) : "not trained"));
  }
  rows.push(line(a && a.diagnosed ? "ok" : "", "orchestrator", a && a.diagnosed ? "answered" : (session.planner ? words(session.planner) : "idle")));
  const report = a && a.answer && a.answer.report;
  if (state.workbench) rows.push(line(report && (report.corrections || []).length ? "ok" : "", "correction",
    report ? ((report.corrections || []).length ? `${report.corrections.length} simulated` : "nothing to correct") : "after the diagnosis"));
  rows.push(line(session.images ? "warn" : "", "camera to model", session.images ? "on" : "off"));
  $("side-pipeline").replaceChildren(...rows);
}

async function diagnose(prompt) {
  if (state.workbench && !state.open) { openSetup(); return; }
  switchTab("chat");
  const a = state.analysis;
  const shown = prompt || (state.workbench
    ? "Something looks wrong with the robot in this recording. Check the whole robot: is there a fault, of what kind, and where?" : "");
  if (shown) $("answers").append(el("div", {className: "bubble user", textContent: shown}));
  $("prompt").value = "";
  loggedTools = 0;
  $("flow-tools").replaceChildren();
  logActivity("stage", null, "Prompt sent to the orchestrator");
  try {
    let answer;
    if (state.workbench) {
      state.analysis = await watching(api("/api/analysis/diagnose", {prompt: prompt || null}), "The orchestrator is calling its tools…");
      answer = state.analysis.answer;
      renderAnalysis();
    } else {
      renderRail("diagnosing");
      answer = await watching(api("/api/prompts", {text: prompt}), "The orchestrator is calling its tools…");
      renderRail("diagnosed", answer.report ? answer.report.tool_trace : []);
    }
    renderAnswer(answer);
    announce();
  } catch (error) {
    note(error.message);
    logActivity("failed", null, error.message);
    renderRail(a && a.diagnosed ? "diagnosed" : "screened");
  } finally {
    await refreshSide();
  }
}

// ---- the report, as a chat message ------------------------------------------------------------
function renderAnswer(answer, replay = false) {
  if (!answer) return;
  const box = $("answers");
  if (answer.kind !== "report") {
    box.append(el("div", {className: "bubble bot", textContent: answer.text}));
    if (answer.form_defaults) switchTab("form");
    logActivity("stage", null, `The orchestrator answered without a report (${answer.kind})`);
    scrollChat();
    return;
  }
  const r = answer.report, report = el("div", {className: "report"});
  if (replay && r.prompt) box.append(el("div", {className: "bubble user", textContent: r.prompt}));
  logTools(r.tool_trace);
  if (!r.verdict_block.length) report.append(el("p", {textContent: "No finding to show: nothing examined looks faulty."}));
  let order = 0;
  for (const v of r.verdict_block) {
    const what = v.fault_label ? `${v.fault_label} · ${v.component_label}` : v.component_label;
    const meta = [v.region ? words(v.region) : null,
      v.confidence != null ? `confidence ${v.confidence.toFixed(2)}` : null,
      v.other_hypotheses.length ? "also: " + v.other_hypotheses.map((h) => `${words(h.fault_type)} ${h.confidence.toFixed(2)}`).join(", ") : null,
      `coverage ${Math.round(100 * v.coverage)}%`,
      v.record_id ? `record ${v.record_id} ${v.record_state}` : null].filter(Boolean).join("  |  ");
    const open = el("button", {textContent: "Evidence", type: "button", className: "soft"});
    open.addEventListener("click", () => showEvidence(v.finding_id));
    const row = el("div", {className: "verdict"},
      el("div", {}, el("span", {className: `badge ${v.verdict}`, textContent: v.verdict})),
      el("div", {}, el("div", {className: "what", textContent: what}), el("div", {className: "meta", textContent: meta}), open));
    row.style.animationDelay = `${120 * order++}ms`;
    report.append(row);
  }
  for (const [label, text] of [["Effect", r.effect], ["Reason", r.reason], ["Summary", r.narrative]]) {
    if (text) report.append(el("p", {}, el("span", {className: "label", textContent: label}), text));
  }
  if ((r.corrections || []).length) {
    const list = el("ul");
    for (const c of r.corrections) list.append(el("li", {textContent: `${c.component_label}: ${c.method}` + (c.note ? ` (${c.note})` : "")}));
    const head = el("p", {}, el("span", {className: "label", textContent: "Corrected run"}),
      "The run rebuilt without the confirmed faults, from the analysed telemetry only. ");
    if (state.workbench) {
      const watch = el("button", {type: "button", className: "primary", textContent: "Watch in ROBOT VIEW"});
      watch.addEventListener("click", () => switchTab("robot"));
      head.append(watch);
    }
    report.append(head, list);
  }
  if ((r.visual_checks || []).length) {
    const list = el("ul");
    for (const v of r.visual_checks) list.append(el("li", {},
      el("span", {className: `visual ${v.agreement}`, textContent: words(v.agreement)}),
      ` ${v.component_label}` + (v.note ? `: ${v.note}` : "")));
    report.append(el("p", {}, el("span", {className: "label", textContent: "Camera cross-check"}),
      "What the language model saw in the camera frames. It does not change the verdicts above."), list);
  }
  if (r.evidence_refs.length) {
    const list = el("ul");
    for (const e of r.evidence_refs) {
      const item = el("li", {textContent: `${words(e.check)}: ${e.explanation} (${e.windows_above_conf} of ${e.windows} windows above the confirmation threshold) `});
      const open = el("button", {textContent: "Plot", type: "button", className: "soft"});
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
      list.append(el("li", {textContent: `${words(c.check)}: coverage ${Math.round(100 * c.coverage)}%` + (why ? ` (not evaluable - ${why})` : "")}));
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
  report.append(el("p", {className: "how", textContent:
    `Composed by ${words(r.composed_by)}; ${how}` +
    (answer.machine_time_s != null ? `; machine time ${answer.machine_time_s.toFixed(2)} s` : "") + "."}));
  box.append(el("div", {className: "bubble bot wide-bubble"}, report));
  const confirmed = r.verdict_block.filter((v) => v.verdict === "CONFIRMED").length;
  if (!replay) logActivity(confirmed ? "failed" : "ok", "report",
    `${confirmed} confirmed, ${r.verdict_block.length - confirmed} other findings shown; ${how}`);
  scrollChat();
}

// ---- evidence, records, status ------------------------------------------------------------------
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
  switchPage("evidence");
  const f = data.finding;
  $("evidence").hidden = false;
  $("evidence-empty").hidden = true;
  $("evidence-title").textContent = `${data.component_label}: ${f.verdict} (finding ${f.finding_id})`;
  const palette = ["#2563eb", css("--accent"), css("--healthy"), css("--confirmed")];
  const shown = data.signals.slice(0, 4).map((s, i) => ({t: s.t, v: s.v, color: palette[i % palette.length], name: s.name}));
  const gaps = (data.signals[0]?.gaps || []).map((g) => ({t0: g[0], t1: g[1], color: css("--confirmed")}));
  plot($("plot-signal"), shown, {bands: gaps});
  const starts = f.fused.map((_, k) => f.t0 + k * f.hop_s + f.window_s / 2);
  plot($("plot-likelihood"), [{t: starts, v: f.fused, color: css("--ink")}], {yMin: 0, yMax: 1, lines: [
    {y: data.thresholds.theta_c, color: css("--confirmed")}, {y: data.thresholds.theta_s, color: css("--suspected")},
    {y: data.thresholds.theta_h, color: css("--healthy")}]});
  $("evidence-legend").textContent = "Top: " + (shown.map((s) => s.name).join(", ") || "no signal archived") +
    " (shaded: gaps). Bottom: fused fault likelihood per window, with the confirmation, suspicion and health thresholds.";
  const strip = $("evidence-frames");
  strip.replaceChildren();
  try {
    const {frames} = await api(`/api/frames?t0=${f.t0}&t1=${f.t1}&n=6`);
    for (const frame of frames.filter((x) => x.has_image)) {
      strip.append(el("figure", {}, el("img", {src: `/api/frames/at/${frame.source_time_s}`, alt: "camera frame", loading: "lazy"}),
        el("figcaption", {textContent: `${frame.source_time_s.toFixed(1)} s`})));
    }
    if (strip.children.length) strip.prepend(el("p", {textContent:
      "Head camera over the interval of this finding. The pictures are the recording as filmed: a fault injected into the telemetry does not appear in them."}));
  } catch (error) { /* no camera in this recording */ }
  const list = $("evidence-list");
  list.replaceChildren();
  for (const e of f.evidence) list.append(el("li", {textContent:
    `${data.labels[e.check] || e.check}: ${e.explanation} - ${e.windows_above_conf} of ${e.windows_evaluable} evaluable windows above the confirmation threshold`}));
  for (const n of f.not_evaluable) list.append(el("li", {className: "faint", textContent:
    `${words(n.check)} not evaluable in ${n.windows} windows: ` + Object.entries(n.reasons).map(([k, c]) => `${k} (${c})`).join(", ")}));
}

function connection(on, text) {
  $("conn-dot").classList.toggle("on", on);
  $("status").textContent = text;
}

async function refreshSide() {
  if (state.workbench && !state.open) { connection(true, "Ready: no recording open"); return; }
  try {
    const {records} = await api("/api/records");
    const body = $("records").tBodies[0];
    body.replaceChildren();
    for (const r of records) {
      const actions = el("td");
      if (r.state === "CONFIRMED") {
        for (const [label, decision] of [["Accept", "ACCEPT"], ["Dismiss", "DISMISS"]]) {
          const button = el("button", {textContent: label, type: "button", className: decision === "ACCEPT" ? "primary" : "soft"});
          button.addEventListener("click", async () => {
            try { await api(`/api/records/${r.record_id}/decision`, {decision}); logActivity("ok", "decision", `${r.record_id}: ${decision.toLowerCase()} by the operator`); }
            catch (error) { alert(error.message); }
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
    if (!records.length) body.append(el("tr", {}, el("td", {colSpan: 6, className: "faint", textContent: "No fault record."})));
    const side = $("side-records");
    side.replaceChildren(...records.slice(0, 6).map((r) => el("div", {title: r.fault_label},
      el("i", {className: r.state === "CONFIRMED" ? "bad" : (r.state === "ACKNOWLEDGED" ? "ok" : "")}),
      el("b", {textContent: r.component_label}), ` ${r.state.toLowerCase()}`)));
    if (!records.length) side.append(el("span", {className: "none", textContent: "none open"}));
    const status = await api("/api/status");
    connection(status.orchestrator_connected !== false, status.source_time == null ? "No telemetry yet"
      : `Source time ${status.source_time.toFixed(1)} s` + (status.orchestrator_connected === false ? " · orchestrator not connected" : ""));
    const streams = $("streams").tBodies[0];
    streams.replaceChildren(...status.streams.map((s) => el("tr", {}, el("td", {textContent: s.stream ?? s.id ?? ""}),
      el("td", {textContent: s.rate != null ? `${s.rate} Hz` : ""}), el("td", {textContent: s.committed ?? ""}),
      el("td", {textContent: s.invalid_values ?? 0}), el("td", {textContent: (s.recent_gaps || []).length}))));
    if (state.page === "status") {
      const {entries} = await api("/api/log?tail=80");
      $("log").textContent = entries.map((e) => JSON.stringify(e)).join("\n");
    }
  } catch (error) { connection(false, "Reconnecting…"); }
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
  if (document.fonts && document.fonts.load) {
    document.fonts.load('18px "Material Icons"').then((fonts) => { if (fonts.length) document.documentElement.classList.add("icons"); }).catch(() => {});
  }
  const session = await api("/api/session");
  state.session = session;
  state.workbench = Boolean(session.workbench);
  for (const node of document.querySelectorAll(".workbench-only")) node.hidden = !state.workbench;
  switchPage("dashboard");
  if (state.workbench) {
    const [recordings, injectors, current] = await Promise.all([api("/api/recordings"), api("/api/injectors"), api("/api/analysis")]);
    state.recordings = recordings.recordings; state.injectors = injectors.injectors;
    $("task-filter").append(...recordings.tasks.map((t) => el("option", {value: t, textContent: taskName(t)})));
    renderRecordings(); renderInjectors();
    if (current.analysis) {
      state.analysis = current.analysis; state.open = true; state.selected = current.analysis.episode;
      renderRecordings(); renderAnalysis(); renderAnswer(current.analysis.answer, true); announce();
    } else {
      renderAnalysis(); renderRail(null);
      openSetup();  // nothing can be asked before a recording is chosen
    }
  } else {
    state.open = true;
    renderGuide(); renderSidebar(); renderRail(null);
  }
  await loadForm();
  await refreshSide();
  if (location.hash.startsWith("#evidence=")) showEvidence(decodeURIComponent(location.hash.slice(10)));
  setInterval(refreshSide, state.workbench ? 5000 : 2000);
}

for (const link of document.querySelectorAll(".side-nav a")) {
  link.addEventListener("click", (event) => { event.preventDefault(); switchPage(link.dataset.page); });
}
for (const tab of document.querySelectorAll(".tabs button[data-tab]")) tab.addEventListener("click", () => switchTab(tab.dataset.tab));
document.addEventListener("fg:tab", (event) => switchTab(event.detail));
$("open-setup").addEventListener("click", openSetup);
$("close-setup").addEventListener("click", closeSetup);
$("open-guide").addEventListener("click", () => { switchTab("chat"); $("chat-history").scrollTop = 0; });
$("setup-next").addEventListener("click", () => setWizard(Math.min(3, state.step + 1)));
$("setup-back").addEventListener("click", () => setWizard(Math.max(1, state.step - 1)));
$("clear-activity").addEventListener("click", () => { $("activity").replaceChildren(); });
$("task-filter").addEventListener("change", renderRecordings);
$("held-out-only").addEventListener("change", renderRecordings);
$("inject-type").addEventListener("change", renderTargets);
for (const radio of document.querySelectorAll("input[name=inject]")) {
  radio.addEventListener("change", () => { $("chosen").hidden = document.querySelector("input[name=inject]:checked").value !== "chosen"; });
}
$("analyze").addEventListener("click", analyze);
$("diagnose").addEventListener("click", () => diagnose());
const reveal = async () => {
  state.analysis = await api("/api/analysis/reveal", {});
  logActivity("stage", null, "The operator revealed what was injected");
  renderAnalysis(); announce();
};
$("reveal").addEventListener("click", reveal);
document.addEventListener("fg:reveal", reveal);
document.addEventListener("keydown", (event) => { if (event.key === "Escape" && state.open) closeSetup(); });
$("prompt-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = $("prompt").value.trim();
  if (text) diagnose(text);
});
$("request-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const pick = (id) => [...$(id).selectedOptions].map((o) => o.value);
  const targets = pick("form-targets");
  switchTab("chat");
  if (!targets.length) { note("Select at least one target for a structured request."); return; }
  $("answers").append(el("div", {className: "bubble user", textContent: `Structured request: ${targets.join(", ")}`}));
  logActivity("stage", null, "Structured request sent to the diagnostic server");
  try {
    renderAnswer(await watching(api("/api/form", {targets, checks: pick("form-checks"),
      interval: {end: "prompt", offset_s: Number($("form-offset").value) || 0, duration_s: Number($("form-duration").value) || 30}}),
      "Running the checks…"));
  } catch (error) { note(error.message); } finally { refreshSide(); }
});
start().catch((error) => { connection(false, error.message); });
