---
title: Tools
nav_order: 4
---

# Tools
{: .no_toc }

The orchestrator learns everything about the robot by calling **tools** on the Diagnostic
Server. Code: `src/fg/server/tools/` (`base.py` interface, `server.py` call handling,
`policy.py` roles/budget/trace, `builtin.py` the tools, `mcp_binding.py` transport); inputs
in `src/fg/schemas/tools.py`.

1. TOC
{:toc}

---

## Principles

* **Read-only.** No tool writes findings, records or configuration; `run_diagnosis` creates
  findings only through the diagnostic stage.
* **Data, not instructions.** Results are structured fields; text in them is never an
  instruction to the model.
* **Errors are results** (`{"ok": false, "error": …}`); a failing tool never ends the session.
* **Times relative to the prompt.** The model never handles absolute times.
* **Everything traced.** Each call is logged and listed in the report's tool trace.

## How a call is handled

The orchestrator connects over **MCP** (streamable HTTP, localhost), one endpoint per
**role**: `/mcp/orchestrator` for the planner, `/mcp/harness` for evaluation. The role comes
from the endpoint, never from the client. Each call carries a `prompt_token` tying it to
one operator question.

```mermaid
sequenceDiagram
    participant P as Planner
    participant T as ToolServer
    participant X as Tool
    participant S as Stage and stores
    P->>T: tool name, arguments, prompt_token
    T->>T: 1. allowed for this role?
    T->>T: 2. arguments valid?
    T->>X: 3. run
    X->>S: read data or run checks
    S-->>X: data
    X-->>T: data fields
    T->>T: 4. trace and log
    T-->>P: ok, data, error
```

1. **Authorise** against the role's allowlist (`tools.allow`); otherwise
   `tool 'x' is not available to role …`.
2. **Validate** against the tool's Pydantic input model; otherwise
   `invalid arguments: <field>: <problem>`, and nothing runs.
3. **Run.** A `ToolError` becomes its message; any other exception becomes
   `tool failed: <type>`.
4. **Trace**: tool, arguments, ok, a one-line summary and produced finding ids.

| Tool | `orchestrator` | `harness` |
|---|:-:|:-:|
| `get_robot_topology`, `list_fault_checks`, `run_diagnosis`, `get_finding`, `simulate_correction` | ✓ | ✓ |
| `get_fault_records`, `get_recording_status`, `get_recent_frames` | ✓ | |

A typical question:

```mermaid
sequenceDiagram
    participant Op as Operator
    participant P as Planner
    participant T as Tools
    Op->>P: the left arm is shaking, what is wrong?
    P->>T: get_robot_topology, list_fault_checks, get_fault_records
    T-->>P: ids, check catalogue, open records
    P->>T: run_diagnosis on region:left_arm with encoder_noise, oscillation
    T-->>P: one finding per joint
    opt evidence did not last
        P->>T: run_diagnosis on the suspects, further back, all checks
        T-->>P: new findings
    end
    P-->>Op: draft report, checked by the server
```

## The tools

### `get_robot_topology`

Regions and components: id, class, label, aliases, streams, whether commanded. The planner
uses ids as targets and labels/aliases to match the operator's words.

* **Input:** `region` (optional; `left_arm` or `region:left_arm`).
* **Error:** unknown region (the known ones are listed).

### `list_fault_checks`

The check catalogue, generated from the check classes, so new checks appear without
changing any tool. This is how the model discovers what can be diagnosed.

* **Input:** `component_class` (optional, e.g. `arm_joint`, `pressure`, `stream`).
* **Returns:** `checks` (id, fault type, method, layer, inputs, classes, description,
  typical effect), `screening_checks` (run when a request names none),
  `default_interval_s` (60), `max_interval_s` (300).

### `get_fault_records`

Fault records, read-only (lifecycle in [Architecture](architecture.md#fault-records)). Used
for follow-up questions: a follow-up must re-run the check of every open record of its
targets.

* **Input:** `component`, `state` (`CONFIRMED`, `ACKNOWLEDGED`, `CLEARED`, `DISMISSED`),
  both optional.
* **Returns:** `records` with component, fault type, state, times, finding ids.

### `get_recording_status`

What the recorder holds: per stream, the retained interval, gaps and invalid values. Within
a prompt, each stream also gets `retained_before_prompt_s`. No input.

### `get_recent_frames`

Camera frames with timestamps.

* **Input:** `n` (1–8, default 2); `interval` (optional: `n` frames spread over it instead
  of the latest; from `orchestrator` it must end relative to the prompt).
* **Returns** per frame: `source_time_s`, `age_s`, `before_prompt_s`, `has_image`, and the
  image (`media_type`, `image_base64`) only if allowed.

Images are **off by default** (`tools.allow_images: false`), because they would be sent to
the model provider; enable with `fg workbench --images`. With images, the model may add a
*camera cross-check* to its report, shown next to the verdicts and never changing them.

### `run_diagnosis`

Runs checks on targets over an interval through the [diagnostic
stage](architecture.md#the-diagnostic-stage).

* **Input:** `targets` (ids or `region:<name>`, at least one); `interval` (default: the last
  60 s); `checks` (empty = screening checks).

The interval ends `offset_s` before the prompt and lasts `duration_s`;
`{"end": "prompt", "offset_s": 120, "duration_s": 60}` is the minute that ended two minutes
before the question. Only `harness` may give an absolute `end`.

```mermaid
flowchart LR
    A{"Open prompt token?"} -- no --> R1(["rejected"])
    A -- yes --> V{"Valid request?<br/>targets, checks, interval,<br/>budget of 3"}
    V -- no --> R2(["rejected with reason"])
    V -- yes --> S["Stage: snapshot, checks,<br/>fusion, verdicts"] --> F[("Findings stored<br/>under the prompt")]
```

**Returns** (rejection: `{"rejected": true, "reason": …, "detail": …}`):

```json
{
  "rejected": false,
  "run_id": "run-3f9a1c0b2e",
  "t0": 1712.4, "t1": 1772.4,
  "checks": ["encoder_noise", "oscillation", "stream_gap", "stream_latency", "timestamp_anomaly"],
  "verdict_counts": {"CONFIRMED": 1, "HEALTHY": 6},
  "findings": [
    {"finding_id": "fd-81c2d4e7aa", "component": "joint:left_elbow", "region": "left_arm",
     "verdict": "CONFIRMED", "coverage": 1.0,
     "hypotheses": [{"fault_type": "oscillation", "confidence": 0.91, "rank": 1}], "notes": []}
  ],
  "notes": [],
  "interval": {"before_prompt_from_s": 60.0, "before_prompt_to_s": 0.0, "retained_before_prompt_s": 412.3},
  "requests_left": 2
}
```

(Illustrative values.) `retained_before_prompt_s` tells the model how far back data exists;
`requests_left` is the remaining budget (`harness` has none).

### `get_finding`

One finding in full: verdict, hypotheses, and per check its result, its explanation in
words (e.g. "settled difference between measured and commanded angle +0.2140 rad (usual
+0.0030 rad, tolerance 0.0200 rad)") and the sample ranges used, plus the checks that were
not evaluable and why. The model quotes these explanations.

* **Input:** `finding_id`; `include_series` (default false: add the fused score per window).

### `simulate_correction`

After the diagnosis, rebuilds the motion the robot would have shown without the diagnosed
faults, from the recorded telemetry alone, for replay next to the analysed run.

* **Input:** `finding_ids` (empty = every CONFIRMED finding of the prompt; a suspicion is
  not enough to change a joint's motion).
* **Returns** per finding: what changed, by how much, and whether the motion changes.

Each fault type has a repair plugin (`src/fg/server/correction/`):

| Fault type | Repair |
|---|---|
| `encoder_noise`, `oscillation` | zero-phase low-pass: removes the fast part, keeps the intended motion |
| `unclassified_anomaly` | isolated jumps replaced by the local median |
| `encoder_offset` | shift estimated against the command and removed |
| `frozen_encoder`, `stuck_joint`, `sluggish_tracking` | motion rebuilt from the command with the joint's pre-fault lag and offset |
| `range_violation` | readings beyond the limits replaced |
| sensor and stream faults | motion unchanged |

## Adding a tool

One class with `@plugin("tool", name)`, a `name`, a `description` (shown to the model), an
`input_model` (published as JSON Schema) and an async `run` returning data fields, then add
its name to `tools.allow.<role>`. A new **kind of fault** is not a tool but a check: it
appears in `list_fault_checks` and runs through `run_diagnosis` automatically. See
[Extending](extending.md).
