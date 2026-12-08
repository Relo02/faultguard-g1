---
title: Architecture
nav_order: 2
---

# Architecture
{: .no_toc }

1. TOC
{:toc}

---

## Two processes, one trust boundary

```mermaid
flowchart LR
    Op(["Operator"])
    Robot(["Telemetry<br/>(live or replayed)"])
    subgraph S["Diagnostic Server: fg.server (trusted)"]
        direction TB
        Rec["Recorder"] --> Stage["Diagnostic stage"] --> Find[("Findings")]
        Find --> Records[("Fault records")]
        Find --> Rep["Report assembler"]
        TS["Tool server"]
        GW["UI gateway"]
    end
    subgraph O["Orchestrator: fg.orchestrator"]
        Plan["Planner<br/>(language model or rules)"]
    end
    Robot --> Rec
    Op <--> GW
    GW <-->|"prompt / draft"| Plan
    Plan <-->|"MCP tool calls"| TS
    TS --> Stage
```

* The **Diagnostic Server** records telemetry, runs the checks, stores findings and fault
  records, and assembles the final report. Every fact the operator reads comes from here.
* The **Orchestrator** only decides *what to look at*, through the [tools](tools.md)
  its role allows. It holds no findings, decides no verdict and cannot command the robot.

A language model can misread a question or invent a fault. The split keeps it to choosing
checks and wording; verdicts come from deterministic code, and the server rejects any draft
that states something no finding supports. The two packages never import each other
(enforced by `lint-imports`); their contracts are in `fg.schemas`.

## Topology

`src/fg/config/g1_topology.yaml` describes the robot as regions and components:

| Region | Components |
|---|---|
| `left_arm`, `right_arm` | 7 joints each |
| `left_hand`, `right_hand` | 7 finger joints each, one pressure sensor with 9 pads |
| `legs` | 12 joints |
| `waist` | 3 joints, the IMU |

Each data stream (`left_arm_state`, `left_arm_cmd`, `imu`, `camera` …, mostly 30 Hz) is
also a component, of class `stream`. A joint knows the stream and channel of its angle and,
if *commanded*, of its command. Targets are written `joint:left_elbow`, `sensor:imu`,
`stream:imu` or `region:left_arm`.

## Telemetry and windows

The **recorder** keeps the last 600 s of every stream. Each sample has a **source time**
(stamped by the robot) and a **receive time** (arrival); their difference is the latency,
and receive times going backwards mean out-of-order delivery.

An analysis cuts an interval into overlapping **windows** of 1.0 s every 0.5 s
(`stage.window_s`, `stage.hop_s`), about 30 samples per stream at 30 Hz. Checks and the
[discriminator](discriminator.md) both work per window.

```mermaid
gantt
    title Windows of 1.0 s, one every 0.5 s
    dateFormat ss.SSS
    axisFormat %S.%L s
    section windows
    w0 :w0, 00.000, 1s
    w1 :w1, 00.500, 1s
    w2 :w2, 01.000, 1s
    w3 :w3, 01.500, 1s
```

## The diagnostic stage

The stage turns a request (targets, interval, checks) into one **finding** per component.
It is a pure function: same request, snapshot and configuration give the same findings,
whose ids are hashes of those inputs.

```mermaid
flowchart LR
    Req["Request"] --> V{"Validator"}
    V -- invalid --> Rej(["Rejection"])
    V -- valid --> Snap["Snapshot → windows"] --> C["Checks<br/>likelihood per window"]
    C --> F["Fusion"] --> SM["State machine<br/>verdict"]
    C --> Cl["Classification<br/>which fault"]
    C --> Lo["Localization<br/>which part"]
    SM & Cl & Lo --> Fd[("Finding")]
```

**Validator.** Rejects unknown targets or checks, and intervals longer than 300 s, shorter
than a window, or outside the retained data. Drops checks that fit no target (with a note).
Enforces the budget of 3 requests per prompt. Adds the *implicit* checks `stream_gap`,
`stream_latency` and `timestamp_anomaly` on every stream the targets depend on. A request
with no checks runs the *screening* set (every joint and sensor check).

**Checks.** A check looks for one fault in one component in one window and returns a
likelihood in [0, 1], or *not evaluable* (e.g. a stuck joint cannot show while the command
is still).

| Layer | Check | Looks for |
|---|---|---|
| sensor | `encoder_noise` | angle roughness above its calibrated level |
| sensor | `encoder_offset` | constant angle–command difference while settled |
| sensor | `frozen_encoder` | bit-identical angles while command or body move |
| sensor | `imu_inconsistency` | accelerometer magnitude at rest far from gravity |
| sensor | `tactile_dropout` | a normally live pressure pad reading zero |
| joint | `stuck_joint` | command moves, joint does not |
| joint | `sluggish_tracking` | joint covers only part of the commanded motion |
| joint | `oscillation` | vibration, told from sensor noise by a trained shape model |
| joint | `range_violation` | angle beyond the joint's limits |
| joint | `unclassified_anomaly` | an Isolation Forest per region flags the window |
| communication | `stream_gap` | missing samples |
| communication | `stream_latency` | latency above its calibrated level |
| communication | `timestamp_anomaly` | out-of-order or future-stamped samples |

Thresholds are mostly learned: each check declares reference levels (e.g. "99th percentile
of this joint's roughness") that `fg train` measures on healthy recordings.

**Fusion.** The likelihoods `f` of a component's checks become one score per window with a
noisy-OR, `e = 1 − Π(1 − w·f)` (`w` = 1.0, or 0.8 for `unclassified_anomaly`). Any check can
raise the score; none can lower it.

**State machine.** One bad window is not a fault; the verdict requires persistence:

```mermaid
stateDiagram-v2
    direction LR
    [*] --> HEALTHY
    HEALTHY --> SUSPECTED: e at or above 0.50
    SUSPECTED --> CONFIRMED: 4 windows in a row at or above 0.70
    SUSPECTED --> HEALTHY: 4 windows in a row below 0.30
    CONFIRMED --> CONFIRMED: latched to the end
```

Non-evaluable windows neither advance nor reset the counters. If under 50% of windows are
evaluable (20% for pressure sensors), the verdict is **INCONCLUSIVE**.

**Classification.** Each check votes for its fault type with its likelihood, averaged over
the windows that looked faulty (`signature` strategy). Indistinguishable types (frozen
encoder / stuck joint) share confidence; the generic `unclassified_anomaly` yields to any
specific type. Every hypothesis above 0.30 is kept. The alternative `forest` strategy maps
the vector of likelihoods to a fault type with a trained Random Forest.

**Localization.** When a stream has a communication fault, the evidence of the joints and
sensors behind it is masked in those windows and attributed to the stream, so a dropped
connection is one stream fault, not twelve broken joints.

## Fault records

A CONFIRMED finding opens a record, stored in SQLite across sessions:

```mermaid
stateDiagram-v2
    direction LR
    [*] --> CONFIRMED
    CONFIRMED --> ACKNOWLEDGED: operator accepts
    CONFIRMED --> DISMISSED: operator dismisses
    ACKNOWLEDGED --> CLEARED: healthy for 30 s after acceptance
```

A record is never cleared before a person has seen it: a CONFIRMED record whose component
later looks healthy is only marked *not reproduced*.

## Planners

* **Language model** (`orchestrator.planner: llm`, Claude by default): reads topology and
  catalogue through tools, calls `run_diagnosis` up to 3 times, reads the findings, drafts
  the report.
* **Rule-based** (`rule_based`, no model): body-part names become targets; keywords become
  checks through the `orchestrator.symptoms` map (e.g. "shak" → `encoder_noise`,
  `oscillation`); otherwise the screening checks run. The report comes from templates.

If the model is unavailable or exceeds `timeout_s` (20 s), the rule-based planner takes
over. A **time resolver** turns "two minutes ago" into an interval relative to the prompt.

## Report grounding

Before the operator sees a draft, the server checks that every component, fault type,
verdict and number matches a finding of the prompt, and that no foreign fault vocabulary
("motor failure", "overheating") appears. A failing draft gets one revision; after that the
server writes the report from templates.

## Packages

```
fg.schemas        contracts across the boundary (requests, findings, drafts, reports)
fg.core           plugins, telemetry, snapshots, topology, configuration, check base classes
fg.server         recorder, sources, stage, repository, records, reports, tools, gateway, correction
fg.orchestrator   planners, model providers, action guard, time resolver, MCP client
fg.harness        datasets, fault injection, discriminator, training, campaigns, workbench
fg.cli            the fg command
```
