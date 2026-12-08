---
title: Home
nav_order: 1
---

# FaultGuard-G1

FaultGuard-G1 finds faults in a Unitree G1 humanoid from its recorded telemetry. An
operator asks a question in plain language ("the left arm is shaking, what is wrong?"). A
planner, either a language model or a set of rules, decides which checks to run through a
small set of tools. A trusted core runs those checks on the telemetry and writes the answer.
In that answer, every component, fault type, verdict and number comes from a check result,
never from the language model.

The system is developed and evaluated on real teleoperation recordings from the
[Humanoid Everyday](https://huggingface.co/datasets/USC-PSI-Lab/humanoid-everyday) dataset.
Faults are added to copies of those recordings by corrupting the signals each fault would
affect, so every test case has a known correct answer.

## The four steps of an analysis

```mermaid
flowchart LR
    R["1. Recording<br/>a task recording, as it is<br/>or with a fault injected"]
    D{"2. Discriminator<br/>is anything wrong at all?"}
    O["3. Orchestrator + tools<br/>which fault, and where?<br/>get_robot_topology, list_fault_checks,<br/>run_diagnosis, get_finding ..."]
    P["4. Operator<br/>evidence plots, fault records,<br/>accept / dismiss"]
    H(["healthy: no further analysis"])
    R --> D
    D -- faulty --> O --> P
    D -- healthy --> H
```

1. **Recording.** A recording of a task: joint angles and commands, hand pressure pads,
   IMU, odometry and camera frames, as time series.
2. **Discriminator.** A machine-learning model that answers one question: does this
   recording look faulty? It returns *faulty* or *healthy* and a score. It does not say
   what is wrong or where.
3. **Orchestrator and tools.** Only recordings flagged as faulty go on. The orchestrator
   calls tools on the Diagnostic Server to find the kind of fault and the component, and
   drafts a report.
4. **Operator.** The operator sees the report, the evidence plots and the fault records,
   and accepts or dismisses each fault.

## What these pages cover

| Page | What it explains |
|---|---|
| [Architecture](architecture.md) | The parts of the system and how a question becomes an answer, from scratch. |
| [The discriminator](discriminator.md) | What the discriminator model is, what it looks at, and how `fg train` trains it, step by step. |
| [Tools](tools.md) | Every tool the orchestrator can call: inputs, outputs, rules and limits. |
| [Extending](extending.md) | How to add a check, an injector, a tool, a discriminator or another plugin. |

## Quick start

```bash
python -m pip install -e ".[dev,datasets]"     # add ,llm for the Claude planner
export FG_DATA_DIR=./data

fg episodes fetch --limit 36 --min-s 20        # real G1 recordings
fg train                                       # calibration and all models, on the training split
fg workbench --planner rule_based              # http://127.0.0.1:8080
```

Without the dataset, `fg episodes synth synthetic/ep-0` writes a synthetic recording.
Repeat it with other names and `--seed` values, then run `fg train` and `fg workbench`.
