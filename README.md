# FaultGuard-G1

On-demand, prompt-driven fault diagnosis for a Unitree G1 humanoid. An operator asks a
question in plain language; a language model plans which checks to run through a small set
of tools; a trusted core runs them on recorded telemetry and assembles an answer in which
every component, fault type, verdict and number comes from a finding, never from the model.

It is developed and evaluated on **real teleoperation recordings** (the
[Humanoid Everyday](https://huggingface.co/datasets/USC-PSI-Lab/humanoid-everyday) dataset),
into which labelled faults are injected by corrupting the time series each fault shows in.

## The sequence

```
 1 recording            2 discriminator          3 orchestrator + tools (MCP)        4 operator
 a task recording   ->  binary classifier of  -> which fault, and where:          -> evidence plots,
 (as it is, or with     the trajectories:        get_robot_topology,                 fault records,
 a fault injected)      faulty / healthy         list_fault_checks, run_diagnosis…   accept / dismiss
                        no cause, no location    grounded report
```

* The **discriminator** sees only the trajectories of the recording it is given. It never
  sees the clean original of that recording or what was injected, and it outputs only
  *faulty / healthy* and a score. It is a supervised binary classifier of windowed time
  series, trained on training recordings (clean, and with randomly injected faults labelled
  only yes/no) and judged on recordings held out by episode.
* Only flagged recordings reach the **orchestrator**, which finds the kind of fault and the
  component through the tool server, exactly as it would on a live robot.

## Quick start

```bash
python -m pip install -e ".[dev,datasets]"        # add ,llm for the Claude planner
export FG_DATA_DIR=./data                         # default: the per-user data directory of the OS

fg episodes fetch --limit 36 --min-s 20           # real G1 recordings (low-dimensional columns only)
fg train                                          # calibration + models, on the training split
fg workbench --planner rule_based                 # http://127.0.0.1:8080 : the four steps above
```

Without any dataset: `fg episodes synth synthetic/ep-0` (repeat with other names and
`--seed`), then `fg train` and `fg workbench` as above.

Other commands:

| Command | What it does |
|---|---|
| `fg analyze <recording> [--inject TYPE@TARGET]` | one recording through discriminator and orchestrator, in the terminal |
| `fg episodes list / screen` | imported recordings and their split; the discriminator alone |
| `fg campaign run examples/campaign.yaml` | many cases, scored; writes `report.json`, `metrics.csv`, `summary.html` |
| `fg campaign report <dir>` | metrics of a finished campaign |
| `fg serve [--episode R] [--with-orchestrator]` | the Diagnostic Server on a live source (`sim`, `replay`, `g1`) |
| `fg orchestrator [--model M] [--planner P]` | the agent host, as a separate process |
| `fg ask "…"`, `fg request req.json` | a prompt / a structured request to the running server |
| `fg checks list`, `fg tools list`, `fg plugins list` | the catalogues |

The language-model planner uses Claude through the official SDK (`pip install -e ".[llm]"`,
then `ant auth login` or `ANTHROPIC_API_KEY`); `orchestrator.llm.provider: openai_compatible`
is there for other or local models. With `--planner rule_based` no model is needed, and
when the model is unavailable the system falls back to it by itself.

## Architecture

Two processes with one trust boundary between them:

* **Diagnostic Server** (`fg.server`, the trusted core): recorder, diagnostic stage (checks
  → fusion → window state machine → classification → findings), findings store, fault
  records, report assembler with grounding validation, tool server, UI gateway.
* **Orchestrator** (`fg.orchestrator`, the agent host): planner (language model or rules),
  action guard, time resolver. It reaches the server only through an MCP session with a
  role allowlist and through the narrow conversation interface; it holds no findings, takes
  no decisions and cannot command the robot.

```
fg.schemas   contracts that cross the boundary (requests, findings, drafts, reports)
fg.core      plugin registry, platform (operating system), telemetry, snapshots, topology, config
fg.server    recorder/ sources/ stage/ (checks/) repository/ records/ reports/ tools/ gateway/
fg.orchestrator   planner, providers/, guard, time resolver, MCP client
fg.harness   datasets, fault injection, discriminator, training, pipeline, campaigns, workbench
fg.cli       the fg command
```

The layering is enforced (`lint-imports`): the server and the orchestrator never import
each other or the harness; check plugins depend only on the shared kernel.

## Results on real recordings

Measured with `fg train` followed by `fg campaign run` on the 36 downloaded
Humanoid Everyday recordings: 26 used for training, 10 held out. The campaign
draws 60 cases from the held-out recordings (45 with one injected fault, 15
untouched), screens each with the discriminator and runs the orchestrator
(rule-based planner) only on the flagged ones.

| Step | Measure | Value |
|---|---|---|
| Discriminator | faulty recordings flagged | 38 of 45 (0.84) |
| Discriminator | healthy recordings flagged | 0 of 15 |
| Diagnostic stage | injected fault detected on the right component | 34 of 45 (0.76) |
| Diagnostic stage | fault type right, when detected | 0.94 |
| Diagnostic stage | faults confirmed where none was injected | 0 |
| Orchestrator | answers naming the right fault and place | 28 of 38 (0.74) |
| Whole sequence | cases handled correctly | 43 of 60 (0.72) |
| Orchestrator | median machine time per answer | 0.67 s |

Detected / injected per fault type: stream gap 4/4, stream latency 5/5,
timestamp anomaly 4/4, tactile dropout 4/4, encoder noise 3/3, frozen encoder
2/2, range violation 2/2, spikes 2/2, encoder offset 2/4, IMU inconsistency
2/4, stuck joint 2/4, oscillation 1/2, sluggish tracking 1/5.

Known limits:

- Sluggish tracking is mostly missed: in this teleoperation data the commands
  already lead the measurements by 0.1-0.5 s, so a slow joint looks normal.
- A stuck joint is only seen while the command moves by at least 0.3 rad, and
  on fingers it stays a suspicion, because grasped objects block fingers in
  fault-free recordings too.
- Encoder offset is only judged while the joint is settled; the IMU tolerance
  is loose.
- The numbers come from 36 recordings and injected faults, not from faults that
  happened on a robot. The sample is small; a different case draw moved
  discriminator recall between 0.81 and 0.90.
- The tactile column mapping is an assumption, camera frames are not imported,
  and the live G1 adapter and the Claude language-model planner have not been
  run (no robot, no API key in this setup).

## Extending

See [docs/extending.md](docs/extending.md). In short: a new kind of fault is one check
class and one configuration line (not a new tool: the model discovers it through
`list_fault_checks`); to test it, one injector class. A new tool, telemetry source, dataset,
discriminator, model provider, planner or operating system is likewise one class.

## Tests

```bash
python -m pytest        # offline, on synthetic recordings; about a minute
lint-imports            # architecture contracts
```

CI runs both on Linux, macOS and Windows.
