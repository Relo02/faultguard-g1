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
 1 recording          2 discriminator        3 orchestrator + tools (MCP)     4 robot viewer         5 operator
 a task recording ->  binary classifier  ->  which fault, and where:       -> the run replayed in -> evidence plots,
 (as it is, or with   of the trajectories:   get_robot_topology,              3D: analysed, with     fault records,
 a fault injected)    faulty / healthy       list_fault_checks,               the fault located,     accept / dismiss
                      no cause, no place     run_diagnosis…, then             next to the corrected
                                             simulate_correction              run
```

* The **discriminator** sees only the trajectories of the recording it is given. It never
  sees the clean original of that recording or what was injected, and it outputs only
  *faulty / healthy* and a score. It is a supervised binary classifier of windowed time
  series, trained on training recordings (clean, and with randomly injected faults labelled
  only yes/no) and judged on recordings held out by episode.
* Only flagged recordings reach the **orchestrator**, which finds the kind of fault and the
  component through the tool server, exactly as it would on a live robot.
* Once a fault is confirmed, the orchestrator calls **`simulate_correction`**: the run is
  rebuilt without that fault from the analysed telemetry alone (the joint's command, its own
  behaviour before the fault, its calibration). It never sees the original recording, so how
  close the corrected run comes to the original is a result, not an input.

## Quick start

```bash
python -m pip install -e ".[dev,datasets,sim]"    # sim: physics of the robot viewer; add ,llm for the Claude planner
export FG_DATA_DIR=./data                         # default: the per-user data directory of the OS

fg episodes fetch --limit 36 --min-s 20           # real G1 recordings (low-dimensional columns only)
fg train                                          # calibration + models, on the training split
fg assets fetch                                   # robot model (viewer and physics), 3D library, icon font (about 30 MB, once)
fg episodes fetch --existing --frames             # camera video (and the base pose, for the physics) of the imported recordings
fg workbench --planner rule_based                 # http://127.0.0.1:8080 : setup dialog, then the dashboard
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

### The interface

The page opens on a setup dialog: choose a recording, choose what is analysed (as recorded,
a hidden test, or a fault you inject), and read what will happen. Nothing reaches the
orchestrator before that. The dashboard then shows, side by side:

- **AGENT ACTIVITY**: the stages and every tool call of the orchestrator, as they happen;
- **TASK FLOW**: recording, discriminator, orchestrator (with its tool calls), corrected run, report;
- **CHAT**: a guide of the next step, the discriminator's answer, your prompts and the grounded reports;
- **ROBOT VIEW** and **STRUCTURED REQUEST** as further tabs; evidence plots, fault records and
  stream status are on their own pages in the sidebar.

### One run, as the interface shows it

Recording `ep-007080` (held out from training: the robot walks to a desk and drags a file
tray out), with a **stuck joint injected on the right elbow from 4 s**, rule-based planner.
The screenshots are of that run; the numbers are what the page displayed.

**1. Setup dialog.** Nothing reaches the orchestrator before its three steps are done.

![Setup dialog: choosing the recording](docs/images/ui-setup.png)

**2. Dashboard after the diagnosis.** The discriminator's verdict is in the header, every tool
call in AGENT ACTIVITY and TASK FLOW, and the grounded report in the chat.

![Dashboard with the orchestrator's report](docs/images/ui-dashboard.png)

| Stage | Outcome shown |
|---|---|
| Discriminator | **Faulty**: score 0.999 against a threshold of 0.977, over 47 windows |
| Orchestrator | 5 tool calls (`get_robot_topology`, `list_fault_checks`, `get_fault_records`, `run_diagnosis`, `simulate_correction`), 0.82 s of machine time |
| Diagnosis | **right elbow joint: CONFIRMED, stuck joint**, confidence 0.94; 58 components healthy |
| False lead | right wrist yaw joint: SUSPECTED stuck joint, confidence 0.46. Nothing was injected there; it stays a suspicion and is not corrected |
| Fault record | one record opened for the right elbow, waiting for the operator to accept or dismiss it |

**3. Evidence.** One click on a finding: the measured angle against the command, the fault
likelihood per window against the three thresholds, the camera frames of the interval and
what each check measured. The elbow was frozen from 4 s, but it only becomes detectable
when the command moves away, near 9 s: that is where the likelihood rises.

![Evidence page for the confirmed finding](docs/images/ui-evidence.png)

**4. Robot view.** The analysed run (grey, the elbow red where the fault was located), the
corrected run (blue) and, once revealed, the original recording (green), simulated with
physics, with the depth cloud and the first-person camera in step.

![Robot view at 20 s: three runs, fault heat, depth cloud, first-person camera](docs/images/ui-robot-view.png)

| What the robot view reports | Analysed (faulty) | Corrected | Original |
|---|---|---|---|
| Right elbow, distance from the commanded motion (RMS) | 1.10 rad | 0.0006 rad | |
| Right elbow, distance from the original recording (RMS) | 1.00 rad | 0.11 rad (89% of the deviation removed) | 0 |
| Joints reach their targets within (physics, RMS over all joints) | 0.050 rad | 0.020 rad | 0.020 rad |
| Motors at their torque limit (physics) | right shoulder pitch and right wrist yaw, 6% of the time each | none | none |
| Right hand, distance from the original's (physics, RMS / max) | 14.2 cm / 26.4 cm | 1.8 cm / 5.6 cm | 0 |

<img src="docs/images/ui-physics-panel.png" alt="Physics results panel of the robot view" width="380">

The correction never sees the original recording; the comparison with it appears only after
the operator reveals it. This is one recording and one fault: the numbers over the whole
campaign are under [Results on real recordings](#results-on-real-recordings).

### Robot viewer

The ROBOT VIEW tab of the workbench replays the recording on the Unitree G1 model with Dex3 hands, in
real time, in a scene you can orbit (drag), zoom (scroll) and pan (right-drag):

- **Analysed run**: the recording as analysed. The links where the orchestrator located a
  fault are coloured by the fault likelihood of the checks as the replay advances, and stay
  marked from the moment the fault was suspected (amber) or confirmed (red).
- **Corrected run**: the orchestrator's correction, next to it or overlaid on it.
- **Original recording**: the recording before any injection, once you reveal it. For each
  correction the panel then shows how much of the fault's deviation it removed.
- **Depth cloud** of the head camera, attached to the analysed robot, and below the scene
  the **first-person video** in step with the replay.

Opening the page with `#viewer=12.5` shows the viewer paused at that second.

```bash
fg episodes fetch --index 7080 --frames --depth   # depth is one 190 MB column per recording: import it where wanted
```

#### Physics

With **Physics** ticked (the default once `mujoco` is installed) the robots do not replay
angles: each run is simulated in MuJoCo, at 500 Hz, on Unitree's own model of the G1 with
Dex3 hands. The run's joint trajectory is given to a position controller per joint (the
robot's gains, `src/fg/config/physics_g1.yaml`), and gravity, link inertia, motor torque
limits, joint limits and contacts (feet on the floor, the robot with itself) decide the
motion you see. The pelvis follows the pose recorded by the robot's odometry, so the robot
walks through the scene and the view follows it.

The panel reports, per run, how closely the joints reach their targets, which motors hit
their torque limit, how often the robot touches itself, and how far apart the runs carry
the hands. On ep-007080 with the right elbow stuck from 4 s: the analysed run saturates
the right shoulder and wrist motors and its right hand ends up 14 cm (RMS) from the
original's; the corrected run saturates nothing and stays within 1.8 cm.

Limits of the simulation, stated plainly:

- **Balance is not re-simulated.** The recordings hold no leg commands: the legs were driven
  by the robot's own balance controller, which is not in the data. The pelvis is therefore
  constrained to the recorded odometry. With `base: free` in the configuration nothing holds
  it and the robot falls within seconds (there is a test for exactly that).
- The analysed run is the *telemetry* driven through physics. For a sensor fault (a frozen
  or noisy encoder) that is the motion the readings claim, not the motion the robot made.
- Collision shapes are convex approximations of the links, slightly larger than the robot:
  in fault-free recordings the right arm already "touches" the torso about a third of the time.
- Objects of the scene (the desk, the tray) are not simulated: the hands close on nothing.
- The floor's height is not in the odometry; it is set so that the lower foot stands on it.

What to keep in mind:

- Without the physics engine (`pip install -e ".[sim]"`) or with **Physics** unticked, the
  recorded angles are replayed in place: the pelvis does not move and nothing is simulated.
- The model, its meshes and three.js are downloaded into `<data>/assets` by `fg assets fetch`
  (Unitree's G1 description is BSD-3-Clause, three.js is MIT); they are not part of this
  repository.
- The dataset does not document the camera intrinsics. The layout assumes those of a
  RealSense D435, which put the floor at height 0 and desks at 0.7-0.8 m in the robot's
  frame; point colours come from the video and are approximate.
- Video and depth show the recording as filmed. A fault injected into the telemetry is in
  the analysed robot's motion, not in the pictures.

### Camera frames and the language model

```bash
fg episodes fetch --existing --frames             # add head-camera pictures (2 per second) to the imported recordings
fg workbench --images                             # let the language model see them
```

`--frames` takes the pictures from the episode videos with ffmpeg (shipped by the
`datasets` extra). They are always shown to the operator in the evidence view. They reach
the language model only with `--images` (or `tools.allow_images: true`), because that sends
pictures to the model provider.

With pictures, the model adds a **camera cross-check** to its report: for every confirmed
or suspected finding, whether the pictures of that interval agree, disagree or cannot show
it, with one sentence on what is visible. It is displayed next to the verdicts and never
changes them: verdict, fault type and location still come only from the checks. Camera
remarks are dropped if no picture was actually delivered for the prompt, or if they refer
to a finding that is not in the report.

What it can and cannot tell on this data:

- The pictures are the recording as filmed. A fault injected into the telemetry is not in
  them, so on injected faults the camera shows a healthy robot. That is the right picture
  for sensor and stream faults (the robot moves normally while its readings are wrong) and
  the wrong one for injected actuator faults (stuck joint, oscillation), which would be
  visible on a real robot.
- The camera is the robot's own view: hands, forearms and the workspace. Legs, waist and
  shoulders are out of frame, and two pictures per second cannot show noise or vibration.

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
| Orchestrator | answers naming the right fault and place | 29 of 38 (0.76) |
| Whole sequence | cases handled correctly | 44 of 60 (0.73) |
| Orchestrator | median machine time per answer | 0.89 s |

Detected / injected per fault type: stream gap 4/4, stream latency 5/5,
timestamp anomaly 4/4, tactile dropout 4/4, encoder noise 3/3, frozen encoder
2/2, range violation 2/2, spikes 2/2, encoder offset 2/4, IMU inconsistency
2/4, stuck joint 2/4, oscillation 1/2, sluggish tracking 1/5.

Correction step, on one held-out recording with one injected fault each (share of the
fault's deviation from the original that the corrected run removes): range violation 0.99,
encoder offset 0.93, oscillation 0.89, frozen encoder 0.88, sluggish tracking 0.85, stuck
joint 0.79, spikes 0.57, encoder noise 0.52. These are single cases, not campaign averages.

Known limits:

- Sluggish tracking is mostly missed: in this teleoperation data the commands
  already lead the measurements by 0.1-0.5 s, so a slow joint looks normal.
- A stuck joint is only seen while the command moves by at least 0.3 rad, and
  on fingers it stays a suspicion, because grasped objects block fingers in
  fault-free recordings too.
- Encoder offset is only judged while the joint is settled; the IMU tolerance
  is loose.
- The correction rebuilds stuck, frozen and sluggish joints from their command, so it shows
  the motion that was asked for, not a physical simulation: no dynamics, contacts or loads.
  Only confirmed faults are corrected, and faults outside the joints (IMU, tactile, stream
  timing) leave the motion unchanged.
- The numbers come from 36 recordings and injected faults, not from faults that
  happened on a robot. The sample is small; a different case draw moved
  discriminator recall between 0.81 and 0.90.
- The tactile column mapping is an assumption, and the live G1 adapter and the
  Claude language-model planner (including its camera cross-check) have not
  been run against the real model or robot: the model side is tested with
  scripted replies only.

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
