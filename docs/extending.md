---
title: Extending
nav_order: 5
---

# Extending FaultGuard-G1

Everything that varies is a plugin: a class registered with `@plugin(kind, name)`. Plugins
are found in the built-in packages, in the modules listed under `plugins.modules` in the
configuration, and in installed packages that expose the entry point group
`faultguard.plugins`. `fg plugins list` shows what is registered.

| To add…                         | Write…                                   | Kind            | And… |
|---------------------------------|------------------------------------------|-----------------|------|
| a kind of fault to detect       | one check class                          | `check`         | one line under `stage.checks` |
| a kind of fault to test with    | one injector class                       | `injector`      | name it in a campaign case |
| a new capability for the model  | one tool class                           | `tool`          | add it to `tools.allow.<role>` |
| how a fault type is corrected   | one repair class                         | `repair`        | registered under the fault type's name |
| a telemetry source              | one adapter class                        | `source`        | `source.kind` |
| a dataset to import             | a layout YAML (or a class, for a new file format) | `dataset` | `fg episodes fetch --dataset` |
| a discriminator                 | one class with `fit` and `screen`        | `discriminator` | `fg train --discriminator` |
| a language-model provider       | one client class                         | `llm_provider`  | `orchestrator.llm.provider` |
| a planner                       | one class                                | `planner`       | `orchestrator.planner` |
| fusion / classification rule    | one class                                | `fusion`, `classifier` | `stage.fusion`, `stage.classifier` |
| an operating system             | one `Platform` subclass                  | `platform`      | nothing (chosen by `sys.platform`, or `FG_PLATFORM`) |

## A new kind of fault

A new kind of fault is **not** a new tool. The language model already has two generic
tools: `list_fault_checks`, which returns the catalogue (generated from the check classes),
and `run_diagnosis`, which runs any of them. A new check therefore appears to the model,
to the rule-based planner, to the structured form, to reports and to fault records by
itself. A new *tool* is only needed for a new kind of capability (say, reading a
maintenance log).

```python
# my_package/my_checks.py
import numpy as np
from fg.core.checks import RuleCheck, Score, loglin
from fg.core.plugins import plugin

@plugin("check", "gyro_bias")
class GyroBiasCheck(RuleCheck):
    id = "gyro_bias"; code = "X1"; fault_type = "gyro_bias"; label = "Gyroscope bias"
    layer = "sensor"; applies_classes = ("imu",)
    description = "Mean angular rate away from its calibrated value."   # shown to the model
    typical_effect = "the orientation estimate drifts"                    # used in reports
    synonyms = ("gyroscope bias", "gyro bias")                            # words a draft may use for it
    calibration = {"gyro_bias_tol": ("bias", "p99max", 1e-3)}             # learned by `fg train`

    def nominal(self, c, w):          # features of a fault-free window, for calibration
        return {"bias": float(np.abs(w.stream(c.signals["data"].stream).values[:, :3].mean(axis=0)).max())}

    def score(self, c, w):            # likelihood in [0, 1] that the fault is present in this window
        bias, tol = self.nominal(c, w)["bias"], self.cal(c, "gyro_bias_tol", 0.05)
        return Score(loglin(bias / tol, 1.5, 3.0), {"bias": bias, "tol": tol})

    def explain(self, c, w, s):       # the measured values and their reference, in words
        return f"mean angular rate {s.facts['bias']:.3f} rad/s (tolerance {s.facts['tol']:.3f} rad/s)"
```

```yaml
# config.yaml
plugins: {modules: [my_package.my_checks]}
stage:
  checks: [..., {name: gyro_bias}]          # the catalogue is this list
  screening_checks: [..., gyro_bias]        # optional: run it when a request names no check
```

What the base class does for you: missing streams, gaps, too few or invalid samples become
*not evaluable* (never *healthy*); windowing, fusion with other checks, the confirmation
state machine, classification, fault records, grounding of reports. Then `fg train`
(calibration) measures `gyro_bias_tol` per component, with no change to the trainer.

To test it against real trajectories, add the matching injector:

```python
from fg.harness.faults import Injector

@plugin("injector", "gyro_bias")
class GyroBias(Injector):
    fault_type = "gyro_bias"          # the label the diagnosis is scored against
    target_classes = ("imu",)
    signal = "data"
    defaults = {"bias": 0.5}

    def apply(self, ep, spec, target, t0, t1, rng):   # corrupt only the series of interest
        stream, _ = ep.signal(target, "data")
        stream.values[stream.rows(t0, t1), 0] += float(self.param(spec, "bias"))
```

It can now be chosen in the workbench, in `fg analyze --inject gyro_bias@sensor:imu`, in
campaign cases, and it is drawn by random case generation and by the discriminator's
training. `tests/integration/test_extensibility.py` does exactly this, end to end.

### Its correction

`simulate_correction` rebuilds the motion of a joint without a confirmed fault. It looks up
the repair registered under the finding's fault type; without one, the report says that no
correction exists for that type.

```python
from fg.core.plugins import plugin
from fg.server.correction import Repair, RepairInput, RepairOutput

@plugin("repair", "gyro_bias")
class NoMotionEffect(Repair):
    kinematic = False            # the fault is not in how the joints move

    def apply(self, data: RepairInput) -> RepairOutput:
        return RepairOutput(None, "no change of the motion", "the fault is in the gyroscope")
```

A kinematic repair returns the corrected series instead of `None`. `RepairInput` gives it
the measured signal, the command, the estimated onset and the joint's calibrated nominal
values, and nothing else: no fault-free copy of the recording. The helpers in
`fg.server.correction.base` (`lowpass`, `follow_command`, `blend`) cover the usual cases.

## A new operating system

Everything that depends on the operating system is behind `fg.core.platform.Platform`:
where data and runtime files live, how private files are protected, how the event loop is
configured, how a child process is started and stopped, which signals mean "shut down".
Subclass the closest existing platform and register it under the value of `sys.platform`:

```python
from fg.core.platform import PosixPlatform
from fg.core.plugins import plugin

@plugin("platform", "freebsd")          # matched as a prefix of sys.platform
class FreeBSD(PosixPlatform):
    name = "freebsd"
```

An unknown POSIX system falls back to `PosixPlatform`, anything else to `generic` (standard library only), so the software runs
before anyone writes its platform class. Nothing outside `fg/core/platform.py` branches on
the operating system; paths are `pathlib`, processes go through `Platform.spawn`.

## A new dataset

If the dataset is in LeRobot parquet layout, copy `src/fg/config/dataset_humanoid_everyday.yaml`
and edit the column-to-stream mapping; pass it with `fg episodes fetch --layout my.yaml`.
A `frames:` entry in the layout names the frame stream that `fg episodes fetch --frames` fills from
the episode video (pictures per second, width, JPEG quality); they are stored as
`frames/<stream>/NNNNNN.jpg` with an `index.json` of their source times.
For another file format, register a class with `episodes(...)` and `read(index)` under kind
`dataset`. Imported recordings are stored in the native format (`meta.json` + `data.npz`),
which is all the rest of the system reads.
