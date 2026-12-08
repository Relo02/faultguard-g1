---
title: The discriminator
nav_order: 3
---

# The discriminator
{: .no_toc }

The first stage of every analysis. It answers one question about a recording, **is anything
wrong at all?**, with *faulty* / *healthy* and a score. It names no fault and no component;
only flagged recordings go on to the orchestrator.

It never sees the clean original of the recording it judges, nor what was injected. It is
trained on training recordings and evaluated on recordings held out by episode.

Code: `src/fg/harness/discriminator.py`; entry point `fg train` in
`src/fg/harness/training.py`.

1. TOC
{:toc}

---

## The model

Two plugins of kind `discriminator`:

| Name | Learning | Trained on |
|---|---|---|
| `binary_classifier` (default) | supervised | healthy windows (label 0) and windows with injected faults (label 1) |
| `isolation_forest` | one-class | healthy windows only |

It is not a neural network but a feature-based pipeline: features per window, Random
Forests per group of signals, and a persistence rule over time.

```mermaid
flowchart TD
    A["Recording"] -->|"replay, windows of 1.0 s every 0.5 s"| B["Windows"]
    B -->|"per signal, per window"| C["Features<br/>raw + relative to the signal's healthy level"]
    C --> E["One Random Forest per group of signals<br/>→ P(faulty) per window"]
    E -->|"persistence over 4 windows,<br/>max over time and signals"| G["Recording score"]
    G --> H{"at or above<br/>the threshold?"}
    H -- yes --> I(["FAULTY"])
    H -- no --> J(["healthy"])
```

### Windows

The recording is replayed through the same recorder the live server uses, so delivery
delays and gaps are included, then cut into windows of 1.0 s every 0.5 s (~30 samples at
30 Hz). The model judges windows, not whole recordings, so a 60 s recording yields ~119
examples per signal.

### Features

Each window of each signal is summarised by a fixed vector. The features describe the
*shape* of the signal, not any particular fault; the forest learns which shapes mean faulty.

**Joints** (7 features; angle `x`, command `cmd` if commanded; windows under 8 samples skipped):

| Feature | Formula | Captures |
|---|---|---|
| roughness | `log10(rms(Δ²x) / √6)` | noise, vibration |
| peak speed | `log10(max abs(Δx) · rate)` | jumps, spikes |
| extent | `log10(max x − min x)` | how much it moved |
| flat | `1` if `x` never changed | frozen reading |
| beyond limits | distance past the lower/upper limit (≥ −0.5) | range violation |
| follow ratio | `extent(x) / extent(cmd)`, ≤ 2, only if `cmd` moved > 0.2 rad, else 1 | not following |
| tracking error | `log10(abs(mean(x − cmd)))` | offset |

`Δ²x` is the second difference `x[i+1] − 2x[i] + x[i−1]`: it cancels smooth motion, and for
white noise of std σ its variance is 6σ², so dividing by √6 estimates σ. Logarithms put
quantities that span orders of magnitude on one scale. A window with any NaN/inf gets the
fixed vector `[9, 9, 9, 1, 9, 0, 9]`.

**Streams** (4 features): fill (`samples received / rate × window length`), mean latency
(`receive − source time`), share of out-of-order arrivals, share of invalid values.

**Sensors** (pressure: 9 pads, IMU: 6 channels): per channel, `log10(mean abs value)` and
the roughness as above, so 18 and 12 features.

### Relative features

A finger that grasps moves a lot; a waist joint barely moves. So each feature is also
expressed relative to that signal's healthy level, measured on healthy training windows
(median `mid`, spread = 90th − 10th percentile, at least 0.05):

```
input = [ raw ,  clip((raw − mid) / spread, −50, 50) ]
```

A joint window thus has 14 inputs. The raw half says "a lot for any joint"; the relative
half says "a lot *for this joint*". This lets one model serve several signals.

### One Random Forest per group

| Group | Signals |
|---|---|
| `joints:<region>` | the joints of each region (6 groups) |
| `timing` | every stream |
| `sensor:pressure` | both hand pressure sensors |
| `sensor:imu` | the IMU |

A **decision tree** classifies a vector with a chain of yes/no questions on single
features, chosen in training to best separate the classes; a leaf stores the share of
faulty training windows that reached it.

```mermaid
flowchart TD
    Q1{"relative roughness above 4.2?"} -- no --> Q2{"follow ratio below 0.3?"}
    Q1 -- yes --> Q3{"flat?"}
    Q3 -- yes --> L(["leaf: 97% faulty"])
    Q3 -- no --> L3(["…"])
    Q2 --> L2(["…"])
```

(Illustrative; training picks the real questions.)

A **Random Forest** averages 150 such trees, each trained on a bootstrap sample of the
windows and choosing each split among a random subset of features (√n, scikit-learn's
default). Leaves must keep at least 3 windows (`min_samples_leaf=3`) to avoid memorising.
The output, `predict_proba(x)[:, 1]`, is the probability that the window is faulty.
Forests need no scaling, mix flags, ratios and logs freely, and train in seconds on a few
thousand examples.

### Persistence: from windows to one score

A real fault lasts. For each signal, take the **lowest** probability over every 4
consecutive windows (~2.5 s; missing windows count as 0), then the **highest** of those
over time; the recording score is the highest over all signals.

| Window | w0 | w1 | w2 | w3 | w4 | w5 | w6 | w7 | w8 | w9 |
|---|---|---|---|---|---|---|---|---|---|---|
| P(faulty) | .10 | .10 | .20 | .90 | .95 | .90 | .92 | .90 | .30 | .10 |
| min of this + next 3 | .10 | .10 | .20 | **.90** | **.90** | .30 | .10 | | | |

This signal scores 0.90. The recording is **faulty** if its score reaches the threshold.

## Training

```mermaid
flowchart TD
    N["Nominal recordings"] --> Split{"Split by name"}
    Split --> EV["Evaluation<br/>(not used by fg train)"]
    Split --> FIT["Fit set"]
    Split --> VAL["Validation set"]
    FIT -->|"as they are"| H["Healthy windows, label 0"]
    FIT -->|"6 copies, many faults each"| INJ["Windows inside a fault, label 1"]
    H & INJ --> RF["Random Forest per group"]
    VAL -->|"as is: label 0<br/>6 copies, one fault: label 1"| SC["Recording scores"]
    RF --> SC --> TH["Threshold: best balanced accuracy"]
    RF & TH --> OUT[("discriminator.joblib")]
```

```bash
fg train                                    # all model kinds
fg train examples/model.yaml                # kinds, episodes, eval_share, seed, discriminator
fg train --kinds discriminator --discriminator isolation_forest
```

### 1. Split

Nominal recordings go to **evaluation** if `crc32(name) mod 1000 < 1000 × eval_share`
(default 0.4), otherwise to **training**. The split depends only on the name, so no model
is evaluated on a recording it was trained on, and adding recordings moves none. The last
quarter of the training list is the **validation** set (for the threshold); the rest is the
**fit** set (for the forests). The split is saved to `split.json`.

With the 36 Humanoid Everyday recordings: 26 training (~19 fit, 7 validation), 10 evaluation.

### 2. Healthy examples

Every fit recording, replayed as is: every window of every signal → label 0. The healthy
levels for the relative features are measured on these windows.

### 3. Faulty examples by injection

Real faulty recordings are rare and unlabelled, so faults are injected into copies (the
originals are untouched), with the same injectors as `fg campaign`:

* 6 copies per fit recording: 4 with faults on joints and sensors, 2 with faults on streams.
* In each copy, every eligible component gets a fault with probability 0.4: many
  independent faults per replay, so many labelled examples.
* Each fault (`random_fault`) has a random kind that fits the component, a randomised
  magnitude (e.g. 0.7–2× the default noise, oscillation at 2.5–9 Hz) and an onset in the
  first 40% of the recording, lasting to the end. Oscillation's coupling to neighbours and
  IMU is off, so each labelled signal shows only its own fault.

Injectors: `encoder_noise`, `encoder_offset`, `frozen_encoder`, `stuck_joint`,
`sluggish_tracking`, `oscillation`, `range_violation`, `spikes` (joints);
`imu_inconsistency` (IMU); `tactile_dropout` (pressure); `stream_gap`, `stream_latency`,
`timestamp_anomaly` (streams).

**Labels.** Only windows lying *entirely* inside a fault get label 1. Windows before the
onset, the one straddling it, and unfaulted signals of the copy are not used at all. So
label 1 really contains a fault, and every label 0 comes from an untouched recording. The
model is told only yes/no, never the fault kind.

### 4. Fit

Per group, `RandomForestClassifier(n_estimators=150, min_samples_leaf=3)` on all label-0 and
label-1 windows. A group with no faulty example gets no model and is not scored.

### 5. Threshold

On each validation recording (unseen by the forests): score it as is (label 0) and 6 copies
with **one** random fault each, like real cases (label 1). `best_threshold` tries every
midpoint between neighbouring scores and keeps the best **balanced accuracy**,
`(faulty flagged + healthy not flagged) / 2`. Plain accuracy would reward flagging
everything, since faulty copies outnumber healthy ones 6 to 1.

`fg train` reports the groups, the label-0/label-1 window counts per group, the threshold
and the validation balanced accuracy. Every random choice derives from `seed` and the
recording name, so training is reproducible.

## Use

```bash
fg episodes screen [patterns] [--json]      # FAULTY  score 0.912 (threshold 0.437)  <recording>
fg analyze <recording> --inject oscillation@joint:left_elbow
```

The workbench and `fg analyze` screen each recording and run the orchestrator only if it is
flagged (screening is skipped if no model is trained). `fg campaign run` measures it on the
evaluation recordings: 38 of 45 faulty flagged, 0 of 15 healthy flagged.

## The Isolation Forest variant

Same windows, features, groups and persistence; different model and threshold.

An **Isolation Forest** (120 trees) splits on random features at random values: unusual
points are isolated after few splits, typical ones after many. Fitted on healthy windows
only (the last quarter of training is held out), its scores are rescaled so 0 is the median
healthy window and 1 its 99th percentile. The threshold is **1.25 ×** the highest score of
the held-out healthy recordings.

It needs no injection, but flags anything unusual, including unusual healthy motion.

## Other models `fg train` fits

| Kind | File | Purpose |
|---|---|---|
| `calibration` | `calibration.json` | reference levels of every check, per component (per class as fallback) |
| `anomaly` | `anomaly_forest.joblib` | Isolation Forest per region for `unclassified_anomaly` |
| `shape` | `encoder_noise_shape.joblib`, `oscillation_shape.joblib` | Random Forests telling sensor noise from vibration |
| `classifier` | `forest_classifier.joblib` | Random Forest from check likelihoods to fault type (`forest` strategy) |

## Limits

* It learns what the injectors produce; a real fault unlike any injector may be missed.
* 36 recordings: a different case draw moved recall between 0.81 and 0.90.
* Commands lead measurements by 0.1–0.5 s in this teleoperation data, so sluggish joints
  look healthy.
* Faults shorter than ~2.5 s (4 windows) cannot raise the score.
