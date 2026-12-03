# Exercise recognition from wearable sensors

**New here? Read [`docs/EXPLAINER.md`](docs/EXPLAINER.md) first — plain language, no jargon.**

CS 4320 (Applied Machine Learning) semester project — Gabe Freeman & Garrett.

**Question:** can a small, classical machine-learning pipeline recognise *which exercise* someone
is doing from inertial sensor data, well enough to generalise to people the model has never seen?

## The whole project in one picture

![the leak](docs/figures/01_the_leak.png)

Same features, same model, same data. Split the windows randomly and it scores **98.8%**. Split by
person — so the model is tested on bodies it has never seen — and it scores **64.3%**. The 34-point gap
is the project: it is the difference between measuring recognition and measuring memorisation.

![pipeline](docs/figures/00_pipeline.png)

## Results at a glance

| What | Value | Why it matters |
|---|---|---|
| Random guessing (8 classes) | 12.5% | the floor any claim must clear |
| **Honest accuracy, unseen people** | **64.3% ± 4.3** | about 5 of 8 exercises correct |
| Same model, leaky random split | 98.8% | what a careless pipeline would report |
| RecoFit, 94 people, 63 classes | 66.0% (chance 1.6%) | the result holds at 41× chance |
| Accuracy at 20.8% coverage | 89.7% | it is accurate when allowed to abstain |

![per class](docs/figures/05_per_class.png)

The model learns **motion, not posture**: jumping jacks and shoulder press transfer across people at
0.90+, while static stretches and rest fall to 0.01–0.10. That is a limitation with a mechanism.

## Sensor placement (and why it matters for a watch)

The paper's Figure 4 (Yurtman & Barshan, *Comput. Methods Programs Biomed.* 117(2):189–207, 2014;
PDF at `ee.bilkent.edu.tr/~billur/publ_list/cmpb14.pdf`) defines **two configurations**, and the unit
numbers do **not** mean the same body location in both:

| Unit | (a) leg exercises | (b) arm exercises |
|---|---|---|
| 1 | right shin / ankle | hip / thigh |
| 2 | left shin / ankle | forearm |
| 3 | left thigh | upper arm |
| 4 | right thigh | shoulder |
| 5 | chest | chest |

Consequences, all measured (`results/unit_ablation.json`):

- **There is no wrist sensor.** The closest analogue to a watch is unit 2's forearm placement. So PTX
  cannot validate watch generalisation; RecoFit (single wrist-worn unit) is the honest proxy.
- **Placement confound, checked.** Because leg and arm exercises use different configurations, a pooled
  model could be detecting the configuration rather than the movement. Unit 5 is the chest in *both*,
  so it is the placement-controlled control:

| Model | Accuracy (8 classes, unseen people) |
|---|---|
| All five units pooled | 0.643 |
| **Chest only (u5, fixed placement)** | **0.632** |
| u3 (thigh / upper arm) | 0.832 |
| u2 (shin / forearm) | 0.707 |
| u1 (shin / hip) | 0.630 |
| u4 (thigh / shoulder) | 0.577 |

The confound costs about **1 point**, so the movement signal is real and not a placement artifact.

**Read the per-unit rows with care.** For units 1–4 the body location *changes* between the two
configurations, so for those units class identity is perfectly correlated with sensor location: a model
can partly answer "which exercise" by noticing "which body part am I on". That inflates their scores —
which is why u3 (the highest, 0.832) is not evidence that the thigh is the best sensor. **Only unit 5 is
placement-clean**, because the chest is the chest in both configurations. If one number from this table
is quoted, it should be 0.632.
- **Arm exercises only** (3 classes, chance 0.33): upper arm 0.892, **forearm 0.710**, chest 0.669,
  shoulder 0.642.

## Why this framing

Sensor-based activity recognition has a trap that is easy to fall into and easy to measure: if you
split recordings randomly into train and test, overlapping windows from the same session appear in
both, and the model scores near-perfect while learning nothing about people. We report both numbers.
The gap between them is the finding.

## Where this came from

This project began as a Magic: The Gathering price predictor and was **abandoned on evidence**: the
deployed app's own test period showed a 30-day forecast missing by 10.09 percentage points against 10.30
for predicting no change, with a fair-value median error of 42.4%, and an independent audit found 75% of
day-to-day prices never move with `corr(trailing 7d, forward 7d) = −0.009`. A negative result we could
measure was worth more than a positive claim we could not defend. The full account is in
[`docs/REPORT.md`](docs/REPORT.md).

## Data

| Dataset | Subjects | Exercises | Sensor | Rate | Access |
|---|---|---|---|---|---|
| Physical Therapy Exercises (Yurtman & Barshan, 2014) | 5 | 8 (+3 execution styles) | 5x XSens MTx units, acc+gyro+mag | 25 Hz | Kaggle `rabieelkharoua/physical-therapy-exercises-dataset` |
| RecoFit / Exercise Recognition from Wearable Sensors (Microsoft Research, Morris et al., CHI 2014) | 94 | 75 columns (some sparse) | 1 wrist-worn unit, acc+gyro | 50 Hz | GitHub `microsoft/Exercise-Recognition-from-Wearable-Sensors` (LFS, 1.56 GB) |

Both are downloaded by `scripts/download_data.sh`. Neither is a Kaggle *competition*; the open-project
rule forbids a leaderboard entry, not the use of a hosted dataset.

## Pipeline

```
raw acc/gyro  ->  2 s windows (1 s hop)  ->  120 features  ->  sklearn model  ->  per-window label
features: per-axis mean/std/min/max/ptp/median/jerk/outlier-fraction/zero-crossings,
          per-sensor magnitude stats, FFT band energies (0-1-2-4-8-16 Hz),
          dominant frequency, autocorrelation peak + lag (repetition periodicity)
```

`prototype_ptx.py` — 5-subject dataset, leave-one-subject-out vs random split.
`prototype_recofit.py` — 94-subject dataset, same comparison at scale.

## Results so far

Physical Therapy dataset (43,770 windows, 8 classes, 120 features):

| Split | LogReg | RandomForest |
|---|---|---|
| Random window split (leaky) | 0.622 | **0.999** |
| Leave-one-subject-out (honest) | 0.500 | **0.675** |

RandomForest LOSO per subject: 0.661, 0.724, 0.620, 0.720, 0.651. Per-class recall 0.54–0.91.
Chance is 0.125.

The same features and model score 99.9% under a random split and 67.5% on unseen people — a
32-point inflation caused by overlapping windows, not by any modelling choice.

**Channel ablation (PTX, LOSO RandomForest) — the headline is the acc+gyro row, not the 0.675:**

| Channels | Features | LOSO accuracy |
|---|---|---|
| acc + gyr + **mag** (9) | 120 | 0.675 ± 0.040 |
| **acc + gyr (6)** — what a phone/watch actually has | 80 | **0.642 ± 0.044** |
| acc only (3) | 40 | 0.573 ± 0.042 |

The magnetometer contributed 3.3 points, and consumer devices do not have a usable one indoors.
0.642 is the number to quote.

**Temporal smoothing (PTX acc+gyro, majority vote over k consecutive windows):**

| k | 1 (none) | 3 | 5 | 9 |
|---|---|---|---|---|
| Accuracy | 0.644 | 0.652 | 0.660 | 0.664 |

Only +2.0 points at k=9, because the errors are *systematic* (whole classes are confused, e.g. e7↔e6),
not random frame-level noise. Majority voting cannot fix a class-level bias — a segment-level model
is the real fix.


RecoFit (94 subjects): see the table below.

## 5. RecoFit — same experiment at 94 subjects

28,786 windows, 63 activity classes (of 73 columns with >= 6 subjects each), 80 features, 94 subjects.

| Split | LogReg | RandomForest |
|---|---|---|
| Random window split | 0.741 ± 0.005 | **0.858 ± 0.005** |
| Leave-one-subject-out | 0.650 ± 0.036 | **0.660 ± 0.029** |

Macro F1 (LOSO) 0.615 / 0.617. Chance is 1/63 = 1.6%, so the honest score is roughly 41x chance.

**Second finding: what the model can and cannot learn.** Recall on dynamic classes is near-perfect
while static classes collapse:

| Works | Recall | | Fails | Recall |
|---|---|---|---|---|
| Jumping Jacks | 0.98 | | Repetitive Stretching | 0.03 |
| Shoulder Press (dumbbell) | 0.95 | | Static Stretch (own pace) | 0.07 |
| Device on Table | 0.94 | | Rest | 0.09 |
| Overhead Triceps Extension | 0.92 | | Static stretch | 0.12 |
| Kettlebell Swing | 0.90 | | Tap Right Device | 0.18 |

Interpretation: the features capture periodic motion and energy, so exercises with a distinctive
movement signature transfer across subjects, while posture-only classes ("static stretch", "rest")
have no motion signature to transfer and default to a majority class. This is a limitation with a
mechanism, not a shrug, and it tells us exactly what a next iteration would need (orientation and
gravity-relative features, longer windows).


## 6. Guardrailed evaluations (acc+gyro only, leave-one-subject-out)

All numbers below come from `evaluate.py` and are written to `results/*.json` with their config.
Every row was run with a dummy baseline of 0.125 and chance of 0.125.

**E2 — window length (this is the "fixed 2 s window" critique, tested):**

| Window / hop | Windows | LOSO accuracy |
|---|---|---|
| 1.0 s / 0.5 s | 91,465 | 0.586 ± 0.040 |
| 2.0 s / 1.0 s | 43,770 | 0.643 ± 0.043 |
| 3.0 s / 1.5 s | 29,445 | **0.667 ± 0.046** |

Longer is better here, and 1 s is clearly worse. The 2 s → 3 s gain (2.4 pts) is inside one fold
standard deviation, so treat it as a weak preference, not a result.

**E3 — orientation robustness (the "phone upside-down" critique, tested):**

| Feature set | Upright | Random 3-D rotation |
|---|---|---|
| Per-axis + magnitude (80 feats) | 0.643 | **0.411** |
| Magnitude-only, rotation-invariant (26 feats) | 0.390 | 0.390 |

The model is **strongly orientation-dependent**: rotating every test window costs 23 points. A fully
rotation-invariant feature set is stable but much weaker (0.390), because on body-mounted sensors the
absolute orientation *is* signal. The correct fix is not magnitude-only features but **gravity
alignment** — rotate each window into the gravity frame so yaw becomes irrelevant while the vertical
component survives. That is the next engineering step, not a claim we have made yet.

**E4 — frame vs segment decisions:**

| Decision level | Accuracy |
|---|---|
| Per 2 s window | 0.645 |
| Majority vote over 9 windows | 0.665 |
| One decision per 4-minute session | **0.690** |

**E5 — reject option (coverage vs accuracy):**

| Confidence threshold | 0.5 | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|
| Windows answered | 68.5% | 50.7% | 34.6% | 20.8% |
| Accuracy on those | 73.6% | 79.2% | 84.7% | **89.7%** |

This is the honest answer to "is it usable": not at frame level for every window, but yes as a
high-precision classifier that abstains when unsure.

**E6 — gravity alignment (the attempted fix for E3):**

| Feature set | Upright | Random 3-D rotation | Feats |
|---|---|---|---|
| Per-axis, raw (E3 baseline) | 0.643 | 0.411 | 80 |
| Gravity-aligned (tilt-invariant, yaw free) | 0.596 | 0.500 | 80 |
| Gravity-aligned + yaw collapsed (fully invariant) | **0.505** | **0.505** | 62 |

Gravity alignment recovers 9 points under rotation (0.411 → 0.500), and full yaw collapse is perfectly
stable at 0.505 — but both cost accuracy when the device is held normally (0.643 → 0.596 → 0.505).
**Invariance is bought with accuracy**, because on a body-worn sensor the orientation itself carries
signal. The right reading: a fixed-placement design (a watch, worn the same way) legitimately justifies
the 0.643 model, and the 0.505 figure is what an orientation-agnostic design would deliver. Both are
measured; neither is a guess.


**Leak demo, labelled as such:** random window split 0.9875 vs subject-grouped 0.644 — a **34-point**
inflation. `results/leak_demo_random_split.json` carries `"labelled": "LEAKY ... not a generalisation
estimate"` so it cannot be quoted as a score by accident.

## Docs

- `docs/EXPLAINER.md` — **start here.** Plain-language walkthrough: what the project asks, what the
  numbers mean, what the model can and cannot do, and a glossary for the talk.
- `docs/REPORT.md` — one-page project report (problem, design, results, limitations).
- `docs/AI_USAGE.md` — one-page AI usage summary, including five AI outputs we corrected with evidence
  and two we rejected.
- `docs/WATCH_PROTOCOL.md` — the Apple Watch recording protocol for the transfer test.
- `CLAIMS.md` — every number on a slide mapped to the JSON that produced it, plus the claims we are
  explicitly **not** making.
- `SLIDES.md` — presentation outline and Q&A backup.
- `PROTOTYPE.md` — the running process log from the night the project was pivoted.

## Run

```bash
uv venv --python 3.14 && uv pip install -r requirements.txt
bash scripts/download_data.sh          # ~1.7 GB
.venv/bin/python prototype_ptx.py
.venv/bin/python prototype_recofit.py  # loads 1.56 GB MAT, caches features to data/
```
