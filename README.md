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

## How to run it

```bash
uv venv --python 3.14 && uv pip install -r requirements.txt
bash scripts/download_data.sh      # ~1.7 GB; the first dataset needs Kaggle credentials in ~/.kaggle/
```

Then run the two notebooks in order:

| Notebook | What it does | Time |
|---|---|---|
| [`01_data_and_features.ipynb`](01_data_and_features.ipynb) | The datasets, raw signals, 2 s windows, the 80 features, why a random split cheats, the 5 sensor positions, RecoFit loading | ~5 min (first run builds the RecoFit cache) |
| [`02_evaluation.ipynb`](02_evaluation.ipynb) | Every model and experiment; writes `results/*.json` and rebuilds `docs/figures/` | ~25 min |

All shared code (loading, features, rotation, evaluation, saving) is in [`exrec.py`](exrec.py), so each
step is written once and both notebooks use the same version.

## Results at a glance

All numbers come from `02_evaluation.ipynb` and are saved in `results/` (see [`CLAIMS.md`](CLAIMS.md)).

| What | Value | Why it matters |
|---|---|---|
| Random guessing (8 classes) | 12.5% | the floor any claim must clear |
| **Accuracy on unseen people** (PTX, acc+gyro, all 5 sensors pooled) | **64.3% ± 4.3** | about 5 of 8 exercises correct |
| Same model, leaky random split | 98.8% | what a careless pipeline would report |
| **One sensor only** (mean of the 5 positions) | **69.2%** (59.0–83.5%) | a real product has one device; placement matters a lot |
| Trained upright, tested with the device rotated | 14.5% | near chance: the model relies on how the sensor is worn |
| RecoFit, 94 people, 63 classes (chance 1.6%) | 66.3% ± 3.2 | the result holds at 42× chance |
| Accuracy when answering only 20.8% of windows | 89.7% | accurate when allowed to abstain |

![per class](docs/figures/05_per_class.png)

The model learns **motion, not posture**: jumping jacks and shoulder press transfer across people at
0.94+, while static stretches and rest fall to 0.03–0.12. That is a limitation with a mechanism.

## Data

| Dataset | Subjects | Exercises | Sensor | Rate | Access |
|---|---|---|---|---|---|
| Physical Therapy Exercises ("PTX", Yurtman & Barshan, 2014) | 5 | 8 (each done normally, fast and small) | 5 XSens MTx units at different body positions, acc+gyro+mag | 25 Hz | Kaggle `rabieelkharoua/physical-therapy-exercises-dataset` |
| RecoFit / Exercise Recognition from Wearable Sensors (Microsoft Research, Morris et al., CHI 2014) | 94 | 63 usable classes (of 73 with data) | 1 wrist-worn unit, acc+gyro | 50 Hz | GitHub `microsoft/Exercise-Recognition-from-Wearable-Sensors` (LFS, 1.56 GB) |

Neither is a Kaggle *competition*; the open-project rule forbids a leaderboard entry, not the use of a
hosted dataset.

**The 5 PTX sensor units are at different body positions.** The dataset *description* does not list
them, but the paper's Figure 4 does, and it defines **two configurations** (Yurtman & Barshan,
*Comput. Methods Programs Biomed.* 117(2):189–207, 2014; PDF at
`ee.bilkent.edu.tr/~billur/publ_list/cmpb14.pdf`):

| Unit | (a) leg exercises | (b) arm exercises |
|---|---|---|
| 1 | right shin / ankle | hip / thigh |
| 2 | left shin / ankle | forearm |
| 3 | left thigh | upper arm |
| 4 | right thigh | shoulder |
| 5 | **chest** | **chest** |

Independently, a model can tell which unit a window came from 87% of the time (chance 20%), confirming
the five positions are physically distinct.

**This matters for reading the per-unit results.** Units 1–4 change body part between the two
configurations, so for those units "which exercise" is confounded with "which location": a model can
partly answer by noticing where it is, not what is moving. That inflates their scores. **Unit 5 is the
only placement-clean one** — the chest is the chest in both configurations — and it scores 0.644 against
0.643 pooled, so pooling does not inflate the headline and the movement signal is real.

## Pipeline

```
raw acc/gyro  ->  2 s windows (1 s hop)  ->  80 features  ->  scikit-learn model  ->  label per window
features: per-axis mean/std/min/max/range/median/mean change/share beyond 1 sd/zero-crossing rate,
          per-sensor magnitude stats, FFT band energies (0-1-2-4-8-13 Hz; 16 Hz top at 50 Hz),
          dominant frequency, autocorrelation peak + lag (repetition periodicity)
```

**Evaluation rules** (enforced in `exrec.subject_cv`):
1. Folds are grouped by person and the code asserts no person is in both train and test.
2. Scaling sits inside a scikit-learn pipeline, so it is fitted per fold.
3. Every result is reported next to chance and a "most common class" dummy.
4. Headline results use only the accelerometer and gyroscope (what a phone or watch has).

PTX uses **leave-one-subject-out** (5 folds). RecoFit uses **subject-grouped 10-fold** (about 9 unseen
people per fold).

## Why split by person, not by recording

Both splits are legitimate but they answer different questions, and we measured both on identical
features and models (`results/cv_grouping.json`, `scripts/cv_grouping.py`):

| What is held out | Accuracy | The claim it supports |
|---|---|---|
| Random 2 s windows (leaky) | 0.988 | nothing — memorisation |
| A whole **recording** (session), same people still in training | 0.574 ± 0.052 | "a clinic with this patient already calibrated" |
| A whole **person** (leave-one-subject-out) | **0.643 ± 0.043** | "someone we have never recorded" |
| A whole **sensor placement** (one unit) | 0.266 ± 0.101 | "the device worn somewhere else" |

Two things surprised us:

1. **Splitting by recording is not the easier split.** We expected known-person-new-session to score
   higher than new-person. It scores lower (0.574 vs 0.643). The plausible mechanism is that the
   binding constraint is not *who* the person is but *how the sensor was mounted that day*: a sensor
   reattached at a slightly different angle changes the signal more than swapping to a different body
   does. That is consistent with two independent results — rotating the device collapses accuracy to
   0.145, and holding out a whole placement gives 0.266.
2. **The split label is only as good as your understanding of the grouping.** `GroupKFold` assigns
   groups *contiguously*, and PTX sessions are ordered subject/exercise/unit, so a naive "session
   split" silently held out entire sensor units — a different experiment than its label claimed. We
   caught this only by printing the fold composition, and it is why the numbers above use an explicit
   `StratifiedGroupKFold(shuffle=True)` for the recording split.

We report the person split as the headline because it is the one that matches the deployment claim
(a new user), not because it is the most flattering. Here it happens to be *more* flattering than the
recording split, which is the opposite of the usual direction and the kind of thing worth saying out
loud rather than assuming.

## Detailed results (PTX, acc+gyro, random forest, unseen people)

**Models**

| Split | Logistic regression | Random forest |
|---|---|---|
| Random window split (leaky) | — | 0.988 |
| Leave-one-subject-out | 0.419 | **0.643** |

**Window length:** 1 s 0.586 · 2 s 0.643 · 3 s 0.667. The 2 → 3 s gain is about one fold standard
deviation, so it's a weak preference.

**Channels:** acc+gyro+mag 0.670 · **acc+gyro 0.643** · acc only 0.577. The magnetometer adds 2.7
points, and consumer devices don't have a usable one indoors, so 0.643 is the number to quote.

**One sensor at a time:** u1 0.662 · u2 0.729 · u3 0.835 · u4 0.590 · u5 0.644 (mean 0.692). Pooling the
5 positions doesn't inflate the headline. **But read these with the placement table above:** units 1–4
sit on a *different body part* in the leg configuration than in the arm configuration, so their scores
are partly explained by the model recognising the location rather than the movement. u3's 0.835 is not
evidence that the thigh is the best sensor. **Unit 5 (chest in both configurations, 0.644) is the only
placement-clean number here.**

**Scaler fitted on all data vs inside each fold** (logistic regression): 0.419 vs 0.419. Checked, no effect.

**Orientation** (one random 3-D rotation per window):

| Features | Worn as in training | Trained upright, tested rotated | Trained and tested rotated |
|---|---|---|---|
| Per-axis (80) | **0.643** | **0.145** | 0.410 |
| Magnitude only (26) | 0.390 | 0.390 | 0.390 |
| Gravity-aligned (80) | 0.594 | 0.425 | 0.501 |
| Gravity-aligned, yaw collapsed (62, fully invariant) | 0.509 | 0.509 | 0.509 |

![orientation](docs/figures/03_orientation.png)

A model trained on neatly worn sensors falls to **near chance** when the device is rotated. Training on
rotated data or aligning to gravity recovers part of it; fully invariant features are stable but cost
13 points when the device is worn normally. **Invariance is bought with accuracy**, because on a
body-worn sensor the orientation itself carries signal. For a demo: wear the device the same way as the
training data, or train on data recorded the way the demo will be used.

**Decision level:** per window 0.644 · majority of 9 windows 0.664 · one decision per recording 0.691.
Voting helps little because the errors are systematic (whole exercises confused), not random.

**Abstaining when unsure:**

| Confidence threshold | 0.5 | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|
| Windows answered | 68.5% | 50.8% | 34.7% | 20.8% |
| Accuracy on those | 73.6% | 79.2% | 84.6% | **89.7%** |

**RecoFit (94 people, 63 classes):** random forest 0.663 ± 0.032 (macro F1 0.627), logistic regression
0.651, leaky random split 0.868. Best classes: Jumping Jacks 0.99, Shoulder Press 0.94, Kettlebell
Swing 0.92. Worst: Repetitive Stretching 0.03, Rest 0.07, Static Stretch 0.09–0.12.

## Where this came from

This project began as a Magic: The Gathering card price predictor. On its last-12-months test, the 30-day
price forecast missed by 10.09 percentage points against 10.30 for predicting no change; retrained monthly
it reached 9.84 and beat "no change" in all 12 months, and its most confident calls were often right. But
the edge over "no change" was small and most card prices barely move, so we switched to a problem where a
model has more to learn. The full account is in [`docs/REPORT.md`](docs/REPORT.md).

## Repository layout

```
01_data_and_features.ipynb   data, windows, features, leak mechanism, sensor positions
02_evaluation.ipynb          every experiment; writes results/*.json and docs/figures/
exrec.py                     shared code used by both notebooks
scripts/download_data.sh     downloads both datasets into data/ (git-ignored)
scripts/make_figures.py      figures from results/*.json (run by notebook 2)
results/                     one JSON file per reported result, with its config
CLAIMS.md                    every reported number -> the file that produced it
docs/                        explainer, report, AI usage, watch protocol, slides
PROTOTYPE.md                 the original process log (historical; numbers there predate the notebooks)
```
