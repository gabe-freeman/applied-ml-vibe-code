# Exercise recognition from wearable inertial sensors — project report

**CS 4320 Applied Machine Learning, Fall 2026 — Gabe Freeman & Garrett**
**Code:** https://github.com/gabe-freeman/applied-ml-vibe-code (private repo — access on request)

## Problem and motivation

Wearable sensors can measure movement, but turning that into "which exercise is this person doing?"
is a supervised classification problem with a specific trap: if you split recordings randomly, nearly
identical overlapping windows land in both train and test, and the model appears excellent while
learning nothing about people. We set out to measure how good the task really is on **people the model
has never seen**, and to state the answer alongside a naive baseline rather than instead of one.

The project began as a Magic: The Gathering price predictor. On its last-12-months test, the 30-day
forecast missed by 10.09 percentage points against 10.30 for predicting no change (9.84 when retrained
monthly, beating "no change" in all 12 months). The edge was real but small, and most card prices barely
move, so we switched to a problem where a model has more to learn.

## Data

Two public datasets, both downloaded by `scripts/download_data.sh`:

| Dataset | Subjects | Classes | Sensors | Rate |
|---|---|---|---|---|
| Physical Therapy Exercises (Yurtman & Barshan, 2014) | 5 | 8 | 5× XSens MTx at different body positions (acc, gyro, mag) | 25 Hz |
| RecoFit / Exercise Recognition from Wearable Sensors (Morris et al., CHI 2014) | 94 | 63 usable | 1 wrist unit (acc, gyro) | 50 Hz |

## Design

Two notebooks: `01_data_and_features` (data, windowing, features) and `02_evaluation` (every
experiment), sharing one module, `exrec.py`. Windows of 2 s with a 1 s hop → 80 features per window
(per-axis mean, std, range, jerk, outlier fraction, zero-crossings; per-sensor magnitude statistics; FFT
band energies; dominant frequency; autocorrelation peak and lag as a repetition-periodicity proxy) →
random forest / logistic regression / dummy baseline. Evaluation groups folds by person, with an
assertion that train and test people are disjoint: leave-one-subject-out on PTX, subject-grouped 10-fold
on RecoFit. The random-window split appears once, on purpose, labelled as leaky.

## Results

| Setting | Accuracy |
|---|---|
| Dummy baseline / chance (PTX) | 0.125 |
| PTX, random window split (**leaky**) | 0.988 |
| PTX, unseen people, all 5 sensors pooled | **0.643 ± 0.043** |
| PTX, one sensor only (mean of 5 positions; range) | **0.692** (0.590–0.835) |
| RecoFit (94 subjects, 63 classes, chance 1.6%), unseen people | **0.663 ± 0.032** |
| Window 1 s / 2 s / 3 s | 0.586 / 0.643 / 0.667 |

**The central finding is the gap:** the same features and model score 0.988 under a random split and
0.643 on unseen people — a 34-point inflation from overlapping windows alone.

Sub-analyses, all measured:
- **Sensors:** a magnetometer adds 2.6 points (0.643 → 0.663); consumer devices lack a usable one
  indoors, so it is excluded from the headline. Accelerometer alone: 0.577.
- **Sensor position:** the 5 PTX units are at distinct positions (identifiable 87% of the time). One-unit
  models score 0.59–0.84, so *where* the device is worn matters more than anything we tuned.
- **Scaler leakage:** fitting standardisation on all data vs inside each fold gave 0.419 vs 0.419 —
  checked, no effect here.
- **Orientation:** a model trained on sensors worn as recorded falls to **0.145** (near chance) when test
  windows are randomly rotated. Training on rotated data gives 0.410, gravity alignment 0.501, and fully
  rotation-invariant features a stable 0.509 — at a 13-point cost when the device is worn normally.
- **Decision level:** per window 0.644, majority over 9 windows 0.664, one decision per recording 0.691.
- **Abstention:** at a 0.8 confidence threshold the model answers 20.8% of windows at 89.7% accuracy.

**Mechanism, not just numbers:** dynamic classes transfer well (Jumping Jacks 0.99 recall, Shoulder
Press 0.94, Kettlebell Swing 0.92) while posture-only classes collapse (Static Stretch 0.09–0.12, Rest
0.07). The features capture periodic motion, not posture.

## AI tool usage

A planner/implementer/verifier split. One agent produced a written plan in read-only mode; a second
implemented it; the orchestrator verified independently and re-ran every load-bearing claim. A later
review pass (Claude Code) moved the scripts into two notebooks and found that the orientation test had
rotated training data too: the realistic "trained upright, tested rotated" case is 0.145, not 0.411. It
also fixed a feature bug in the rotation-invariant variant (0.505 → 0.509) and added the one-sensor
evaluation. Every number in this report traces to a JSON file in `results/` (see `CLAIMS.md`).

## Limitations and lessons

- **n=2 at most** for our own devices; we have not shown transfer to a phone or watch we recorded
  ourselves. RecoFit's 94 subjects is our body-variability evidence, not our own hardware.
- **Orientation-sensitive:** a deployed model must be worn the way its training data was recorded.
- Static and posture-only classes are not solved, and we know why.
- PTX is slow rehabilitation movement and RecoFit is gym exercise; neither is cheer or explosive
  athletic movement.
- Repetition counting is not validated against a known rep count.

The lesson we would carry forward: the most valuable thing we produced was not a model, it was the
leak measurement. A number that looks excellent is usually answering a different question than the one
you asked.
