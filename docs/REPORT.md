# Exercise recognition from wearable inertial sensors — project report

**CS 4320 Applied Machine Learning, Fall 2026 — Gabe Freeman & Garrett**
**Code:** https://github.com/gabe-freeman/applied-ml-vibe-code (private repo — access on request)

## Problem and motivation

Wearable sensors can measure movement, but turning that into "which exercise is this person doing?"
is a supervised classification problem with a specific trap: if you split recordings randomly, nearly
identical overlapping windows land in both train and test, and the model appears excellent while
learning nothing about people. We set out to measure how good the task really is on **people the model
has never seen**, and to state the answer alongside a naive baseline rather than instead of one.

The project began as a Magic: The Gathering price predictor and was abandoned after measuring that the
target was a random walk — a 30-day forecast missed by 10.09 percentage points against 10.30 for
predicting no change, i.e. a 2% edge — and that 75% of day-to-day prices never move with a trailing-to-
forward 7-day correlation of −0.009. A negative result we could measure was worth more than a positive
claim we could not defend, so we changed problems rather than present the first one.

## Data

Two public datasets, both downloaded by a pinned script:

| Dataset | Subjects | Classes | Sensors | Rate |
|---|---|---|---|---|
| Physical Therapy Exercises (Yurtman & Barshan, 2014) | 5 | 8 | 5× XSens MTx (acc, gyro, mag) | 25 Hz |
| RecoFit / Exercise Recognition from Wearable Sensors (Morris et al., CHI 2014) | 94 | 63 usable | 1 wrist unit (acc, gyro) | 50 Hz |

## Design

Windows of 2 s with a 1 s hop → 80 features per window (per-axis mean, std, range, jerk, outlier
fraction, zero-crossings; per-sensor magnitude statistics; FFT band energies; dominant frequency;
autocorrelation peak and lag as a repetition-periodicity proxy) → RandomForest / logistic regression /
dummy baseline. Evaluation is `GroupKFold` by subject, so every fold tests on people the model never
trained on, with an assertion that train and test subject sets are disjoint. The random-window split is
kept in the code as a function named `demonstrate_leak`, whose output is explicitly labelled as not a
generalisation estimate.

## Results

| Setting | Accuracy |
|---|---|
| Dummy baseline / chance | 0.125 |
| Physical Therapy, random window split (**leaky**) | 0.9875 |
| Physical Therapy, leave-one-subject-out | **0.643 ± 0.043** |
| RecoFit (94 subjects, 63 classes, chance 1.6%), LOSO | **0.660 ± 0.029** |
| Window 1 s / 2 s / 3 s | 0.586 / 0.643 / 0.667 |

**The central finding is the gap:** the same features and model score 0.9875 under a random split and
0.643 on unseen people — a 34-point inflation from overlapping windows alone.

Sub-analyses, all measured:
- **Channel honesty:** a magnetometer adds 3.3 points (0.643 → 0.675), and consumer devices lack a
  usable one indoors, so it is excluded from the headline.
- **Scaler leakage:** fitting standardisation on all data vs inside each fold gave 0.419 vs 0.419 —
  the classic bug, checked, no effect here.
- **Orientation:** rotating test windows costs 23 points (0.643 → 0.411). Gravity alignment recovers it
  to 0.500, and a fully rotation-invariant feature set is stable at 0.505. Invariance is bought with
  accuracy, because device orientation itself carries signal.
- **Decision level:** per-window 0.645, majority vote over 9 windows 0.665, one decision per 4-minute
  session 0.690.
- **Abstention:** at a 0.8 confidence threshold the model answers 20.8% of windows at 89.7% accuracy.

**Mechanism, not just numbers:** dynamic classes transfer well (Jumping Jacks 0.98 recall, Shoulder
Press 0.95, Kettlebell Swing 0.90) while posture-only classes collapse (Static Stretch 0.12, Rest 0.09).
The features capture periodic motion, not posture, so an exercise with no movement signature cannot
transfer across body types.

## AI tool usage

A planner/implementer/verifier split. One agent produced a written plan in read-only mode; a second
implemented it; the orchestrator verified independently and re-ran every load-bearing claim. Two AI
errors were caught and corrected with measurements rather than assertions: a claimed 86.8% group-
homogeneity figure that was actually 71.8%, and a magnetometer-dependent headline that fell from 0.675
to 0.643 once consumer-realistic channels were used. Every number in this report traces to a JSON file
in `results/` (see `CLAIMS.md`).

## Limitations and lessons

- **n=2 at most** for our own devices; we have not shown transfer to a phone or watch we recorded
  ourselves. RecoFit's 94 subjects is our body-variability evidence, not our own hardware.
- Static and posture-only classes are not solved, and we know why.
- PTX is slow rehabilitation movement and RecoFit is gym exercise; neither is cheer or explosive
  athletic movement, so the domain is adjacent rather than identical.
- Repetition counting is not validated against a known rep count.

The lesson we would carry forward: the most valuable thing we produced was not a model, it was the
leak measurement. A number that looks excellent is usually answering a different question than the one
you asked.
