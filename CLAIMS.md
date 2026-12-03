# Claims ledger

Rule: a number may appear on a slide only if it appears here with the file that produced it.
Anything not in this table is not a claim. Every file below is written by `02_evaluation.ipynb`.

Unless noted: Physical Therapy Exercises (PTX) dataset, leave-one-subject-out (unseen people),
accelerometer + gyroscope only, all 5 sensor units pooled, RandomForest(300), seed 42.
Chance = 0.125, dummy baseline = 0.125.

| Claim | Value | Source file |
|---|---|---|
| Random-split inflation (labelled leaky) | 0.988 | `results/leak_demo_random_split.json` |
| Accuracy on unseen people, 2 s windows | **0.643 ± 0.043** | `results/e2_window_2s.json` |
| Logistic regression, same setup | 0.419 ± 0.013 | `results/e1_logreg_2s.json` |
| Window 1 s / 3 s | 0.587 / 0.666 | `results/e2_window_1s.json`, `results/e2_window_3s.json` |
| With magnetometer / acc only | 0.669 / 0.577 | `results/channels.json` |
| One sensor unit only: mean, range | 0.692, 0.590–0.835 | `results/e7_per_unit.json` |
| Placement-clean unit only (u5 = chest in both configurations) | 0.644 | `results/e7_per_unit.json` |
| PTX unit body placements | documented in paper Fig. 4 (two configurations) | `README.md`, section Data |
| Scaler fitted globally vs in-fold (logistic regression) | 0.419 vs 0.419 | `results/scaler_leak.json` |
| Trained upright, tested rotated | 0.145 | `results/e3_train_upright_test_rotated.json` |
| Trained and tested rotated | 0.410 | `results/e3_random_rotation.json` |
| Magnitude-only features (any rotation) | 0.390 | `results/e3_invariant_features_upright.json` |
| Gravity-aligned: upright / train upright, test rotated / both rotated | 0.594 / 0.425 / 0.501 | `results/e6_gravity_*.json` |
| Fully rotation-invariant (any rotation) | 0.509 | `results/e6_yawfree_*.json` |
| Majority vote over 9 windows | 0.664 | `results/e4_segment_level.json` |
| One decision per recording | 0.691 | `results/e4_segment_level.json` |
| 89.8% accuracy at 20.9% coverage | 0.898 / 0.209 | `results/e5_reject_curve.json` |
| 73.5% accuracy at 68.7% coverage | 0.735 / 0.687 | `results/e5_reject_curve.json` |
| RecoFit, 94 subjects, 63 classes, subject-grouped 10-fold | 0.669 ± 0.032 | `results/recofit.json` |
| RecoFit logistic regression / leaky random split | 0.651 / 0.868 | `results/recofit.json` |
| RecoFit per-class recall | e.g. Jumping Jacks 0.99, Rest 0.07 | `results/recofit_perclass.json` |
| RecoFit chance | 0.016 | 1/63 |
| Sensor unit identifiable from a window | 87.0% (chance 20%) | `01_data_and_features.ipynb`, section 6 |

**Caution on the per-unit rows.** For units 1–4 the body location differs between the leg and arm
configurations, so class identity is confounded with sensor location and those numbers are inflated —
u3's 0.832 is not evidence that the thigh is the best sensor. **Only the chest (u5, 0.632) is
placement-clean**, and only it should be quoted as evidence.

## Claims we are NOT making

- That this transfers to Gabe's or Garrett's Apple Watch or phone. Not tested yet (see
  `docs/WATCH_PROTOCOL.md`).
- That repetition counting works. The autocorrelation feature exists; it has never been validated
  against a known rep count.
- That this works for cheer or explosive movements. PTX is slow rehab movement; RecoFit is gym
  exercise. Neither is cheer.
- That 0.643 is a product-grade accuracy. It is per 2-second window; see the coverage table for the
  product-honest framing.
- That any PTX sensor was worn on a wrist, or that the per-unit ranking means one body position is
  intrinsically best. Units 1–4 sit on a different body part in the leg configuration than in the arm
  configuration, so their per-unit scores are confounded with location; only unit 5 is placement-clean.
