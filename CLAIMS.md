# Claims ledger

Rule: a number may appear on a slide only if it appears here with a file that produced it.
Anything not in this table is not a claim.

All rows are leave-one-subject-out (unseen people) on the Physical Therapy Exercises dataset,
accelerometer + gyroscope only (no magnetometer), RandomForest(300), seed 42. Chance = 0.125,
dummy baseline = 0.125.

| Claim | Value | Source file |
|---|---|---|
| Random-split inflation (labelled leaky) | 0.9875 | `results/leak_demo_random_split.json` |
| Honest subject-independent accuracy, 2 s windows | **0.643 ± 0.043** | `results/e2_window_2s.json` |
| Window 1 s | 0.586 ± 0.040 | `results/e2_window_1s.json` |
| Window 3 s | 0.667 ± 0.046 | `results/e2_window_3s.json` |
| Rotation robustness, raw features, rotated | 0.411 ± 0.034 | `results/e3_random_rotation.json` |
| Rotation-invariant magnitudes, upright | 0.390 ± 0.041 | `results/e3_invariant_features_upright.json` |
| Gravity-aligned, upright | 0.596 ± 0.035 | `results/e6_gravity_upright.json` |
| Gravity-aligned, rotated | 0.500 ± 0.029 | `results/e6_gravity_randomly_rotated.json` |
| Fully rotation-invariant (yaw collapsed) | 0.505 ± 0.027 | `results/e6_yawfree_upright.json` |
| Majority vote, k=9 | 0.665 | `results/e4_segment_level.json` |
| One decision per 4-minute session | 0.690 | `results/e4_segment_level.json` |
| 89.7% accuracy at 20.8% coverage | 0.897 / 0.208 | `results/e5_reject_curve.json` |
| 73.6% accuracy at 68.5% coverage | 0.736 / 0.685 | `results/e5_reject_curve.json` |
| Magnetometer ablation (all 9 channels) | 0.675 ± 0.040 | `PROTOTYPE.md` §5 / `ablation_ptx.py channels` |
| acc+gyro ablation | 0.642 ± 0.044 | `ablation_ptx.py channels` |
| acc only ablation | 0.573 ± 0.042 | `ablation_ptx.py channels` |
| Scaler fitted globally vs in-fold | 0.419 vs 0.419 | `ablation_ptx.py leak` |
| Chest-only, fixed placement (8 classes) | 0.632 ± 0.067 | `results/unit_ablation.json` |
| Per-unit: u3 thigh/upper-arm | 0.832 | `results/unit_ablation.json` |
| Per-unit: u2 shin/forearm | 0.707 | `results/unit_ablation.json` |
| Per-unit: u1 shin/hip | 0.630 | `results/unit_ablation.json` |
| Per-unit: u4 thigh/shoulder | 0.577 | `results/unit_ablation.json` |
| Forearm unit on arm exercises only (3 classes, chance 0.33) | 0.710 | `results/unit_ablation.json` |
| RecoFit, 94 subjects, 63 classes, LOSO | 0.660 ± 0.029 | `README.md` §5 / `prototype_recofit.py` |
| RecoFit random window split | 0.858 ± 0.005 | `README.md` §5 / `prototype_recofit.py` |
| RecoFit chance | 0.016 | 1/63 |

**Caution on the per-unit rows.** For units 1–4 the body location differs between the leg and arm
configurations, so class identity is confounded with sensor location and those numbers are inflated —
u3's 0.832 is not evidence that the thigh is the best sensor. **Only the chest (u5, 0.632) is
placement-clean**, and only it should be quoted as evidence.

## Claims we are NOT making

- That this transfers to Gabe's or Garrett's Apple Watch. Not tested yet (`E6` in the plan is the
  watch test; the `e6_*` files above are gravity alignment, not the watch).
- That repetition counting works. The autocorrelation feature exists; it has never been validated
  against a known rep count.
- That this works for cheer or explosive movements. PTX is slow rehab movement; RecoFit is gym
  exercise. Neither is cheer.
- That 0.643 is a product-grade accuracy. It is frame-level; see the coverage table for the
  product-honest framing.
