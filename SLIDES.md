# Presentation outline (draft for Gabe + Garrett, 2026-12-03)

Target: ~10 minutes, two presenters. Every number here appears in `CLAIMS.md` or the Kaggle notebook.
Rubric being targeted: question/goal, process/methodology (multiple model families, proper metrics),
findings, flow, language, visuals, presence, Q&A.

Rule for the build: one idea per slide, one chart per slide, no slide read aloud.

---

## 1. Title (15 s)
- Two projects, one thread: **what a model can and cannot learn from real data.**
- Names, course, date.

## 2. Kaggle — the question (45 s)
- Spaceship Titanic: predict `Transported`. Metric = accuracy. Classes balanced (50.4%), so the dummy
  baseline is 0.50 and accuracy is fair.
- The interesting part was not the model. It was what the data structure allowed.

## 3. Kaggle — the finding that shaped everything (60 s)
- `PassengerId` is `group_person`. 6,217 groups; **87.2% of groups share one label; 71.8% of
  passengers sit in such a group**; **55.3% are in single-member groups**.
- **0% of test groups appear in train** — so group features can't leak. That fact is what made them
  legitimate rather than cheating.
- Visual: bar chart of transported rate by group size, or the homogeneity split.

## 4. Kaggle — feature engineering (60 s)
- Domain recovery: `Deck → HomePlanet` (A/B/C/T ≈98% Europa, G ≈98% Earth, used only where missing);
  spending set to 0 where `CryoSleep` or child; missing `CryoSleep` → False only where spend > 0
  (119/217), otherwise stays "Unknown".
- Group features: group size, is-alone, leave-one-out mate aggregates.
- Visual: table of before/after, one example row.

## 5. Kaggle — model ladder and results (75 s)
- Dummy 0.50 → LogReg (C sweep, CV mean ± std) → RF / HistGB / XGB / LGBM → feature selection →
  RandomizedSearchCV → SHAP → final.
- CV ladder: Dummy **0.5036**, LogReg **0.7959**, RF(300) **0.8046**, HGB **0.8118**, XGB **0.8164**,
  LGBM **0.8122**, XGB tuned **0.8162**, LGBM tuned **0.8165**, soft vote **0.8138** (not promoted).
- Public LB for the six submissions: **0.79822, 0.80219, 0.80219, 0.80476, 0.80360, 0.80313**.
  All six beat the previous best 0.79471; best is tuned XGB at **0.80476**.
- **The slide worth having:** CV ranked tuned LGBM first (0.8165) but the LB preferred tuned XGB
  (0.80476 vs 0.80313). A ~0.001 CV gap did not order the models correctly. Say it — it is the same
  lesson as the exercise project's leak, in a different costume.
- Say plainly that the ensemble did not beat the best single model, so it was not promoted.

## 6. Kaggle — what didn't work (30 s)
- Whatever failed, named, with the number. Every project has one; saying it buys credibility.

## 7. The pivot (60 s) — strong slide, don't rush it
- Original open project: Magic card price prediction. Measured on its last 12 months: forecast miss
  **10.09 pts vs 10.30 for predicting no change**; **9.84** retrained monthly, beating "no change" in
  12/12 months; fair value median error **42.4%**. A real but small edge, because most card prices barely
  move — so we chose a problem where a model has more to learn.
- Teaching point: measure the edge over the naive baseline before deciding what a project is worth.

## 8. Exercise recognition — question and data (45 s)
- Can a classical pipeline recognise which exercise someone is doing from inertial sensors, and does
  it generalise to **people it has never seen**?
- Two public datasets: Physical Therapy (5 subjects, 8 classes, 25 Hz) and RecoFit (94 subjects, 63
  classes, 50 Hz, wrist-worn).

## 9. The leak, measured (60 s) — the centrepiece
- Same features, same RandomForest, one decision different:
  **random window split 0.988 vs leave-one-subject-out 0.643** — a **34-point** inflation.
- Cause: 2 s windows with a 1 s hop share half their samples with neighbours.
- Visual: two bars, 0.99 vs 0.64, chance line at 0.125.

## 10. What actually generalises (60 s)
- 0.643 ± 0.043 across 8 classes on unseen people (chance 0.125).
- One sensor at a time (a real single wearable): 0.59–0.84 depending on body position, 0.69 on average.
- RecoFit at 94 subjects: 0.663 across **63** classes (chance 0.016).
- Mechanism, not just a number: dynamic classes transfer (Jumping Jacks 0.99, Shoulder Press 0.94),
  static classes collapse (Static Stretch 0.09–0.12, Rest 0.07). **The model learns motion, not posture.**

## 11. Guardrails and robustness (75 s)
- Channel honesty: magnetometer contributed 2.6 points; consumer devices lack it, so the headline
  excludes it (0.663 → 0.643).
- Scaler fitted globally vs in-fold: 0.419 vs 0.419 — the classic leak, checked, zero effect.
- Orientation: trained as worn, tested rotated → **0.145**, near chance. Training on rotated data 0.410;
  gravity alignment 0.501; full invariance 0.509 and perfectly stable. **Invariance is bought with accuracy.**
- Product framing: at 20.8% coverage accuracy is 89.7%; one decision per recording is 0.691.

## 12. AI usage and rules of thumb (60 s) — required by the course
- Planner/implementer/verifier split: one agent planned, a second implemented, the orchestrator
  verified independently and re-ran every claim. A final review pass moved everything into two
  notebooks and caught that the rotation test had rotated the training data too (0.411 → 0.145 once
  measured as described).
- Two concrete corrections to AI output, with numbers: the orchestrator caught a wrong group-homogeneity
  figure (86.8% claimed vs 71.8% measured) and caught the magnetometer dependence (0.663 vs 0.643).
- Rules of thumb: front-load context; make the agent show a plan first; verify every number against
  the file that produced it; keep the model on the shortest possible leash.

## 13. Takeaways + close (45 s)
- A model that scores brilliantly can be measuring nothing (0.99 → 0.64).
- A negative result with numbers beats a positive claim without them (the MTG pivot).
- What we'd do next: Apple Watch recording, training on data worn the way the demo is used, repetition counting.

---

## Backup slides for Q&A

- **"Isn't 0.64 bad?"** Frame-level, 8 classes, unseen people; per-recording 0.691; 89.7% at 20.8%
  coverage. Chance is 0.125.
- **"Why not deep learning?"** Course scope; and the gap is data/placement, not architecture — the
  static-class failure is a feature problem (no motion signature), not a capacity problem.
- **"Mag netometer?"** Excluded from the headline precisely because devices lack it indoors; the 0.663
  number is reported only as an ablation.
- **"Different bodies?"** RecoFit's 94 subjects is our body-variability evidence; we have not tested
  Gabe's and Garrett's watches yet, and we say so.
- **"Isn't the Kaggle score mediocre?"** Where it sits, what the group features bought, and what we
  deliberately refused (pseudo-labelling / LB probing) because the graded artifact rewards honest
  methodology.
