# Prototype log — night of 2026-12-02

> **Historical log.** The numbers below are from the first prototype scripts, which have since been
> replaced by `01_data_and_features.ipynb` and `02_evaluation.ipynb`. Current numbers are in `README.md`
> and `CLAIMS.md`.

Purpose: decide whether the pivot is viable *before* committing to it, and record what was measured
rather than what was assumed.

## 1. Why the previous project died (measured, not felt)

Garrett's deployed MTG price predictor reported, on its own test period, a 30-day forecast averaged
miss of 10.09 percentage points against **10.30 for predicting no change at all** — a 2% edge. Its
fair-value model had a median error of 42.4%, and only 30.7% of cards within ±25%. Ablations showed
artist and tournament-play features moved log R² from 0.641 to 0.657. Nothing there supports a
confident claim, which is why we scrapped it.

An independent audit of MTGJSON daily prices (2026-11-26, 89 days, 1,448,888 seven-day return pairs)
agreed: 75% of day-to-day observations never change, correlation between the trailing and next
7-day return is -0.009, and a fitted momentum model is 0.9% *worse* than assuming no change.

## 2. Data availability check for the pivot

| Candidate | Verdict |
|---|---|
| Physical Therapy Exercises (5 subjects) | available, 124 MB, 25 Hz, clean text files |
| RecoFit (94 subjects, 75 activities) | available, 1.56 GB LFS, 50 Hz |
| UCI HAR (30 subjects) | available, but the task is 6 daily activities, not exercises |
| MotionSense (24 subjects) | available, daily activities only |
| Own phone recordings at practice | 10 minutes of data, tomorrow morning |

The pivot does not depend on collecting our own data, which removes the main schedule risk. Our own
recordings become a robustness test, not the dataset.

## 3. Baseline result before any tuning — Physical Therapy dataset

43,770 windows (2 s, 1 s hop), 120 features, 8 exercise classes, 5 subjects.

| Split | LogReg | RandomForest |
|---|---|---|
| Random window split | 0.622 ± 0.003 | **0.999 ± 0.000** |
| Leave-one-subject-out | 0.500 ± 0.046 | **0.675 ± 0.041** |

Macro F1 (RF, LOSO) 0.674. Per-subject LOSO accuracy: 0.661 / 0.724 / 0.620 / 0.720 / 0.651.

**The finding we will present:** the leaky split reports 99.9%. The honest split reports 67.5% on
people the model has never seen. The same features, the same model, one decision different.

Per-class recall (RF, LOSO): e4 0.914, e2 0.713, e3 0.688, e5 0.678, e7 0.675, e6 0.603,
e1 0.597, e8 0.535.

## 4. Open items

- RecoFit at 94 subjects: does 67.5% hold up, improve, or collapse at scale? (running)
- Repetition counting: is the autocorrelation peak usable as a rep counter? Not yet tested.
- Own recordings: does a model trained on public data transfer to a phone in a pocket?
