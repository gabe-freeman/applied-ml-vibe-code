# Exercise recognition from one arm-worn sensor

CS 4320 (Applied Machine Learning) — Gabe Freeman & Garrett Woodhouse

**Question:** from one sensor on the forearm (accelerometer + gyroscope, the signals a smartwatch
measures), can a model name the exercise someone is doing, for a person it has never seen?

**Data:** [RecoFit](https://github.com/microsoft/Exercise-Recognition-from-Wearable-Sensors)
(Microsoft Research, Morris et al., CHI 2014): 94 people, 78 hours of recordings, one armband sensor
on the forearm, 50 Hz. The sensor stays in the same place for every exercise, so all results compare
like with like.

## How to run it

```bash
pip install -r requirements.txt
bash scripts/download_data.sh          # RecoFit, 1.56 GB
jupyter nbconvert --to notebook --execute --inplace exercise_recognition.ipynb   # ~8 min
```

| File | What it is |
|---|---|
| [`exercise_recognition.ipynb`](exercise_recognition.ipynb) | The whole project in order: data, features, how we test, results |
| [`exrec.py`](exrec.py) | Shared code: loading, features, label groups, evaluation, saving |
| `results/*.json` | Every number the notebook reports, written by the notebook |
| `figures/` | Charts written by the notebook |
| [`docs/WATCH_PROTOCOL.md`](docs/WATCH_PROTOCOL.md) | How to record our own data for a live demo |
| [`docs/AI_USAGE.md`](docs/AI_USAGE.md) | How we used AI, and the mistakes we caught |

## Method

1. Cut each recording into **2-second windows, 1 second apart**. At most 15 windows per person per
   label, and only labels done by at least 6 people (63 labels, 28,786 windows).
2. Turn each window into **80 features**: per-signal statistics, plus frequency-band energy and
   repetition regularity of each sensor's overall signal strength.
3. **Random forest**, tested with **10 folds split by person**: every test fold holds only people the
   model never trained on.
4. Sort labels into **active** exercises (48), **static** holds and stretches (9), and **not exercise**
   (6: device on table, tapping the device, rest...), and report each group.

## Results

All numbers come from the notebook and are saved in `results/`.

| What | Value |
|---|---|
| Chance, 63 labels | 1.6% |
| **Overall, split by person, all 63 labels** | **66.9%** (macro F1 0.63) |
| Same model, random split of windows (leaky) | 86.8% |
| Active-exercise windows, same model | 69.2% |
| Static holds and stretches, same model | 55.2% |
| **Model trained on active exercises only (48 labels)** | **71.3%** (macro F1 0.69, chance 2.1%) |

**The limit.** An accelerometer and gyroscope only measure motion and the arm's angle to gravity.
Repeated exercises (jumping jacks 99%, shoulder press 94%) and holds with one fixed pose (plank 90%)
are recognised. Stretches and rest are not (static stretch 9–12%, rest 7%, repetitive stretching 3%):
the arm barely moves and the pose differs from person to person, so the sensor has nothing
consistent to see. A better model on the same two signals cannot fix that.

**The leak.** A random split puts overlapping windows from the same recording in both training and
test, so it scores 86.8%: about 20 points of that is memory, not recognition.
