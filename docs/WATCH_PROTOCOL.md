# Apple Watch recording protocol (for Gabe and Garrett)

Goal: a small, honest transfer test — does a model trained on public wrist-worn data work on **our**
watch, on **our** bodies? This is not a generalisation study. n=2, and we say so on the slide.

## Setup (once per watch)

1. Install **Sensor Logger** (free, App Store) on the iPhone that is paired to the watch.
2. Open the iPhone **Watch** app → scroll to Sensor Logger → install it on the watch.
   The app logs accelerometer and gyroscope on iPhone, iPad and Apple Watch; we want the **watch**.
3. In Sensor Logger settings: enable **Accelerometer** and **Gyroscope** only. Turn off GPS, audio,
   camera and Bluetooth — they add noise and file size and we do not use them.
4. Set the sampling rate as high as the app allows (50 Hz matches RecoFit; anything ≥25 Hz is usable,
   and we record the actual rate so the pipeline can resample rather than assume).
5. Wear the watch the same way for every recording — same wrist, same position above the wrist bone.
   Consistency matters more than which position you pick, because the features depend on the sensor's
   angle to gravity: RecoFit was recorded with the armband on the forearm, so wear the watch the same way.

## What to record

Four exercises, chosen because they exist in the public RecoFit labels so the classes line up:

| # | Exercise | Label to use |
|---|---|---|
| 1 | Bodyweight squat | `squat` |
| 2 | Jumping jack | `jumping_jack` |
| 3 | Sit-up | `situp` |
| 4 | Walking lunge | `lunge` |

**Per exercise: 3 sets of 30–45 seconds at a steady pace.** Rest ~60 s between sets and **stop the
recording between sets** — one file per set, so we get clean segments with no transitions.

Target: 2 people × 4 exercises × 3 sets = **24 short clips**. Roughly 10 minutes each, once setup is done.

Rules that make the data usable:
- **One file per set.** Start the recording, perform the set, stop it. No "I'll trim it later".
- **Same pace within a set.** Do not speed up at the end; we are testing recognition, not fitness.
- **Note the actual rep count** for each set in the manifest below — it is the only way to validate
  repetition counting, and we currently have no validated rep counter.
- **Do not skip the rest clip** if you have time: 30 s standing still is the "none of the above" class,
  and rest is one of the labels the model finds hardest.

## Naming and export

Name each export `<person>_<exercise>_<set>.csv`, e.g. `gabe_squat_1.csv`, `garrett_lunge_3.csv`.
Export as CSV from the app (it can zip multiple recordings), then put everything in:

```
~/workspace/exercise-recognition/data/watch/
    gabe_squat_1.csv
    gabe_squat_2.csv
    ...
    manifest.csv
```

## Manifest (fill this in — it is the labels, and without it the data is useless)

```csv
file,person,exercise,set,reps,watch_wrist,sampling_hz,notes
gabe_squat_1.csv,gabe,squat,1,,right,,
gabe_squat_2.csv,gabe,squat,2,,right,,
garrett_squat_1.csv,garrett,squat,1,,right,,
```

## What happens next (not yours to do)

I will write an ingest script that reads the app's CSV export, resamples to a common rate, applies the
same windowing and feature extraction as the public-data pipeline, and evaluates the frozen model on
your clips **without retraining** — because retraining on two people and then testing on the same two
people would be the exact leakage mistake this project is about. The honest number is "how well does a
model trained on strangers do on us", reported per person and per exercise.

If it transfers badly, that is a finding, not a failure: it would mean wrist placement and body
differences matter more than class identity, which is a defensible conclusion and a good Q&A answer.
