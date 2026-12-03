# What this project actually does (plain language)

Read this before the presentation. No jargon that isn't defined.

## The one-sentence version

We point a motion sensor at a person exercising and ask a model to name the exercise — and the whole
point of the project is that we measured how well it works **on people the model has never met**,
instead of the flattering number you get from a careless split.

## Why that's a project at all

Anyone can get 99% accuracy on this task in ten minutes. You record five minutes of squats and five
minutes of sit-ups, chop the recording into overlapping two-second chunks, shuffle the chunks, and
train. The model scores ~99% and has learned nothing, because every test chunk is half-overlapping
with a training chunk from the same person doing the same set. It's like testing a student on
questions they've already seen, with the answers slightly altered.

So the interesting question isn't "can we classify exercises". It's "**how much of that 99% is real?**"

## What we did, in order

![pipeline](figures/00_pipeline.png)

1. **Get data.** Two public datasets, so we didn't need to record anything ourselves:
   - Physical Therapy Exercises: 5 people, 8 exercise classes, sensors on the body.
   - RecoFit (Microsoft Research): 94 people, 63 activity classes, one wrist sensor.
2. **Chop it into windows.** 2 seconds of sensor data at a time, moving forward 1 second. A 4-minute
   recording becomes about 200 windows.
3. **Turn each window into numbers.** Not the raw signal, but 80 summary numbers per window: how much
   the signal wobbles, how violent the movement is, what frequencies dominate, how periodic it is.
   This is "feature engineering" and it's where most of the skill lives.
4. **Train a classifier** (RandomForest) to map those 80 numbers to an exercise name. Always compare
   against a dummy model that guesses the most common class — if you don't beat the dummy, you have
   nothing.
5. **Evaluate the honest way:** hold out entire *people*. Train on subjects 1–4, test on subject 5.
   Repeat so each person is the test subject once. The model has never seen that body, that watch
   placement, that movement style.

## The three numbers that matter

![leak](figures/01_the_leak.png)

- **0.125** — random guessing across 8 classes. This is the floor. Any claim must be far above it.
- **0.643** — our honest result: on a person the model never saw, it names the right exercise about
  **64% of the time**. Roughly five out of eight. That's real signal, not magic.
- **0.9875** — the same model, same features, if you split the windows randomly instead of by person.
  It looks near-perfect. It is measuring memorisation.

The 34-point gap between the last two is the finding. It's not a bug we fixed; it's a trap we measured
and then refused to fall into.

## What the model is good at, and what it can't do

![per class](figures/05_per_class.png)

On RecoFit (94 people, 63 classes, 1.6% chance), we get **66%** correct on unseen people. But look at
the split:

- **Works:** Jumping Jacks 0.984, Shoulder Press 0.949, Kettlebell Swing 0.90, Overhead Triceps 0.909.
- **Fails:** Static Stretch 0.101, Rest 0.067, Repetitive Stretching 0.014. These have almost no motion,
  so there is nothing for the features to grab. (Note "Device on Table" scores 0.943 — the sensor
  lying still is trivially recognisable, which is itself evidence the model keys on motion signature.)

That's the honest interpretation: **the model learns motion, not posture.** Any exercise where the
signal is "holding a position" is basically invisible to it. We can explain *why* it fails, which is
worth more than pretending it doesn't.

## Three things a reviewer will poke at, and the answers

**"Isn't 64% bad?"** It's per two-second window, across 8 unseen people's body types, with 12.5% as
chance. If you let the model answer only when it's confident, accuracy climbs:

![abstention](figures/04_abstention.png)

Answering only its most confident 20% of windows, it is **90% right**. So the product framing is "a
classifier that abstains when unsure", not "a classifier that is always right".

**"Does it break if the phone is upside down?"** Yes, and we measured it:

![orientation](figures/03_orientation.png)

Rotating the sensor costs 23 points (0.64 → 0.41). We can recover most of that by rotating each window
into a gravity-aligned frame (0.50), and a fully rotation-invariant feature set is perfectly stable at
0.50 — but invariance costs accuracy, because orientation itself is informative. **We report the
trade-off rather than claiming a free win.**

**"Why longer or shorter windows?"** We swept it: 1 s = 0.586, 2 s = 0.643, 3 s = 0.667. Longer is
better, but the 2→3 s gain is within one fold's noise, so we call it a weak preference.

![windows](figures/02_window_length.png)

## Where the sensors actually were (and what that means for a watch)

This matters, because "sensor data" is meaningless without knowing where the sensor sits.

The Physical Therapy dataset used **two different setups**, and the same unit number is a different
body part in each (paper Figure 4):

| Unit | Leg exercises | Arm exercises |
|---|---|---|
| 1 | right shin | hip |
| 2 | left shin | forearm |
| 3 | left thigh | upper arm |
| 4 | right thigh | shoulder |
| 5 | chest | chest |

Three things follow:

1. **There is no wrist sensor in PTX.** The closest thing to a watch is the forearm unit. That is why
   RecoFit — a real wrist-worn device — is the better proxy for any watch-based claim, and why our own
   Apple Watch recordings are the only genuine test.
2. **We checked whether that difference was cheating for us.** Because arm and leg exercises used
   different setups, the model could in principle be recognising "which setup" instead of "which
   movement". Unit 5 is the chest in both, so it is the clean control: chest-only scores **0.632**
   against **0.643** for all five units. The confound is worth about one point, so the movement signal
   is real.
3. **The forearm is a decent but not great stand-in.** On the arm exercises only (3 classes, so 33% is
   chance), the forearm unit scores **0.710** while the upper arm scores 0.892.

If someone asks "would this work on my watch", the honest answer is: probably yes for big, repeating
movements, we have not tested it, and the forearm result suggests it will be weaker than our headline
because a watch moves differently from a chest or thigh sensor.

## Glossary, because the talk is peer-graded

| Term | What it means here |
|---|---|
| **Window** | One 2-second slice of sensor data treated as one example |
| **Feature** | A number summarising a window (mean, spread, dominant frequency, periodicity…) |
| **GroupKFold by subject** | Splitting so all of a person's data lands on one side — train or test, never both |
| **LOSO** | Leave-one-subject-out: the extreme version, one person held out per fold |
| **Dummy baseline** | A model that always predicts the most common class; the bar you must clear |
| **Chance** | 1 ÷ number of classes; 0.125 for 8 classes, 0.016 for 63 |
| **Recall** | Of all windows that really were exercise X, what share did we call X |
| **Coverage** | The share of windows the model chooses to answer instead of abstaining |
| **Leakage** | Information from the test set sneaking into training, which inflates the score |

## What we do *not* claim

- That it works on our own Apple Watches — not tested yet.
- That repetition counting works — never validated against a known rep count.
- That it works for cheer or explosive athletic movement — both public datasets are calmer than that.
- That 0.64 is product-grade. It's a window-level research result with a stated abstention strategy.

If someone asks something we didn't test, the correct answer is "we didn't test that, here's what we'd
expect and why" — which is a better answer than improvising a number.
