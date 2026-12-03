"""Shared code for the exercise-recognition notebook (RecoFit, one arm-worn sensor).

The notebook calls these so each step is written once:

  1. Loading      recofit_inventory(), load_recofit()
  2. Features     window_features()  (one 2 s window -> one feature vector)
  3. Label groups label_group()  (active exercise / static hold or stretch / not exercise)
  4. Evaluation   subject_cv()  (folds split by person)  and  leaky_random_split()
  5. Saving       save_result()  (every reported number goes to results/<name>.json)
"""
from __future__ import annotations

import json
import os
import pickle

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")
RECOFIT_MAT = os.path.join(DATA, "recofit_singleonly.mat")
RECOFIT_CACHE = os.path.join(DATA, "recofit_features.pkl")
SEED = 42
FS = 50.0                 # RecoFit sampling rate (Hz)
WIN_S, HOP_S = 2.0, 1.0   # 2 s windows, 1 s apart


# ============================================================ 1. loading
def _read_mat():
    import scipy.io as sio
    if not os.path.exists(RECOFIT_MAT):
        raise FileNotFoundError(f"{RECOFIT_MAT} missing. Run: bash scripts/download_data.sh")
    d = sio.loadmat(RECOFIT_MAT, squeeze_me=False, struct_as_record=False)
    names = [str(a[0]) for a in d["exerciseConstants"][0, 0].activities.ravel()]
    return d["subject_data"], names


def _recordings(sd, names):
    """Yield (person index, label, acc array, gyro array) for every usable recording."""
    for i in range(sd.shape[0]):
        for j in range(sd.shape[1]):
            cell = sd[i, j]
            if cell is None or np.size(cell) == 0:
                continue
            for rec in np.asarray(cell).ravel():
                try:
                    acc = np.asarray(rec.data[0, 0].accelDataMatrix, dtype=float)
                    gyr = np.asarray(rec.data[0, 0].gyroDataMatrix, dtype=float)
                except Exception:
                    continue
                if acc.ndim != 2 or acc.shape[1] < 4 or acc.shape[0] < 2:
                    continue
                yield i, names[j], acc, gyr


def recofit_inventory():
    """How much raw data the file holds: people, recordings, hours, minutes per label."""
    sd, names = _read_mat()
    people, n_rec, minutes = set(), 0, {}
    for i, label, acc, _ in _recordings(sd, names):
        dur = acc[-1, 0] - acc[0, 0]          # column 0 is a timestamp in seconds
        people.add(i); n_rec += 1
        minutes[label] = minutes.get(label, 0.0) + dur / 60
    return {"people": len(people), "recordings": n_rec, "labels_in_file": len(names),
            "labels_with_data": len(minutes), "hours": round(sum(minutes.values()) / 60, 1),
            "minutes_per_label": {k: round(v, 1) for k, v in sorted(minutes.items(), key=lambda t: -t[1])}}


def load_recofit(max_per_person_label=15, min_people_per_label=6):
    """RecoFit -> feature matrix X, labels y, person ids g.

    2 s windows, 1 s apart, on the arm sensor's accelerometer + gyroscope. At most
    `max_per_person_label` windows per (person, label), so one long recording can't dominate;
    only labels performed by at least `min_people_per_label` people are kept. Features are cached
    in data/ because reading the 1.56 GB file takes a while.
    """
    if os.path.exists(RECOFIT_CACHE):
        with open(RECOFIT_CACHE, "rb") as fh:
            return pickle.load(fh)
    sd, names = _read_mat()
    win, hop = int(WIN_S * FS), int(HOP_S * FS)
    X, y, g, taken, people = [], [], [], {}, {}
    for i, label, acc, gyr in _recordings(sd, names):
        if acc.shape[0] < win or taken.get((i, label), 0) >= max_per_person_label:
            continue
        n = min(acc.shape[0], gyr.shape[0])
        sig = np.hstack([acc[:n, 1:4], gyr[:n, 1:4]])      # column 0 is a timestamp
        for st in range(0, n - win + 1, hop):
            if taken.get((i, label), 0) >= max_per_person_label:
                break
            X.append(window_features(sig[st:st + win])); y.append(label); g.append(f"person_{i}")
            taken[(i, label)] = taken.get((i, label), 0) + 1
            people.setdefault(label, set()).add(i)
    X, y, g = np.vstack(X), np.array(y), np.array(g)
    keep = [c for c, s in people.items() if len(s) >= min_people_per_label]
    mask = np.isin(y, keep)
    out = (X[mask], y[mask], g[mask])
    os.makedirs(DATA, exist_ok=True)
    with open(RECOFIT_CACHE, "wb") as fh:
        pickle.dump(out, fh)
    return out


# ============================================================ 2. features
def window_features(x, fs=FS):
    """One window (n_samples, 6 channels: acc x/y/z, gyro x/y/z) -> 80 features.

    Per channel (9 each): mean, std, min, max, range, median, mean |change|,
    share of samples beyond 1 std, zero-crossing rate.
    Per sensor, on the vector length (13 each): 5 stats, 5 FFT band energies
    (0-1-2-4-8-16 Hz), dominant frequency, and the autocorrelation peak + lag between
    0.3 and 2 s (how regular the repetitions are).
    """
    f, n = [], x.shape[0]
    for j in range(x.shape[1]):
        v = x[:, j]; sd = v.std() + 1e-9
        f += [v.mean(), sd, v.min(), v.max(), np.ptp(v), np.median(v),
              np.mean(np.abs(np.diff(v))), np.mean(np.abs(v - v.mean()) > sd),
              np.sum(np.diff(np.signbit(v - v.mean())) != 0) / n]
    for grp in ((0, 1, 2), (3, 4, 5)):
        m = np.linalg.norm(x[:, list(grp)], axis=1)
        f += [m.mean(), m.std(), m.max(), m.min(), np.mean(np.abs(np.diff(m)))]
        power = np.abs(np.fft.rfft(m - m.mean())) ** 2
        fr = np.fft.rfftfreq(n, 1 / fs); tot = power.sum() + 1e-12
        f += [power[(fr >= lo) & (fr < hi)].sum() / tot
              for lo, hi in [(0, 1), (1, 2), (2, 4), (4, 8), (8, 16)]]
        f += [fr[power.argmax()]]
        ac = np.correlate(m - m.mean(), m - m.mean(), "full")[n - 1:]
        ac = ac / (ac[0] + 1e-12)
        lo, hi = int(0.3 * fs), int(2.0 * fs); seg = ac[lo:hi]
        f += [seg.max(), (lo + seg.argmax()) / fs]
    return np.nan_to_num(np.array(f, dtype=float))


# ============================================================ 3. label groups
NOT_EXERCISE = {"Device on Table", "Non-Exercise", "Tap Left Device", "Tap Right Device",
                "Arm Band Adjustment", "Rest"}
STATIC_OR_STRETCH = {"Plank", "Side Plank Left side", "Side Plank Right side", "Wall Squat",
                     "Power Boat pose", "Static stretch", "Static Stretch (at your own pace)",
                     "Dynamic Stretch (at your own pace)", "Repetitive Stretching"}


def label_group(label):
    """'active' = a repeated exercise movement; 'static' = a hold or a stretch; 'not exercise'."""
    if label in NOT_EXERCISE:
        return "not exercise"
    if label in STATIC_OR_STRETCH:
        return "static"
    return "active"


# ============================================================ 4. evaluation
def make_model():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=SEED)


def subject_cv(X, y, groups, n_splits=10):
    """Cross-validation where every test fold holds only people the model never trained on.
    Returns a result dict and the out-of-fold prediction for every window."""
    preds, dummy, accs = np.empty(len(y), dtype=object), np.empty(len(y), dtype=object), []
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        assert not (set(groups[tr]) & set(groups[te])), "a person is in both train and test"
        preds[te] = make_model().fit(X[tr], y[tr]).predict(X[te])
        dummy[te] = DummyClassifier(strategy="most_frequent").fit(X[tr], y[tr]).predict(X[te])
        accs.append(accuracy_score(y[te], preds[te]))
    n_classes = len(set(y))
    res = {"evaluation": f"split by person, {n_splits} folds", "model": "random forest",
           "n_windows": int(len(y)), "n_people": len(set(groups)), "n_classes": n_classes,
           "accuracy": round(float(np.mean(accs)), 4), "accuracy_std": round(float(np.std(accs)), 4),
           "macro_f1": round(float(f1_score(y, preds, average="macro")), 4),
           "dummy_accuracy": round(float(accuracy_score(y, dummy)), 4),
           "chance": round(1.0 / n_classes, 4)}
    return res, preds


def leaky_random_split(X, y, repeats=2):
    """The WRONG way, on purpose: random 5-fold split of windows, ignoring who they came from.
    Overlapping windows of the same recording land in train and test, so this measures memory."""
    accs = [accuracy_score(y[te], make_model().fit(X[tr], y[tr]).predict(X[te]))
            for seed in range(repeats)
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)]
    return {"labelled": "LEAKY random-window split (not a generalisation estimate)",
            "accuracy": round(float(np.mean(accs)), 4), "accuracy_std": round(float(np.std(accs)), 4)}


# ============================================================ 5. saving
def save_result(name, payload):
    """Write results/<name>.json."""
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, f"{name}.json"), "w") as fh:
        json.dump({**payload, "source": "exercise_recognition.ipynb", "seed": SEED}, fh, indent=1)
    return payload
