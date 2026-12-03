"""Shared code for the exercise-recognition project.

Everything the notebooks and `evaluate.py` need lives here, so each step is written once:

  1. Loading      load_ptx(), load_recofit()
  2. Features     window_features()  (one 2 s window -> one feature vector)
  3. Orientation  random_rotation(), gravity_frame(), collapse_yaw()
  4. Evaluation   subject_cv()  (subject-grouped folds only)  and  leaky_random_split()
  5. Saving       save_result()  (every reported number goes to results/<name>.json)
"""
from __future__ import annotations

import glob
import json
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
PTX_DIR = os.path.join(DATA, "ptx")
RECOFIT_MAT = os.path.join(DATA, "recofit_singleonly.mat")
RECOFIT_CACHE = os.path.join(DATA, "recofit_features.pkl")
SEED = 42

ACC, GYR, MAG = ["acc_x", "acc_y", "acc_z"], ["gyr_x", "gyr_y", "gyr_z"], ["mag_x", "mag_y", "mag_z"]
PHONE_CHANNELS = ACC + GYR          # what a phone or watch actually measures (no magnetometer)


# ============================================================ 1. loading
def load_ptx(win_s=2.0, hop_s=1.0, channels=PHONE_CHANNELS, units=None, fs=25.0):
    """Physical Therapy Exercises dataset -> list of raw windows plus labels.

    Returns raw (list of (win, n_channels) arrays), y (exercise e1..e8), subject (s1..s5),
    unit (sensor unit u1..u5) and session (subject/exercise/unit = one continuous recording).
    """
    win, hop = int(win_s * fs), int(hop_s * fs)
    raw, y, subj, unit, sess = [], [], [], [], []
    paths = sorted(glob.glob(os.path.join(PTX_DIR, "s*", "e*", "u*", "test.txt")))
    if not paths:
        raise FileNotFoundError(f"No PTX data in {PTX_DIR}. Run: bash scripts/download_data.sh")
    for path in paths:
        s, e, u = path.split(os.sep)[-4:-1]
        if units is not None and u not in units:
            continue
        df = pd.read_csv(path, sep=";", skipinitialspace=True)
        df.columns = [c.strip().lstrip("﻿") for c in df.columns]
        x = df[channels].to_numpy(dtype=float)
        for st in range(0, x.shape[0] - win + 1, hop):
            raw.append(x[st:st + win])
            y.append(e); subj.append(s); unit.append(u); sess.append(f"{s}/{e}/{u}")
    return raw, np.array(y), np.array(subj), np.array(unit), np.array(sess)


def load_recofit(max_per_subject_class=15, min_subjects_per_class=6, fs=50.0):
    """RecoFit (Microsoft Research) -> feature matrix X, labels y, subject ids g.

    2 s windows / 1 s hop on wrist acc+gyro. At most `max_per_subject_class` windows per
    (subject, exercise) so one long recording can't dominate; only classes performed by at least
    `min_subjects_per_class` people are kept. Features are cached in data/ because loading the
    1.56 GB MAT file takes a few minutes.
    """
    if os.path.exists(RECOFIT_CACHE):
        with open(RECOFIT_CACHE, "rb") as fh:
            return pickle.load(fh)
    import scipy.io as sio
    win, hop = int(2.0 * fs), int(1.0 * fs)
    d = sio.loadmat(RECOFIT_MAT, squeeze_me=False, struct_as_record=False)
    sd = d["subject_data"]
    names = [str(a[0]) for a in d["exerciseConstants"][0, 0].activities.ravel()]
    X, y, g, subjects_per_class = [], [], [], {}
    for i in range(sd.shape[0]):
        for j in range(sd.shape[1]):
            cell = sd[i, j]
            if cell is None or np.size(cell) == 0:
                continue
            taken = 0
            for rec in np.asarray(cell).ravel():
                try:
                    acc = np.asarray(rec.data[0, 0].accelDataMatrix, dtype=float)
                    gyr = np.asarray(rec.data[0, 0].gyroDataMatrix, dtype=float)
                except Exception:
                    continue
                if acc.ndim != 2 or acc.shape[1] < 4 or acc.shape[0] < win:
                    continue
                n = min(acc.shape[0], gyr.shape[0])
                sig = np.hstack([acc[:n, 1:4], gyr[:n, 1:4]])      # column 0 is a timestamp
                for st in range(0, n - win + 1, hop):
                    X.append(window_features(sig[st:st + win], fs=fs))
                    y.append(names[j]); g.append(f"subject_{i}")
                    taken += 1
                    if taken >= max_per_subject_class:
                        break
                if taken >= max_per_subject_class:
                    break
            if taken:
                subjects_per_class.setdefault(names[j], set()).add(i)
    X, y, g = np.vstack(X), np.array(y), np.array(g)
    keep = [c for c, s in subjects_per_class.items() if len(s) >= min_subjects_per_class]
    mask = np.isin(y, keep)
    out = (X[mask], y[mask], g[mask])
    with open(RECOFIT_CACHE, "wb") as fh:
        pickle.dump(out, fh)
    return out


# ============================================================ 2. features
def window_features(x, fs=25.0, magnitude_groups=((0, 1, 2), (3, 4, 5)), per_axis=True):
    """One window (n_samples, n_channels) -> feature vector.

    per_axis:          9 statistics per channel (mean, std, min, max, range, median, mean |change|,
                       share of samples beyond 1 std, zero-crossing rate). Orientation-dependent.
    magnitude_groups:  channel index groups that form one sensor (e.g. acc x/y/z). For each group,
                       the vector length over time gives 13 rotation-invariant features: 5 stats,
                       5 FFT band energies (0-1-2-4-8-13 Hz), dominant frequency, and the
                       autocorrelation peak + lag between 0.3 and 2 s (how regular the repetitions are).
    """
    f, n = [], x.shape[0]
    if per_axis:
        for j in range(x.shape[1]):
            v = x[:, j]; sd = v.std() + 1e-9
            f += [v.mean(), sd, v.min(), v.max(), np.ptp(v), np.median(v),
                  np.mean(np.abs(np.diff(v))), np.mean(np.abs(v - v.mean()) > sd),
                  np.sum(np.diff(np.signbit(v - v.mean())) != 0) / n]
    top = 13.0 if fs < 40 else 16.0          # highest band edge: 13 Hz at 25 Hz sampling, 16 Hz at 50 Hz
    for grp in magnitude_groups:
        m = np.linalg.norm(x[:, list(grp)], axis=1)
        f += [m.mean(), m.std(), m.max(), m.min(), np.mean(np.abs(np.diff(m)))]
        power = np.abs(np.fft.rfft(m - m.mean())) ** 2
        fr = np.fft.rfftfreq(n, 1 / fs); tot = power.sum() + 1e-12
        f += [power[(fr >= lo) & (fr < hi)].sum() / tot
              for lo, hi in [(0, 1), (1, 2), (2, 4), (4, 8), (8, top)]]
        f += [fr[power.argmax()]]
        ac = np.correlate(m - m.mean(), m - m.mean(), "full")[n - 1:]
        ac = ac / (ac[0] + 1e-12)
        lo, hi = int(0.3 * fs), int(2.0 * fs); seg = ac[lo:hi]
        f += [seg.max() if seg.size else 0.0, (lo + seg.argmax()) / fs if seg.size else 0.0]
    return np.nan_to_num(np.array(f, dtype=float))


def feature_names(channels=PHONE_CHANNELS, magnitude_groups=((0, 1, 2), (3, 4, 5)), per_axis=True):
    """Names matching window_features(), e.g. 'acc_x_std' or 'acc|_band_1-2Hz'."""
    names = []
    if per_axis:
        for c in channels:
            names += [f"{c}_{s}" for s in ["mean", "std", "min", "max", "range", "median",
                                           "mean_abs_change", "share_beyond_1sd", "zero_cross_rate"]]
    for grp in magnitude_groups:
        sensor = channels[grp[0]].split("_")[0] + "|"
        names += [f"{sensor}_{s}" for s in ["mean", "std", "max", "min", "mean_abs_change",
                                            "band_0-1Hz", "band_1-2Hz", "band_2-4Hz", "band_4-8Hz",
                                            "band_8plusHz", "dominant_freq", "autocorr_peak", "autocorr_lag_s"]]
    return names


def feature_matrix(raw, **kw):
    return np.vstack([window_features(b, **kw) for b in raw])


# ============================================================ 3. orientation
def random_rotation(rng):
    """A uniformly random 3-D rotation matrix (from a random unit quaternion)."""
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    w, a, b, c = q
    return np.array([[1 - 2*(b*b + c*c), 2*(a*b - c*w),     2*(a*c + b*w)],
                     [2*(a*b + c*w),     1 - 2*(a*a + c*c), 2*(b*c - a*w)],
                     [2*(a*c - b*w),     2*(b*c + a*w),     1 - 2*(a*a + b*b)]])


def rotate(block, R):
    """Apply the same rotation to the accelerometer and gyroscope (the device turned in space)."""
    out = block.copy()
    out[:, 0:3] = block[:, 0:3] @ R.T
    out[:, 3:6] = block[:, 3:6] @ R.T
    return out


def rotate_all(raw, seed=SEED):
    rng = np.random.default_rng(seed)
    return [rotate(b, random_rotation(rng)) for b in raw]


def gravity_frame(block):
    """Rotate a window so its average acceleration (mostly gravity) points along +z.

    Removes tilt (roll/pitch); rotation about the vertical axis (yaw) is still free.
    """
    gv = block[:, 0:3].mean(axis=0)
    norm = np.linalg.norm(gv)
    if norm < 1e-6:
        return block
    gv = gv / norm
    target = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(gv, target), float(np.dot(gv, target))
    if np.linalg.norm(v) < 1e-9:
        R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx / (1.0 + c)
    return rotate(block, R)


def collapse_yaw(block):
    """Gravity-aligned window -> 4 channels that ignore yaw:
    [horizontal acc size, vertical acc, horizontal gyro size, vertical gyro].
    Use with magnitude_groups=YAWFREE_GROUPS (acc = channels 0-1, gyro = channels 2-3)."""
    return np.column_stack([np.linalg.norm(block[:, 0:2], axis=1), block[:, 2],
                            np.linalg.norm(block[:, 3:5], axis=1), block[:, 5]])


YAWFREE_GROUPS = ((0, 1), (2, 3))


# ============================================================ 4. evaluation
def make_model(kind="rf"):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=SEED)
    if kind == "lr":   # scaler inside the pipeline -> fitted on each fold's training data only
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    raise ValueError(kind)


def subject_cv(X, y, groups, kind="rf", n_splits=None, X_test=None, want_proba=False):
    """Cross-validation where every test fold contains only people the model never trained on.

    n_splits=None means one fold per subject (leave-one-subject-out).
    X_test: optional different features for the test rows (e.g. rotated windows), same row order.
    Returns a result dict plus out-of-fold predictions (and class probabilities if asked).
    """
    n_subj = len(set(groups))
    n_splits = n_splits or n_subj
    X_test = X if X_test is None else X_test
    preds = np.empty(len(y), dtype=object)
    classes = np.array(sorted(set(y)))
    proba = np.zeros((len(y), len(classes))) if want_proba else None
    dummy = np.empty(len(y), dtype=object)
    accs = []
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        assert not (set(groups[tr]) & set(groups[te])), "a subject is in both train and test"
        m = make_model(kind).fit(X[tr], y[tr])
        preds[te] = m.predict(X_test[te])
        if want_proba:
            proba[np.ix_(te, np.searchsorted(classes, m.classes_))] = m.predict_proba(X_test[te])
        dummy[te] = DummyClassifier(strategy="most_frequent").fit(X[tr], y[tr]).predict(X_test[te])
        accs.append(accuracy_score(y[te], preds[te]))
    res = {
        "evaluation": "leave-one-subject-out" if n_splits == n_subj else f"subject-grouped {n_splits}-fold",
        "model": kind, "n_windows": int(len(y)), "n_features": int(X.shape[1]),
        "n_subjects": n_subj, "n_classes": int(len(classes)),
        "acc_mean": round(float(np.mean(accs)), 4), "acc_std": round(float(np.std(accs)), 4),
        "macro_f1": round(float(f1_score(y, preds, average="macro")), 4),
        "per_fold": [round(float(a), 4) for a in accs],
        "dummy_acc": round(float(accuracy_score(y, dummy)), 4),
        "chance": round(1.0 / len(classes), 4),
    }
    return (res, preds, proba, classes) if want_proba else (res, preds)


def leaky_random_split(X, y, kind="rf", repeats=2):
    """The WRONG way, on purpose: random 5-fold split of windows, ignoring who they came from.
    Overlapping windows of the same recording land in train and test, so this measures memory."""
    accs = []
    for seed in range(repeats):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            accs.append(accuracy_score(y[te], make_model(kind).fit(X[tr], y[tr]).predict(X[te])))
    return {"labelled": "LEAKY random-window split (not a generalisation estimate)",
            "model": kind, "acc_mean": round(float(np.mean(accs)), 4),
            "acc_std": round(float(np.std(accs)), 4)}


def majority_vote(preds, session, k=None):
    """Smooth predictions within each recording: majority over k neighbouring windows,
    or (k=None) one label for the whole recording."""
    out = preds.copy()
    for s in np.unique(session):
        idx = np.where(session == s)[0]
        for j in range(len(idx)):
            a, b = (0, len(idx)) if k is None else (max(0, j - k // 2), min(len(idx), j + k // 2 + 1))
            vals, counts = np.unique(preds[idx[a:b]], return_counts=True)
            out[idx[j]] = vals[counts.argmax()]
    return out


# ============================================================ 5. saving
def save_result(name, payload, source):
    """Write results/<name>.json. `source` says which notebook/script produced it."""
    os.makedirs(RESULTS, exist_ok=True)
    payload = {**payload, "source": source, "seed": SEED}
    with open(os.path.join(RESULTS, f"{name}.json"), "w") as fh:
        json.dump(payload, fh, indent=1)
    return payload
