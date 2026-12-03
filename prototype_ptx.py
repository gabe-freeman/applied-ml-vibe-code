"""Prototype: can we classify exercises from wearable IMU windows, on subjects the model never saw?

Data: Physical Therapy Exercises dataset (Yurtman & Barshan 2014, Bilkent Univ.), Kaggle
  rabieelkharoua/physical-therapy-exercises-dataset
  5 subjects (s1..s5) x 8 exercises (e1..e8) x 5 sensor units (u1..u5), 25 Hz,
  acc + gyro + mag, 3 axes. test.txt = 30 reps (10 correct, 10 fast, 10 low-amplitude).

Question we answer tonight: is a classical windowed-feature + sklearn classifier viable,
and how much does it generalize to unseen people?
"""
import glob, os, sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

ROOT = "/tmp/ptx"
FS = 25.0
WIN = int(2.0 * FS)      # 2 s windows = 50 samples
STRIDE = int(1.0 * FS)   # 1 s hop

COLS = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z", "mag_x", "mag_y", "mag_z"]


def load_session(path):
    df = pd.read_csv(path, sep=";", skipinitialspace=True)
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
    return df[[c for c in COLS if c in df.columns]].to_numpy(dtype=float)


def window_features(x):
    """x: (WIN, 9) raw sensor block -> flat feature vector."""
    f = []
    n = x.shape[0]
    t = np.arange(n) / FS
    for j, name in enumerate(COLS):
        v = x[:, j]
        f += [v.mean(), v.std(), v.min(), v.max(), np.ptp(v), np.median(v),
              np.mean(np.abs(np.diff(v))),            # jerk / roughness
              np.mean(np.abs(v - v.mean()) > v.std()), # fraction beyond 1 sd
              np.sum(np.diff(np.signbit(v - v.mean())) != 0) / n]  # zero crossings
    # per-block magnitudes
    for grp, label in [((0, 3), "acc"), ((3, 6), "gyr"), ((6, 9), "mag")]:
        m = np.linalg.norm(x[:, grp[0]:grp[1]], axis=1)
        f += [m.mean(), m.std(), m.max(), m.min(), np.mean(np.abs(np.diff(m)))]
        # frequency content of the magnitude signal
        mag = np.abs(np.fft.rfft(m - m.mean())) ** 2
        freqs = np.fft.rfftfreq(n, 1 / FS)
        tot = mag.sum() + 1e-12
        f += [mag[(freqs >= lo) & (freqs < hi)].sum() / tot for lo, hi in
              [(0, 1), (1, 2), (2, 4), (4, 8), (8, 13)]]
        f += [freqs[mag.argmax()]]  # dominant frequency
        # autocorrelation peak (periodicity -> repetition counting potential)
        ac = np.correlate(m - m.mean(), m - m.mean(), "full")[n - 1:]
        ac = ac / (ac[0] + 1e-12)
        lag_lo, lag_hi = int(0.3 * FS), int(2.0 * FS)   # 0.3-2.0 s per rep
        seg = ac[lag_lo:lag_hi]
        f += [seg.max() if seg.size else 0.0, (lag_lo + seg.argmax()) / FS if seg.size else 0.0]
    return np.nan_to_num(np.array(f, dtype=float))


def build():
    X, y, groups, units = [], [], [], []
    for path in sorted(glob.glob(os.path.join(ROOT, "s*", "e*", "u*", "test.txt"))):
        s, e, u = path.split(os.sep)[-4:-1]
        x = load_session(path)
        if x.shape[0] < WIN:
            continue
        for start in range(0, x.shape[0] - WIN + 1, STRIDE):
            X.append(window_features(x[start:start + WIN]))
            y.append(e)
            groups.append(s)
            units.append(u)
    return np.vstack(X), np.array(y), np.array(groups), np.array(units)


def loso_report(name, make_model, X, y, groups):
    """Leave-one-subject-out: every fold trains on 4 people and tests on a 5th."""
    acc = []
    preds = np.empty(len(y), dtype=object)
    for tr, te in GroupKFold(n_splits=len(set(groups))).split(X, y, groups):
        m = make_model().fit(X[tr], y[tr])
        p = m.predict(X[te])
        preds[te] = p
        acc.append(accuracy_score(y[te], p))
    print(f"  {name:22s} LOSO acc {np.mean(acc):.3f} +- {np.std(acc):.3f}  "
          f"macroF1 {f1_score(y, preds, average='macro'):.3f}  per-subject {np.round(acc, 3)}")
    return np.mean(acc), preds


def random_split_report(name, make_model, X, y):
    acc, f1 = [], []
    for seed in range(5):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr, te in skf.split(X, y):
            m = make_model().fit(X[tr], y[tr])
            p = m.predict(X[te])
            acc.append(accuracy_score(y[te], p))
            f1.append(f1_score(y[te], p, average="macro"))
    print(f"  {name:22s} random-window acc {np.mean(acc):.3f} +- {np.std(acc):.3f}  macroF1 {np.mean(f1):.3f}")


if __name__ == "__main__":
    X, y, g, u = build()
    print(f"windows: {X.shape[0]}  features: {X.shape[1]}  subjects: {sorted(set(g))}  classes: {sorted(set(y))}")
    print(f"windows per class: {dict(pd.Series(y).value_counts().sort_index())}")

    logreg = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    rf = lambda: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0, min_samples_leaf=2)

    print("\n-- generalisation to UNSEEN SUBJECTS (leave-one-subject-out) --")
    m1, p1 = loso_report("LogReg", logreg, X, y, g)
    m2, p2 = loso_report("RandomForest", rf, X, y, g)

    print("\n-- same features, naive random window split (what a careless pipeline reports) --")
    random_split_report("LogReg", logreg, X, y)
    random_split_report("RandomForest", rf, X, y)

    print("\nconfusion matrix, LOSO RandomForest (rows=true, cols=pred):")
    labs = sorted(set(y))
    cm = confusion_matrix(y, p2, labels=labs)
    print(pd.DataFrame(cm, index=labs, columns=labs))
    print("\nper-class recall:", dict(zip(labs, np.round(cm.diagonal() / cm.sum(1), 3))))
