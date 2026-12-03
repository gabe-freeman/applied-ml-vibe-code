"""RecoFit prototype: exercise recognition generalising to UNSEEN SUBJECTS.

Data: Microsoft Research, "Exercise Recognition from Wearable Sensors" (Morris et al., CHI 2014)
  94 subjects x 75 activity columns, 50 Hz accelerometer + gyroscope from one wrist-worn sensor.
  exercise_data.50.0000_singleonly.mat  (1.56 GB, MAT v5)

Pipeline: 2 s windows / 1 s hop -> 120 hand-built features (per-axis stats, magnitude stats,
FFT band energies, dominant frequency, autocorrelation periodicity) -> sklearn models.

Evaluation: leave-one-subject-out (GroupKFold by subject) vs naive random window split.
The gap between those two numbers is the point of the experiment.
"""
import os, sys, time, pickle
import numpy as np
import scipy.io as sio
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

DATA = "data/recofit_singleonly.mat"
CACHE = "data/recofit_features.pkl"
FS = 50.0
WIN = int(2.0 * FS)
STRIDE = int(1.0 * FS)
MAX_PER_SUBJECT_CLASS = 15          # cap so one chatty subject can't dominate
MIN_SUBJECTS_PER_CLASS = 6          # a class is only usable if it generalises at all


def block_features(x):
    """x: (WIN, 6) acc_xyz + gyr_xyz -> feature vector."""
    f = []
    n = x.shape[0]
    for j in range(x.shape[1]):
        v = x[:, j]
        sd = v.std() + 1e-9
        f += [v.mean(), sd, v.min(), v.max(), np.ptp(v), np.median(v),
              np.mean(np.abs(np.diff(v))), np.mean(np.abs(v - v.mean()) > sd),
              np.sum(np.diff(np.signbit(v - v.mean())) != 0) / n]
    for grp in [(0, 3), (3, 6)]:
        m = np.linalg.norm(x[:, grp[0]:grp[1]], axis=1)
        f += [m.mean(), m.std(), m.max(), m.min(), np.mean(np.abs(np.diff(m)))]
        mag = np.abs(np.fft.rfft(m - m.mean())) ** 2
        freqs = np.fft.rfftfreq(n, 1 / FS)
        tot = mag.sum() + 1e-12
        f += [mag[(freqs >= lo) & (freqs < hi)].sum() / tot for lo, hi in
              [(0, 1), (1, 2), (2, 4), (4, 8), (8, 16)]]
        f += [freqs[mag.argmax()]]
        ac = np.correlate(m - m.mean(), m - m.mean(), "full")[n - 1:]
        ac = ac / (ac[0] + 1e-12)
        lo, hi = int(0.3 * FS), int(2.0 * FS)
        seg = ac[lo:hi]
        f += [seg.max() if seg.size else 0.0, (lo + seg.argmax()) / FS if seg.size else 0.0]
    return np.nan_to_num(np.array(f, dtype=float))


def build():
    t0 = time.time()
    d = sio.loadmat(DATA, squeeze_me=False, struct_as_record=False)
    sd = d["subject_data"]
    names = [str(a[0]) for a in d["exerciseConstants"][0, 0].activities.ravel()]
    print(f"loaded in {time.time()-t0:.0f}s | subject_data {sd.shape} | activities {len(names)}")

    X, y, g = [], [], []
    per_class_subjects = {}
    for i in range(sd.shape[0]):
        for j in range(sd.shape[1]):
            cell = sd[i, j]
            if cell is None or np.size(cell) == 0:
                continue
            recs = np.asarray(cell).ravel()          # may hold several recordings
            taken = 0
            for rec in recs:
                if not hasattr(rec, "data") or rec.data is None:
                    continue
                try:
                    acc = np.asarray(rec.data[0, 0].accelDataMatrix, dtype=float)
                    gyr = np.asarray(rec.data[0, 0].gyroDataMatrix, dtype=float)
                except Exception:
                    continue
                if acc.ndim != 2 or acc.shape[1] < 4 or acc.shape[0] < WIN:
                    continue
                n = min(acc.shape[0], gyr.shape[0])
                sig = np.hstack([acc[:n, 1:4], gyr[:n, 1:4]])
                name = names[j]
                for s0 in range(0, n - WIN + 1, STRIDE):
                    X.append(block_features(sig[s0:s0 + WIN]))
                    y.append(name); g.append(str(rec.subjectID[0]) if hasattr(rec.subjectID, "__len__") else str(i))
                    taken += 1
                    if taken >= MAX_PER_SUBJECT_CLASS:
                        break
                if taken >= MAX_PER_SUBJECT_CLASS:
                    break
            if taken:
                per_class_subjects.setdefault(names[j], set()).add(str(i))

    X = np.vstack(X); y = np.array(y); g = np.array(g)
    keep = [c for c, subs in per_class_subjects.items() if len(subs) >= MIN_SUBJECTS_PER_CLASS]
    mask = np.isin(y, keep)
    print(f"windows {X.shape} | kept classes {len(keep)} of {len(per_class_subjects)} "
          f"(>= {MIN_SUBJECTS_PER_CLASS} subjects each) | windows after filter {mask.sum()}")
    return X[mask], y[mask], g[mask]


def evaluate(X, y, g):
    logreg = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    rf = lambda: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0, min_samples_leaf=3)

    print("\n-- leave-one-subject-out (unseen people) --")
    results = {}
    for name, mk in [("LogReg", logreg), ("RandomForest", rf)]:
        preds = np.empty(len(y), dtype=object); accs = []
        for tr, te in GroupKFold(n_splits=10).split(X, y, g):
            m = mk().fit(X[tr], y[tr]); p = m.predict(X[te])
            preds[te] = p; accs.append(accuracy_score(y[te], p))
        results[name] = (np.mean(accs), np.std(accs), f1_score(y, preds, average="macro"), preds)
        print(f"  {name:14s} acc {np.mean(accs):.3f} +- {np.std(accs):.3f} | macroF1 {f1_score(y, preds, average='macro'):.3f}")

    print("\n-- naive random window split (inflated; same features/models) --")
    for name, mk in [("LogReg", logreg), ("RandomForest", rf)]:
        accs = []
        for seed in range(2):
            for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y):
                p = mk().fit(X[tr], y[tr]).predict(X[te]); accs.append(accuracy_score(y[te], p))
        print(f"  {name:14s} acc {np.mean(accs):.3f} +- {np.std(accs):.3f}")

    preds = results["RandomForest"][3]
    labs = sorted(set(y))
    cm = confusion_matrix(y, preds, labels=labs)
    rec = cm.diagonal() / cm.sum(1)
    print(f"\nper-class recall (RandomForest, LOSO): worst 5 / best 5 of {len(labs)} classes")
    order = np.argsort(rec)
    for k in list(order[:5]) + list(order[-5:]):
        print(f"  {rec[k]:.2f}  n={cm.sum(1)[k]:5d}  {labs[k]}")


if __name__ == "__main__":
    if os.path.exists(CACHE):
        X, y, g = pickle.load(open(CACHE, "rb")); print("loaded feature cache", X.shape)
    else:
        X, y, g = build()
        pickle.dump((X, y, g), open(CACHE, "wb"))
    evaluate(X, y, g)
