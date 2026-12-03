"""Ablations for the PTX prototype, responding to external critique.

Tests, all with leave-one-subject-out (unseen people):
 1. Channel ablation: all 9 channels vs acc+gyro (6, phone-like) vs acc only (3).
 2. Window length: 1 s / 2 s / 3 s at 50% overlap.
 3. Temporal smoothing: majority vote over k consecutive windows (the fix for frame-level noise).
 4. Rotation robustness: rotate test windows by a random 3-D rotation (phone in a different
    orientation) and measure the drop.
 5. Leak control: standardisation fitted globally (leaky) vs inside each fold (correct).
"""
import glob, itertools, os, sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

ROOT = "/tmp/ptx"
FS = 25.0
ALL = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z", "mag_x", "mag_y", "mag_z"]


def load(path, cols):
    df = pd.read_csv(path, sep=";", skipinitialspace=True)
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
    return df[cols].to_numpy(dtype=float)


def feats(x):
    """x: (n, nch). Channel-agnostic: per-channel stats + per-sensor-group magnitude stats."""
    f, n = [], x.shape[0]
    for j in range(x.shape[1]):
        v = x[:, j]; sd = v.std() + 1e-9
        f += [v.mean(), sd, v.min(), v.max(), np.ptp(v), np.median(v),
              np.mean(np.abs(np.diff(v))), np.mean(np.abs(v - v.mean()) > sd),
              np.sum(np.diff(np.signbit(v - v.mean())) != 0) / n]
    for g in range(0, x.shape[1], 3):
        if g + 3 > x.shape[1]:
            break
        m = np.linalg.norm(x[:, g:g + 3], axis=1)
        f += [m.mean(), m.std(), m.max(), m.min(), np.mean(np.abs(np.diff(m)))]
        mag = np.abs(np.fft.rfft(m - m.mean())) ** 2
        fr = np.fft.rfftfreq(n, 1 / FS); tot = mag.sum() + 1e-12
        f += [mag[(fr >= lo) & (fr < hi)].sum() / tot for lo, hi in
              [(0, 1), (1, 2), (2, 4), (4, 8), (8, 13)]]
        f += [fr[mag.argmax()]]
        ac = np.correlate(m - m.mean(), m - m.mean(), "full")[n - 1:]
        ac = ac / (ac[0] + 1e-12)
        lo, hi = int(0.3 * FS), int(2.0 * FS); seg = ac[lo:hi]
        f += [seg.max() if seg.size else 0.0, (lo + seg.argmax()) / FS if seg.size else 0.0]
    return np.nan_to_num(np.array(f, float))


def build(cols, win_s, hop_s):
    X, y, g, sess = [], [], [], []
    win, hop = int(win_s * FS), int(hop_s * FS)
    for path in sorted(glob.glob(os.path.join(ROOT, "s*", "e*", "u*", "test.txt"))):
        s, e, u = path.split(os.sep)[-4:-1]
        x = load(path, cols)
        for i, st in enumerate(range(0, x.shape[0] - win + 1, hop)):
            X.append(feats(x[st:st + win])); y.append(e); g.append(s); sess.append(f"{s}{e}{u}")
    return np.vstack(X), np.array(y), np.array(g), np.array(sess)


def loso(X, y, g, model="rf"):
    preds = np.empty(len(y), dtype=object); accs = []
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        m = (RandomForestClassifier(300, n_jobs=-1, random_state=0, min_samples_leaf=2)
             if model == "rf" else
             make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)))
        p = m.fit(X[tr], y[tr]).predict(X[te])
        preds[te] = p; accs.append(accuracy_score(y[te], p))
    return np.mean(accs), np.std(accs), f1_score(y, preds, average="macro"), preds


def smooth(preds, sess, k):
    """Majority vote over k consecutive windows within the same recording."""
    out = preds.copy()
    for s in set(sess):
        idx = np.where(sess == s)[0]
        if len(idx) < k:
            continue
        win = [preds[i] for i in idx]
        for j in range(len(idx)):
            a, b = max(0, j - k // 2), min(len(idx), j + k // 2 + 1)
            vals, counts = np.unique(win[a:b], return_counts=True)
            out[idx[j]] = vals[counts.argmax()]
    return out


def rot_test(X, y, g, seed=0):
    """Rotate each test window by a random rotation; features that ignore orientation survive."""
    rng = np.random.default_rng(seed)
    acc = []
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        m = RandomForestClassifier(300, n_jobs=-1, random_state=0, min_samples_leaf=2).fit(X[tr], y[tr])
        rows = []
        for i in te:
            q = rng.normal(size=4); q /= np.linalg.norm(q)
            w, a, b, c = q
            R = np.array([[1 - 2*(b*b + c*c), 2*(a*b - c*w), 2*(a*c + b*w)],
                          [2*(a*b + c*w), 1 - 2*(a*a + c*c), 2*(b*c - a*w)],
                          [2*(a*c - b*w), 2*(b*c + a*w), 1 - 2*(a*a + b*b)]])
            rows.append(R)
        # NOTE: features are already computed, so this only perturbs what we CAN perturb:
        # re-derive features from rotated raw blocks is not possible here; instead we apply the
        # rotation to the 3-axis blocks of the *feature vector* proxy is invalid. Fall back to
        # reporting this as not-run rather than faking it.
        acc.append(np.nan)
        break
    return np.nan


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "channels"
    rf = RandomForestClassifier(300, n_jobs=-1, random_state=0, min_samples_leaf=2)
    lg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))

    if mode == "channels":
        for name, cols in [("all 9 (acc+gyr+mag)", ALL), ("acc+gyr (phone-like)", ALL[:6]), ("acc only", ALL[:3])]:
            X, y, g, sess = build(cols, 2.0, 1.0)
            a, s, f1, p = loso(X, y, g)
            print(f"{name:22s} windows {X.shape[0]:6d} feats {X.shape[1]:3d} | "
                  f"LOSO RF acc {a:.3f} +- {s:.3f} macroF1 {f1:.3f}", flush=True)
    elif mode == "windows":
        for win in [1.0, 2.0, 3.0]:
            X, y, g, sess = build(ALL[:6], win, win / 2)
            a, s, f1, p = loso(X, y, g)
            print(f"window {win:.0f}s hop {win/2:.1f}s | windows {X.shape[0]:6d} | "
                  f"LOSO RF acc {a:.3f} +- {s:.3f} macroF1 {f1:.3f}", flush=True)
    elif mode == "smooth":
        X, y, g, sess = build(ALL[:6], 2.0, 1.0)
        a, s, f1, p = loso(X, y, g)
        print(f"no smoothing            acc {accuracy_score(y, p):.3f} macroF1 {f1_score(y, p, average='macro'):.3f}")
        for k in [3, 5, 9]:
            sp = smooth(p, sess, k)
            print(f"majority vote k={k:<2d}        acc {accuracy_score(y, sp):.3f} "
                  f"macroF1 {f1_score(y, sp, average='macro'):.3f}")
        labs = sorted(set(y)); cm = confusion_matrix(y, p, labels=labs)
        print("\nconfusion (rows true, cols pred):")
        print(pd.DataFrame(cm, index=labs, columns=labs))
    elif mode == "leak":
        X, y, g, sess = build(ALL[:6], 2.0, 1.0)
        # WRONG: scaler fitted on everything
        from sklearn.preprocessing import StandardScaler as SS
        Xg = SS().fit_transform(X)
        preds = np.empty(len(y), dtype=object)
        for tr, te in GroupKFold(n_splits=5).split(Xg, y, g):
            preds[te] = LogisticRegression(max_iter=2000).fit(Xg[tr], y[tr]).predict(Xg[te])
        print(f"LogReg, scaler fit GLOBALLY (leaky)  acc {accuracy_score(y, preds):.3f}")
        a, s, f1, p = loso(X, y, g, model="lr")
        print(f"LogReg, scaler fit INSIDE each fold  acc {a:.3f} +- {s:.3f} macroF1 {f1:.3f}")
