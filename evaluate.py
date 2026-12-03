"""Single guardrailed evaluator for the exercise-recognition project.

Every number the project puts on a slide must come out of this file, written to results/*.json
together with its config. Design rules (deliberate, to make accidental cheating hard):

  R1. One evaluation entry point, `loso_eval`, which only accepts subject-grouped folds.
      The random-window split lives in `demonstrate_leak` and is labelled as such everywhere.
  R2. Models are sklearn Pipelines: the scaler is fitted inside each fold, never on all data.
  R3. Each fold asserts that train and test subject sets are disjoint.
  R4. Every result is reported next to its dummy baseline and its chance rate.
  R5. No magnetometer in any headline config (consumer devices lack a usable one indoors).

Modes (run one at a time):
  python evaluate.py sweep      window length sweep 1/2/3 s          (E2)
  python evaluate.py rotate     orientation robustness               (E3)
  python evaluate.py segment    frame vs recording-level decision     (E4)
  python evaluate.py reject     confidence threshold / coverage curve (E5)
  python evaluate.py leak       the deliberate, labelled leak demo
"""
import glob, json, os, sys, time
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

ROOT = "/tmp/ptx"
FS = 25.0
CH = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]   # R5: no magnetometer
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
RNG = 42


# ---------------------------------------------------------------- data
def _load(path):
    df = pd.read_csv(path, sep=";", skipinitialspace=True)
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
    return df[CH].to_numpy(dtype=float)


def build(win_s=2.0, hop_s=1.0):
    """Returns raw window blocks too, so rotation can be applied before featurising."""
    win, hop = int(win_s * FS), int(hop_s * FS)
    raw, y, g, sess = [], [], [], []
    for path in sorted(glob.glob(os.path.join(ROOT, "s*", "e*", "u*", "test.txt"))):
        s, e, u = path.split(os.sep)[-4:-1]
        x = _load(path)
        for st in range(0, x.shape[0] - win + 1, hop):
            raw.append(x[st:st + win]); y.append(e); g.append(s); sess.append(f"{s}/{e}/{u}")
    return raw, np.array(y), np.array(g), np.array(sess)


# ---------------------------------------------------------------- features
def feats(x, invariant=False):
    """Per-channel stats (orientation-dependent) plus magnitude stats (rotation-invariant)."""
    f, n = [], x.shape[0]
    if not invariant:
        for j in range(x.shape[1]):
            v = x[:, j]; sd = v.std() + 1e-9
            f += [v.mean(), sd, v.min(), v.max(), np.ptp(v), np.median(v),
                  np.mean(np.abs(np.diff(v))), np.mean(np.abs(v - v.mean()) > sd),
                  np.sum(np.diff(np.signbit(v - v.mean())) != 0) / n]
    for gstart in range(0, x.shape[1], 3):
        m = np.linalg.norm(x[:, gstart:gstart + 3], axis=1)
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


def matrix(raw, invariant=False):
    return np.vstack([feats(b, invariant) for b in raw])


def rotate(block, rng):
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    w, a, b, c = q
    R = np.array([[1 - 2*(b*b + c*c), 2*(a*b - c*w),     2*(a*c + b*w)],
                  [2*(a*b + c*w),     1 - 2*(a*a + c*c), 2*(b*c - a*w)],
                  [2*(a*c - b*w),     2*(b*c + a*w),     1 - 2*(a*a + b*b)]])
    out = block.copy()
    out[:, 0:3] = block[:, 0:3] @ R.T
    out[:, 3:6] = block[:, 3:6] @ R.T
    return out


# ---------------------------------------------------------------- evaluation
def _model(kind):
    if kind == "rf":
        return RandomForestClassifier(300, n_jobs=-1, random_state=RNG, min_samples_leaf=2)
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    raise ValueError(kind)


def loso_eval(X, y, g, kind="rf", n_splits=5, want_proba=False):
    """R1/R2/R3/R4: subject-grouped only, pipeline fitted per fold, disjointness asserted."""
    preds = np.empty(len(y), dtype=object)
    proba = np.zeros((len(y), len(set(y))))
    classes = None
    accs = []
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, g):
        assert not (set(g[tr]) & set(g[te])), "train/test subject overlap — evaluation invalid"
        m = _model(kind).fit(X[tr], y[tr])
        preds[te] = m.predict(X[te])
        if want_proba:
            classes = m.classes_
            proba[te] = m.predict_proba(X[te])
        accs.append(accuracy_score(y[te], preds[te]))
    dummy = np.empty(len(y), dtype=object)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, g):
        dummy[te] = DummyClassifier(strategy="most_frequent").fit(X[tr], y[tr]).predict(X[te])
    res = {
        "model": kind, "n": int(len(y)), "features": int(X.shape[1]),
        "acc_mean": round(float(np.mean(accs)), 4), "acc_std": round(float(np.std(accs)), 4),
        "macro_f1": round(float(f1_score(y, preds, average="macro")), 4),
        "per_fold": [round(float(a), 4) for a in accs],
        "dummy_acc": round(float(accuracy_score(y, dummy)), 4),
        "chance": round(1.0 / len(set(y)), 4),
    }
    return res, preds, proba, classes


def demonstrate_leak(X, y, g_seed=0):
    """R1 exception: the inflated number, produced on purpose and labelled everywhere."""
    from sklearn.model_selection import StratifiedKFold
    accs = []
    for seed in range(2):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            m = _model("rf").fit(X[tr], y[tr])
            accs.append(accuracy_score(y[te], m.predict(X[te])))
    return {"labelled": "LEAKY random-window split (not a generalisation estimate)",
            "acc_mean": round(float(np.mean(accs)), 4), "acc_std": round(float(np.std(accs)), 4)}


def save(name, payload):
    os.makedirs(OUT, exist_ok=True)
    payload = dict(payload); payload["script"] = "evaluate.py"; payload["seed"] = RNG
    with open(os.path.join(OUT, f"{name}.json"), "w") as fh:
        json.dump(payload, fh, indent=1)
    print(json.dumps(payload, indent=1))


# ---------------------------------------------------------------- modes
def mode_sweep():
    for win in [1.0, 2.0, 3.0]:
        t0 = time.time()
        raw, y, g, sess = build(win, win / 2)
        X = matrix(raw)
        res, _, _, _ = loso_eval(X, y, g)
        res.update({"window_s": win, "hop_s": win / 2, "build_seconds": round(time.time() - t0, 1)})
        save(f"e2_window_{win:g}s", res)


def mode_rotate():
    raw, y, g, sess = build(2.0, 1.0)
    X = matrix(raw)
    base, _, _, _ = loso_eval(X, y, g)
    save("e3_baseline_no_rotation", base)

    rng = np.random.default_rng(RNG)
    rot = [rotate(b, rng) for b in raw]
    Xr = matrix(rot)
    rotated, _, _, _ = loso_eval(Xr, y, g)
    save("e3_random_rotation", rotated)

    inv_a, _, _, _ = loso_eval(matrix(raw, invariant=True), y, g)
    save("e3_invariant_features_upright", inv_a)
    inv_b, _, _, _ = loso_eval(matrix(rot, invariant=True), y, g)
    save("e3_invariant_features_rotated", inv_b)


def mode_segment():
    raw, y, g, sess = build(2.0, 1.0)
    X = matrix(raw)
    res, preds, _, _ = loso_eval(X, y, g)
    save("e4_frame_level", res)

    frame_acc = accuracy_score(y, preds)
    rows = []
    for s in np.unique(sess):
        idx = np.where(sess == s)[0]
        vals, counts = np.unique(preds[idx], return_counts=True)
        rows.append({"sess": s, "true": np.unique(y[idx])[0], "pred": vals[counts.argmax()]})
    seg = pd.DataFrame(rows)
    seg_acc = accuracy_score(seg["true"], seg["pred"])

    # majority vote over k neighbouring windows (frame-level smoothing)
    sm = {}
    for k in [3, 5, 9]:
        out = preds.copy()
        for s in np.unique(sess):
            idx = np.where(sess == s)[0]
            for j in range(len(idx)):
                a, b = max(0, j - k // 2), min(len(idx), j + k // 2 + 1)
                vals, counts = np.unique(preds[idx[a:b]], return_counts=True)
                out[idx[j]] = vals[counts.argmax()]
        sm[k] = round(float(accuracy_score(y, out)), 4)

    save("e4_segment_level", {
        "frame_acc": round(float(frame_acc), 4),
        "recording_acc": round(float(seg_acc), 4),
        "n_recordings": int(len(seg)),
        "smoothing": sm,
        "note": "recording_acc = one decision per 4-minute session (majority of its windows)",
    })


def mode_reject():
    raw, y, g, sess = build(2.0, 1.0)
    X = matrix(raw)
    _, preds, proba, classes = loso_eval(X, y, g, want_proba=True)
    conf = proba.max(axis=1)
    curve = []
    for t in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        keep = conf >= t
        curve.append({"threshold": t,
                      "coverage": round(float(keep.mean()), 4),
                      "acc_on_kept": round(float(accuracy_score(y[keep], preds[keep])), 4) if keep.any() else None})
    save("e5_reject_curve", {"curve": curve,
                             "note": "coverage = share of windows the model is allowed to answer"})


def mode_leak():
    raw, y, g, sess = build(2.0, 1.0)
    X = matrix(raw)
    save("leak_demo_random_split", demonstrate_leak(X, y))


def gravity_frame(block, lp=25):
    """Rotate a window so the estimated gravity vector points along +Z.

    Removes roll/pitch dependence (how the device is tilted); yaw (rotation about the vertical
    axis) remains free, which is why a second variant also collapses the horizontal plane.
    """
    acc = block[:, 0:3]
    k = np.ones(lp) / lp
    g = np.vstack([np.convolve(acc[:, i], k, mode="same") for i in range(3)]).T
    gv = g.mean(axis=0)
    n = np.linalg.norm(gv)
    if n < 1e-6:
        return block
    gv = gv / n
    target = np.array([0.0, 0.0, 1.0])
    v = np.cross(gv, target)
    c = float(np.dot(gv, target))
    if np.linalg.norm(v) < 1e-9:
        R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))
    out = block.copy()
    out[:, 0:3] = block[:, 0:3] @ R.T
    out[:, 3:6] = block[:, 3:6] @ R.T
    return out


def collapse_yaw(block):
    """Squash the horizontal plane into its magnitude: fully invariant to device rotation."""
    out = np.empty((block.shape[0], 4))
    out[:, 0] = np.linalg.norm(block[:, 0:2], axis=1)   # horizontal accel magnitude
    out[:, 1] = block[:, 2]                             # vertical accel
    out[:, 2] = np.linalg.norm(block[:, 3:5], axis=1)   # horizontal gyro magnitude
    out[:, 3] = block[:, 5]                             # vertical gyro
    return out


def mode_gravity():
    raw, y, g, sess = build(2.0, 1.0)
    rng = np.random.default_rng(RNG)
    rot = [rotate(b, rng) for b in raw]

    # (a) gravity-aligned, per-axis features: invariant to tilt, not to yaw
    for label, blocks in [("upright", raw), ("randomly_rotated", rot)]:
        X = matrix([gravity_frame(b) for b in blocks])
        res, _, _, _ = loso_eval(X, y, g)
        res["variant"] = f"gravity-aligned ({label})"
        save(f"e6_gravity_{label}", res)

    # (b) gravity-aligned then yaw-collapsed: fully rotation-invariant by construction
    for label, blocks in [("upright", raw), ("randomly_rotated", rot)]:
        X = matrix([collapse_yaw(gravity_frame(b)) for b in blocks])
        res, _, _, _ = loso_eval(X, y, g)
        res["variant"] = f"gravity + yaw-collapsed ({label})"
        save(f"e6_yawfree_{label}", res)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "sweep"
    {"sweep": mode_sweep, "rotate": mode_rotate, "segment": mode_segment,
     "reject": mode_reject, "leak": mode_leak, "gravity": mode_gravity}[mode]()
