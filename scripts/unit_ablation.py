"""Per-unit ablation: which sensor unit carries the signal, and is there a placement confound?

The Physical Therapy dataset uses TWO sensor configurations (paper Fig. 4):
  (a) leg exercises:  5 = chest, 3 = left thigh, 4 = right thigh, 2 = left shin, 1 = right shin
  (b) arm exercises:  5 = chest, 4 = shoulder, 3 = upper arm, 2 = forearm, 1 = hip/thigh

Consequence: unit numbers do NOT mean the same body location across the two exercise groups.
So a pooled 8-class model may be partly detecting "which configuration is this" (i.e. sensor
placement) instead of the movement.

Unit 5 is the CHEST in both configurations. That makes it the only placement-controlled view of the
data, and therefore the honest control for this question.
"""
import glob, json, os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score

ROOT = "/tmp/ptx"
FS = 25.0
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
WIN, HOP = 50, 25          # 2 s window, 1 s hop at 25 Hz
COLS = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]


def feats(x):
    f, n = [], x.shape[0]
    for j in range(x.shape[1]):
        v = x[:, j]; sd = v.std() + 1e-9
        f += [v.mean(), sd, v.min(), v.max(), np.ptp(v), np.median(v),
              np.mean(np.abs(np.diff(v))), np.mean(np.abs(v - v.mean()) > sd),
              np.sum(np.diff(np.signbit(v - v.mean())) != 0) / n]
    f += [np.linalg.norm(x, axis=1).mean(), np.linalg.norm(x, axis=1).std()]
    return np.nan_to_num(np.array(f, float))


def build(units, exercises=None):
    X, y, g = [], [], []
    for path in sorted(glob.glob(os.path.join(ROOT, "s*", "e*", "u*", "test.txt"))):
        s, e, u = path.split(os.sep)[-4:-1]
        if u not in units:
            continue
        if exercises and e not in exercises:
            continue
        df = pd.read_csv(path, sep=";", skipinitialspace=True)
        df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
        a = df[COLS].to_numpy(float)
        for st in range(0, a.shape[0] - WIN + 1, HOP):
            X.append(feats(a[st:st + WIN])); y.append(e); g.append(s)
    return np.vstack(X), np.array(y), np.array(g)


def loso(X, y, g):
    accs, preds = [], np.empty(len(y), dtype=object)
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        assert not (set(g[tr]) & set(g[te]))
        m = RandomForestClassifier(300, n_jobs=-1, random_state=42, min_samples_leaf=2).fit(X[tr], y[tr])
        preds[te] = m.predict(X[te]); accs.append(accuracy_score(y[te], preds[te]))
    return float(np.mean(accs)), float(np.std(accs)), float(f1_score(y, preds, average="macro"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rows = []
    print("== every unit, all 8 exercises ==")
    for u in ["u1", "u2", "u3", "u4", "u5"]:
        X, y, g = build([u])
        a, s, f1 = loso(X, y, g)
        rows.append({"unit": u, "scope": "all 8 exercises", "windows": len(y),
                     "acc": round(a, 4), "acc_std": round(s, 4), "macro_f1": round(f1, 4)})
        print(f"  {u}: windows {len(y):5d}  acc {a:.3f} +- {s:.3f}  macroF1 {f1:.3f}")

    print("\n== chest unit only (u5, same placement in both configurations) ==")
    X, y, g = build(["u5"])
    a, s, f1 = loso(X, y, g)
    rows.append({"unit": "u5", "scope": "all 8 exercises, placement-controlled", "windows": len(y),
                 "acc": round(a, 4), "acc_std": round(s, 4), "macro_f1": round(f1, 4)})
    print(f"  u5 chest: acc {a:.3f} +- {s:.3f}  macroF1 {f1:.3f}")

    print("\n== arm exercises only (e6-e8), where the arm configuration is used ==")
    for u in ["u2", "u3", "u4", "u5"]:
        X, y, g = build([u], exercises={"e6", "e7", "e8"})
        if len(y) == 0:
            continue
        a, s, f1 = loso(X, y, g)
        rows.append({"unit": u, "scope": "arm exercises e6-e8 only", "windows": len(y),
                     "acc": round(a, 4), "acc_std": round(s, 4), "macro_f1": round(f1, 4)})
        print(f"  {u}: windows {len(y):5d}  acc {a:.3f} +- {s:.3f}  macroF1 {f1:.3f}")

    json.dump({"note": "placement confound check: unit numbers are not the same body location across "
                       "the leg (a) and arm (b) configurations; u5 is chest in both",
               "rows": rows, "script": "scripts/unit_ablation.py", "seed": 42},
              open(os.path.join(OUT, "unit_ablation.json"), "w"), indent=1)
    print("\nwrote results/unit_ablation.json")