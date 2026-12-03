"""Three legitimate splits, three different claims.

  new WINDOW      - random windows (leaky, reported only for contrast)          -> "memorisation"
  new RECORDING   - sessions held out, people still present in training          -> "known user, new set"
  new PERSON      - subjects held out                                            -> "new user"
  new PLACEMENT   - one sensor unit held out entirely                            -> "sensor somewhere else"

The recording split needs a RANDOM assignment of sessions to folds. sklearn's GroupKFold assigns
contiguous groups, which on this dataset silently becomes a leave-one-unit-out split (sessions are
ordered subject/exercise/unit), so we use StratifiedGroupKFold with shuffle=True instead.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import exrec
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
raw, y, subj, unit, sess = exrec.load_ptx()
X = exrec.feature_matrix(raw)
print(f"windows {X.shape[0]} | features {X.shape[1]} | subjects {len(set(subj))} | "
      f"sessions {len(set(sess))} | units {len(set(unit))}")

splits = {
    "new_person": GroupKFold(n_splits=5).split(X, y, subj),
    "new_recording": StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(X, y, sess),
    "new_placement": GroupKFold(n_splits=5).split(X, y, unit),
}

GROUPS = {"new_person": subj, "new_recording": sess, "new_placement": unit}
out = {}
for name, split in splits.items():
    g = GROUPS[name]
    accs, preds = [], np.empty(len(y), dtype=object)
    for tr, te in split:
        assert not (set(g[tr]) & set(g[te])), f"group overlap in {name}"
        m = exrec.make_model("rf").fit(X[tr], y[tr])
        preds[te] = m.predict(X[te])
        accs.append(float((preds[te] == y[te]).mean()))
    out[name] = {"acc_mean": round(float(np.mean(accs)), 4), "acc_std": round(float(np.std(accs)), 4),
                 "per_fold": [round(a, 4) for a in accs]}
    print(f"  {name:14s} acc {out[name]['acc_mean']:.3f} +- {out[name]['acc_std']:.3f}  folds {out[name]['per_fold']}")

payload = {"note": "same features/model; only the grouping variable changes",
           "chance": round(1 / len(set(y)), 4), "splits": out,
           "script": "scripts/cv_grouping.py", "seed": 42}
json.dump(payload, open(os.path.join(OUT, "cv_grouping.json"), "w"), indent=1)
print("\nwrote results/cv_grouping.json")