"""Per-class recall on RecoFit, from the cached feature matrix.

Writes results/recofit_perclass.json so the figure generator never has to hardcode a number.
Requires data/recofit_features.pkl (created by prototype_recofit.py).
"""
import json, os, pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import confusion_matrix, accuracy_score

CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "data", "recofit_features.pkl")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

X, y, g = pickle.load(open(CACHE, "rb"))
print("windows", X.shape, "subjects", len(set(g)), "classes", len(set(y)))

preds = np.empty(len(y), dtype=object)
for tr, te in GroupKFold(n_splits=10).split(X, y, g):
    assert not (set(g[tr]) & set(g[te]))
    m = RandomForestClassifier(300, n_jobs=-1, random_state=42, min_samples_leaf=3)
    preds[te] = m.fit(X[tr], y[tr]).predict(X[te])

labs = sorted(set(y))
cm = confusion_matrix(y, preds, labels=labs)
recall = (cm.diagonal() / cm.sum(axis=1))
support = cm.sum(axis=1)

top = np.argsort(recall)[::-1]
payload = {
    "dataset": "RecoFit (Microsoft Research), 94 subjects, acc+gyro, 50 Hz",
    "evaluation": "leave-one-subject-out, 10 folds, RandomForest(300)",
    "acc": round(float(accuracy_score(y, preds)), 4),
    "chance": round(1.0 / len(labs), 4),
    "n_classes": len(labs),
    "per_class": [{"label": str(labs[i]), "recall": round(float(recall[i]), 4),
                   "support": int(support[i])} for i in top],
    "script": "scripts/recofit_perclass.py",
    "seed": 42,
}
os.makedirs(OUT, exist_ok=True)
json.dump(payload, open(os.path.join(OUT, "recofit_perclass.json"), "w"), indent=1)
print("acc", payload["acc"], "chance", payload["chance"])
print("best:", [(d["label"], d["recall"]) for d in payload["per_class"][:5]])
print("worst:", [(d["label"], d["recall"]) for d in payload["per_class"][-5:]])
