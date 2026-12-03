"""Diagnostic: what does GroupKFold actually put in each fold when sessions are the groups?

If the folds end up dominated by one subject, a "session split" is really a subject split with extra
steps, and the earlier 0.266 number means something other than "known person, new set".
"""
import os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import exrec
from sklearn.model_selection import GroupKFold

raw, y, subj, unit, sess = exrec.load_ptx()
print("windows", len(y), "sessions", len(set(sess)))

for name, groups in [("SUBJECT", subj), ("SESSION", sess)]:
    print(f"\n== grouped by {name}")
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(np.zeros(len(y)), y, groups)):
        tr_s = collections.Counter(subj[tr]); te_s = collections.Counter(subj[te])
        te_e = collections.Counter(y[te]); te_u = collections.Counter(unit[te])
        print(f"  fold {k}: test windows {len(te):5d} | subjects in test {dict(te_s)}")
        print(f"           exercises in test {sorted(te_e)} | units {sorted(te_u)}")
        # does the test fold contain a subject that is also in training?
        overlap = set(subj[te]) & set(subj[tr])
        print(f"           subjects present in BOTH train and test: {sorted(overlap)}")