"""
Row 1: reaction-time coefficient of variation (RT-CV), one feature per
participant and emotion, LOSO logistic regression.

Self-checks against archived AUCs to 1e-3; raises if the reproduced
AUC has drifted (e.g. from an sklearn/numpy version change).
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
FEAT = os.path.join(HERE, "..", "features")
TAB = os.path.join(HERE, "..", "results")
os.makedirs(TAB, exist_ok=True)

ARCHIVED_AUC = {"negative": 0.722826, "positive": 0.596014, "neutral": 0.663043}


def build(meta, emo):
    sub = meta[meta.emotion == emo]
    subs = sorted(sub.subject.unique())
    cv = {}
    for s in subs:
        rt = sub[sub.subject == s].rt_ms.values.astype(float)
        assert len(rt) == 25, f"{emo}/{s}: expected 25 trials, got {len(rt)}"
        cv[s] = rt.std() / (rt.mean() + 1e-8)
    group_of = meta.drop_duplicates("subject").set_index("subject")["group"]
    y = np.array([int(group_of[s] == "OCD") for s in subs])
    X = np.array([[cv[s]] for s in subs])
    return subs, X, y


def loso_auc(X, y):
    n = len(y)
    p = np.zeros(n)
    for i in range(n):
        tr = np.array([j for j in range(n) if j != i])
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit(sc.transform(X[tr]), y[tr])
        p[i] = clf.predict_proba(sc.transform(X[[i]]))[0, 1]
    return roc_auc_score(y, p), p


def main():
    meta = pd.read_csv(os.path.join(FEAT, "rt_metadata.csv"))
    for emo in ["negative", "positive", "neutral"]:
        subs, X, y = build(meta, emo)
        auc, probs = loso_auc(X, y)
        print(f"{emo}: AUC={auc:.6f}", flush=True)
        assert abs(auc - ARCHIVED_AUC[emo]) < 1e-3, (
            f"{emo}: reproduced AUC {auc:.6f} differs from archived {ARCHIVED_AUC[emo]:.6f} "
            f"by more than 1e-3 -- check environment/package versions before trusting results."
        )
        pd.DataFrame({"subject": subs, "y_true": y, "y_pred": (probs > 0.5).astype(int),
                      "y_prob_OCD": probs}).to_csv(
            os.path.join(TAB, f"T01_rt_cv_per_subject_{emo}.csv"), index=False)


if __name__ == "__main__":
    main()
