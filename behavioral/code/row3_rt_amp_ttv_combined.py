"""
Row 3: RT-CV combined with amplitude-TTV, 7 features per participant
and emotion, LOSO logistic regression.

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

PHASES6 = ["fix", "overlap", "post_stim", "feedback", "blackscreen", "presaccadic"]
ARCHIVED_AUC = {"negative": 0.764493, "positive": 0.713768, "neutral": 0.621377}


def build(ttv, meta, emo):
    sub_meta = meta[meta.emotion == emo]
    subs = sorted(sub_meta.subject.unique())
    cv = {}
    for s in subs:
        rt = sub_meta[sub_meta.subject == s].rt_ms.values.astype(float)
        cv[s] = rt.std() / (rt.mean() + 1e-8)
    X = np.zeros((len(subs), 7))
    X[:, 0] = [cv[s] for s in subs]
    for j, ph in enumerate(PHASES6):
        sub = ttv[(ttv.phase == ph) & (ttv.emotion == emo)].set_index("subject")
        X[:, j + 1] = [sub.loc[s, "amp_ttv"] for s in subs]
    group_of = meta.drop_duplicates("subject").set_index("subject")["group"]
    y = np.array([int(group_of[s] == "OCD") for s in subs])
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
    ttv = pd.read_csv(os.path.join(FEAT, "amplitude_ttv_by_phase_per_subject.csv"))
    meta = pd.read_csv(os.path.join(FEAT, "rt_metadata.csv"))
    for emo in ["negative", "positive", "neutral"]:
        subs, X, y = build(ttv, meta, emo)
        auc, probs = loso_auc(X, y)
        print(f"{emo}: AUC={auc:.6f}", flush=True)
        assert abs(auc - ARCHIVED_AUC[emo]) < 1e-3, (
            f"{emo}: reproduced AUC {auc:.6f} differs from archived {ARCHIVED_AUC[emo]:.6f} "
            f"by more than 1e-3 -- check environment/package versions before trusting results."
        )
        pd.DataFrame({"subject": subs, "y_true": y, "y_pred": (probs > 0.5).astype(int),
                      "y_prob_OCD": probs}).to_csv(
            os.path.join(TAB, f"T03_rt_amp_ttv_combined_per_subject_{emo}.csv"), index=False)


if __name__ == "__main__":
    main()
