
import os
import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
EMB_ROOT = os.path.join(HERE, "..", "..", "embeddings")
TAB = os.path.join(HERE, "..", "..", "results")
os.makedirs(TAB, exist_ok=True)

REGIONS = ["frontal", "central", "parietal", "temporal", "occipital"]
EMOTIONS = ["negative", "positive", "neutral"]
N_PCA = 8


def prep(emo, region):
    meta = pd.read_csv(os.path.join(EMB_ROOT, emo, "metadata.csv"))
    with open(os.path.join(EMB_ROOT, emo, region, "folds.json")) as fh:
        folds = json.load(fh)
    s2f = {subs[0]: int(i) for i, subs in folds.items()}
    subs = sorted(meta.subject.unique())
    y_true = np.array([int(meta.group[meta.subject == s].iloc[0] == "OCD") for s in subs])
    cache = {}

    def emb_of_fold(f):
        if f not in cache:
            E = np.load(os.path.join(EMB_ROOT, emo, region, f"subj{f}", "post_stim.npy"))
            cache[f] = np.stack([E[np.where(meta.subject.values == s)[0]].mean(0) for s in subs])
        return cache[f]

    fold_of_subj = [s2f[s] for s in subs]
    return subs, y_true, fold_of_subj, emb_of_fold


def loso_auc(y, fold_of_subj, emb_of_fold):
    n = len(y)
    p = np.zeros(n)
    for i in range(n):
        X = emb_of_fold(fold_of_subj[i])
        tr = np.array([j for j in range(n) if j != i])
        sc = StandardScaler().fit(X[tr])
        A, B = sc.transform(X[tr]), sc.transform(X[[i]])
        pca = PCA(n_components=N_PCA).fit(A)
        clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit(pca.transform(A), y[tr])
        p[i] = clf.predict_proba(pca.transform(B))[0, 1]
    return roc_auc_score(y, p), p


def main():
    per_subject_probs = {}
    for emo in EMOTIONS:
        for region in REGIONS:
            subs, y_true, fold_of_subj, emb_of_fold = prep(emo, region)
            auc, probs = loso_auc(y_true, fold_of_subj, emb_of_fold)
            print(f"{emo:10s} {region:10s} AUC={auc:.4f}", flush=True)
            per_subject_probs[(emo, region)] = (subs, y_true, probs)

    np.savez(os.path.join(TAB, "regional_per_subject_predictions.npz"),
             **{f"{emo}_{region}_y": v[1] for (emo, region), v in per_subject_probs.items()},
             **{f"{emo}_{region}_p": v[2] for (emo, region), v in per_subject_probs.items()},
             **{f"{emo}_{region}_subs": np.array(v[0]) for (emo, region), v in per_subject_probs.items()})


if __name__ == "__main__":
    main()
