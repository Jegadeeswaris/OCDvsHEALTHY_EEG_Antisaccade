
import os
import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

PKG_EMB_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "embeddings")
EMOTIONS = ["negative", "positive", "neutral"]
N_PCA = 8
PHASE = "post_stim"
TAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "03_mean_embedding_phase_sweep")


def run(emo):
    meta = pd.read_csv(os.path.join(PKG_EMB_ROOT, emo, "metadata.csv"))
    with open(os.path.join(PKG_EMB_ROOT, emo, "folds.json")) as fh:
        folds = json.load(fh)
    s2f = {subs[0]: int(i) for i, subs in folds.items()}
    subs = sorted(meta.subject.unique())
    y = np.array([int(meta.group[meta.subject == s].iloc[0] == "OCD") for s in subs])
    cache = {}

    def emb_of_fold(f):
        if f not in cache:
            E = np.load(os.path.join(PKG_EMB_ROOT, emo, f"subj{f}", f"{PHASE}.npy"))
            cache[f] = {s: E[np.where(meta.subject.values == s)[0]].mean(0) for s in subs}
        return cache[f]

    n = len(subs)
    p = np.zeros(n)
    for i in range(n):
        fold_i = emb_of_fold(s2f[subs[i]])
        X = np.stack([fold_i[s] for s in subs])
        tr = np.array([j for j in range(n) if j != i])
        sc = StandardScaler().fit(X[tr])
        A, B = sc.transform(X[tr]), sc.transform(X[[i]])
        pca = PCA(n_components=N_PCA).fit(A)
        clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit(pca.transform(A), y[tr])
        p[i] = clf.predict_proba(pca.transform(B))[0, 1]
    auc = roc_auc_score(y, p)
    df = pd.DataFrame(dict(subject=subs, y_true=y, y_prob=p))
    df.to_csv(os.path.join(TAB, f"row4_mean_embedding_per_subject_{emo}.csv"), index=False)
    print(f"{emo}: AUC={auc:.4f}")


if __name__ == "__main__":
    for emo in EMOTIONS:
        run(emo)
