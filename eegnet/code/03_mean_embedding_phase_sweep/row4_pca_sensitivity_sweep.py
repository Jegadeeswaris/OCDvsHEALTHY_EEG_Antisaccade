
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
PHASE = "post_stim"
CANDIDATES = [2, 4, 8, 16, 32, 45]
TAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "03_mean_embedding_phase_sweep")


def row4_47fold(emo, n_pca):
    meta = pd.read_csv(os.path.join(PKG_EMB_ROOT, emo, "metadata.csv"))
    with open(os.path.join(PKG_EMB_ROOT, emo, "folds.json")) as fh:
        folds = json.load(fh)
    s2f = {subs[0]: int(i) for i, subs in folds.items()}
    subs = sorted(meta.subject.unique())
    assert len(subs) == 47 and all(s in s2f for s in subs)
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
        pca = PCA(n_components=n_pca).fit(A)
        clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit(pca.transform(A), y[tr])
        p[i] = clf.predict_proba(pca.transform(B))[0, 1]
    auc = roc_auc_score(y, p)
    return auc


def main():
    os.makedirs(TAB, exist_ok=True)
    rows = []
    for emo in EMOTIONS:
        for n_pca in CANDIDATES:
            auc = row4_47fold(emo, n_pca)
            rows.append(dict(emotion=emo, n_pca=n_pca, auc=round(auc, 4)))
            print(f"{emo:10} n_pca={n_pca:3d}  AUC={auc:.4f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(TAB, "T_row4_pca_sensitivity_sweep.csv"), index=False)
    print()
    print(df.pivot(index="n_pca", columns="emotion", values="auc").to_string())


if __name__ == "__main__":
    main()
