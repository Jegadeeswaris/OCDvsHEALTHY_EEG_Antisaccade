
import json
import os

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
EMB_ROOT = os.path.join(HERE, "..", "..", "embeddings")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "03_mean_embedding_phase_sweep")
EMOTIONS = ["negative", "positive", "neutral"]
PHASES = ["fix", "overlap", "post_stim", "feedback", "blackscreen"]  
N_PCA = 8
N_BOOT = 20000
SEED = 0


def held_out_probs(emo, phase):
    meta = pd.read_csv(os.path.join(EMB_ROOT, emo, "metadata.csv"))
    with open(os.path.join(EMB_ROOT, emo, "folds.json")) as fh:
        folds = json.load(fh)
    s2f = {subs[0]: int(i) for i, subs in folds.items()}
    subs = sorted(meta.subject.unique())
    y = np.array([int(meta.group[meta.subject == s].iloc[0] == "OCD") for s in subs])
    cache = {}

    def emb_of_fold(f):
        if f not in cache:
            E = np.load(os.path.join(EMB_ROOT, emo, f"subj{f}", f"{phase}.npy"))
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
    return y, p


def bootstrap_ci(y, p, rng):
    n = len(y)
    aucs = []
    while len(aucs) < N_BOOT:
        idx = rng.integers(0, n, n)
        ys = y[idx]
        if ys.min() == ys.max():
            continue
        aucs.append(roc_auc_score(ys, p[idx]))
    return np.percentile(aucs, [2.5, 97.5])


def main():
    rows, probs = [], {}
    for emo in EMOTIONS:
        for phase in PHASES:
            y, p = held_out_probs(emo, phase)
            auc = roc_auc_score(y, p)
            probs[f"{emo}_{phase}_y"] = y
            probs[f"{emo}_{phase}_p"] = p
            rng = np.random.default_rng(SEED)
            lo, hi = bootstrap_ci(y, p, rng)
            rows.append(dict(emotion=emo, phase=phase, auc=round(auc, 4),
                             ci95_lo=round(float(lo), 4), ci95_hi=round(float(hi), 4)))
            print(rows[-1], flush=True)
    np.savez(os.path.join(OUT, "phase_sweep_heldout_probs.npz"), **probs)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "T_phase_sweep_with_CI.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
