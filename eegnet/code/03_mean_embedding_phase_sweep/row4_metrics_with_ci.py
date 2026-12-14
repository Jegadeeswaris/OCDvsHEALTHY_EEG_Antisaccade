
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results", "03_mean_embedding_phase_sweep")
EMOTIONS = ["negative", "positive", "neutral"]
THRESH = 0.5
R = 20000


def _vectorized_auc(Y, P):
    Rn, n = Y.shape
    order = np.argsort(P, axis=1)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[np.arange(Rn)[:, None], order] = np.arange(1, n + 1)
    n_pos = Y.sum(axis=1)
    n_neg = n - n_pos
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((ranks * Y).sum(axis=1) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def auc_ci(y_true, y_prob, seed=0):
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(y_true), size=(R, len(y_true)))
    aucs = _vectorized_auc(y_true[idx], y_prob[idx])
    aucs = aucs[np.isfinite(aucs)]
    return np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)


def main():
    rows = []
    for emo in EMOTIONS:
        df = pd.read_csv(os.path.join(RES, f"row4_mean_embedding_per_subject_{emo}.csv"))
        y, p = df.y_true.values, df.y_prob.values
        pred = (p >= THRESH).astype(int)
        tp = int(((y == 1) & (pred == 1)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
        fp = int(((y == 0) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
        lo, hi = auc_ci(y.astype(float), p.astype(float))
        auc = roc_auc_score(y, p)
        rows.append(dict(model="EEGNet mean-embedding", emotion=emo, n=len(y),
                         accuracy=round((tp + tn) / len(y), 3), auc=round(auc, 3), auc_exact=round(auc, 6),
                         auc_ci_low=round(lo, 3), auc_ci_high=round(hi, 3),
                         sensitivity=round(tp / (tp + fn), 3), specificity=round(tn / (tn + fp), 3),
                         f1=round(f1_score(y, pred, zero_division=0), 3)))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "T_row4_metrics_with_CI.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
