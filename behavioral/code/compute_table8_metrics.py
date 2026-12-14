
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(HERE, "..", "results")
EMOTIONS = ["negative", "positive", "neutral"]
THRESH = 0.5
R = 20000
ROWS = [("RT-CV", "T01_rt_cv_per_subject"),
        ("Amplitude-TTV", "T02_amplitude_ttv_per_subject"),
        ("RT-CV + Amplitude-TTV", "T03_rt_amp_ttv_combined_per_subject")]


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


def metrics(y_true, y_prob):
    y_pred = (y_prob >= THRESH).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum()); tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum()); fn = int(((y_true == 1) & (y_pred == 0)).sum())
    lo, hi = auc_ci(y_true.astype(float), y_prob.astype(float))
    auc = roc_auc_score(y_true, y_prob)
    return dict(n=len(y_true), accuracy=round((tp + tn) / len(y_true), 3),
                auc=round(auc, 3), auc_exact=round(auc, 6),
                auc_ci_low=round(lo, 3), auc_ci_high=round(hi, 3),
                sensitivity=round(tp / (tp + fn), 3), specificity=round(tn / (tn + fp), 3),
                f1=round(f1_score(y_true, y_pred, zero_division=0), 3))


def main():
    rows = []
    for name, prefix in ROWS:
        for emo in EMOTIONS:
            df = pd.read_csv(os.path.join(TAB, f"{prefix}_{emo}.csv"))
            rows.append(dict(model=name, emotion=emo, **metrics(df.y_true.values, df.y_prob_OCD.values)))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(TAB, "T_rows1to3_metrics_with_CI.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
