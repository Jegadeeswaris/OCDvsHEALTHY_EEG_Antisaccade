"""


  A1 no_lstm        gated attention directly over the 128-d embeddings
  A2 no_attention   BiLSTM + masked mean pooling
  A3 no_lstm_no_att masked mean of embeddings + linear head
  A4 uni_lstm       unidirectional LSTM (hidden 16) instead of BiLSTM
  A5 plain_att      non-gated attention (tanh only) instead of gated
  A6 shuffled_order full model, valid trials randomly permuted per subject
                    (fixed permutation per seed, applied at train AND test)


"""
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "04_architecture_screen"))
import matched_architecture_comparison_NOLEAK as m 

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "05_hierarchical_attention")
A0_DIR = os.path.join(HERE, "hierarchical_5seed_NOLEAK")
OUT_DIR = os.path.join(HERE, "hierarchical_ablation_NOLEAK")
os.makedirs(OUT_DIR, exist_ok=True)

SEEDS = [0, 1, 2, 3, 4]
N_WORKERS = max(1, (os.cpu_count() or 2) - 1)
HIDDEN = 16

VARIANTS = {
    "A1_no_lstm":        dict(rnn=None,   pool="gated"),
    "A2_no_attention":   dict(rnn="bi",   pool="mean"),
    "A3_no_lstm_no_att": dict(rnn=None,   pool="mean"),
    "A4_uni_lstm":       dict(rnn="uni",  pool="gated"),
    "A5_plain_att":      dict(rnn="bi",   pool="plain"),
    "A6_shuffled_order": dict(rnn="bi",   pool="gated", shuffle=True),
}


class AblationModel(nn.Module):
    """HierarchicalAttention with switchable recurrent stage and pooling.
    rnn="bi", pool="gated" reproduces m.HierarchicalAttention exactly."""
    def __init__(self, rnn="bi", pool="gated", emb_dim=m.EMB_DIM, hidden=HIDDEN, dropout=0.3, **_):
        super().__init__()
        self.rnn, self.pool = rnn, pool
        if rnn is not None:
            self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=(rnn == "bi"))
            out_dim = hidden * (2 if rnn == "bi" else 1)
        else:
            out_dim = emb_dim
        if pool in ("gated", "plain"):
            self.V = nn.Linear(out_dim, hidden)
            if pool == "gated":
                self.U = nn.Linear(out_dim, hidden)
            self.w = nn.Linear(hidden, 1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(out_dim, 2)

    def forward(self, x, mask):
        out = x
        if self.rnn is not None:
            lengths = mask.sum(1).clamp(min=1).long().cpu()
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
            out, _ = self.lstm(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        if self.pool == "mean":
            mf = mask.unsqueeze(-1).float()
            pooled = (out * mf).sum(1) / mf.sum(1).clamp(min=1)
        else:
            a = torch.tanh(self.V(out))
            if self.pool == "gated":
                a = a * torch.sigmoid(self.U(out))
            scores = self.w(a).squeeze(-1).masked_fill(~mask, float("-inf"))
            pooled = (torch.softmax(scores, dim=1).unsqueeze(-1) * out).sum(1)
        return self.head(self.dropout(pooled))


_cache = {}


def _data(emotion):
    if emotion not in _cache:
        _cache[emotion] = m.load_subject_tensors(emotion)
    return _cache[emotion]


def train_one_fold(args):
    variant, emotion, seed, test_subject = args
    cfg = VARIANTS[variant]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    meta, s2f, subs, y_arr, max_trials = _data(emotion)
    out_x, out_mask = m.build_padded(emotion, s2f[test_subject], meta, subs, max_trials)
    if cfg.get("shuffle"):
        rng = np.random.RandomState(1000 + seed)
        for s in subs:  
            n_s = int(out_mask[s].sum())
            out_x[s][:n_s] = out_x[s][:n_s][rng.permutation(n_s)]
    y_of = {s: int(yy) for s, yy in zip(subs, y_arr)}

    tr_subj = [s for s in subs if s != test_subject]

    def batch(subj_list):
        xb = np.stack([out_x[s] for s in subj_list])
        mb = np.stack([out_mask[s] for s in subj_list])
        yb = np.array([y_of[s] for s in subj_list])
        return (torch.from_numpy(xb).float(), torch.from_numpy(mb).bool(),
                torch.from_numpy(yb).long())

    model = AblationModel(**cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=m.LR, weight_decay=m.WD)
    crit = nn.CrossEntropyLoss(label_smoothing=m.LABEL_SMOOTH)

    
    best_train, best_state, trigger = float("inf"), None, 0
    for epoch in range(m.MAX_EPOCHS):
        model.train()
        eperm = np.random.RandomState(seed + epoch).permutation(len(tr_subj))
        epoch_loss, n_batches = 0.0, 0
        for i in range(0, len(eperm), m.MINIBATCH):
            bsubj = [tr_subj[j] for j in eperm[i:i + m.MINIBATCH]]
            Xb, Mb, Yb = batch(bsubj)
            opt.zero_grad()
            loss = crit(model(Xb, Mb), Yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), m.GRAD_CLIP)
            opt.step()
            epoch_loss += loss.item()
            n_batches += 1
        train_loss = epoch_loss / max(n_batches, 1)
        if train_loss < best_train - 1e-4:
            best_train, best_state, trigger = train_loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            trigger += 1
            if trigger >= m.PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    Xt, Mt, _ = batch([test_subject])
    with torch.no_grad():
        prob = torch.softmax(model(Xt, Mt), dim=1)[0, 1].item()
    return variant, emotion, seed, test_subject, prob


def pred_path(variant, emotion, seed):
    if variant == "A0_full":
        return os.path.join(A0_DIR, f"hierarchical_attention_{emotion}_seed{seed}.csv")
    return os.path.join(OUT_DIR, f"{variant}_{emotion}_seed{seed}.csv")


def seed_avg_probs(variant, emotion, subs):
    per_seed = [pd.read_csv(pred_path(variant, emotion, seed)).set_index("subject").loc[subs, "y_prob_OCD"].values
                for seed in SEEDS]
    return np.mean(per_seed, axis=0)


def paired_bootstrap_delta(y, p_var, p_ref, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = []
    while len(deltas) < m.N_BOOT:
        idx = rng.integers(0, n, n)
        ys = y[idx]
        if ys.min() == ys.max():
            continue
        deltas.append(roc_auc_score(ys, p_var[idx]) - roc_auc_score(ys, p_ref[idx]))
    deltas = np.array(deltas)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = min(1.0, 2 * min((deltas <= 0).mean(), (deltas >= 0).mean()))
    return lo, hi, p


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def main():
    subs_of, y_of = {}, {}
    for emotion in m.EMOTIONS:
        _, _, subs, y, _ = _data(emotion)
        subs_of[emotion], y_of[emotion] = subs, np.asarray(y)

    todo = [(v, e, seed) for v in VARIANTS for e in m.EMOTIONS for seed in SEEDS
            if not os.path.exists(pred_path(v, e, seed))]
    jobs = [(v, e, seed, s) for v, e, seed in todo for s in subs_of[e]]
    print(f"{len(todo)} variant/emotion/seed runs to do = {len(jobs)} fold-trainings on {N_WORKERS} workers", flush=True)

    t0 = time.time()
    if jobs:
        probs, remaining = {}, {k: len(subs_of[k[1]]) for k in todo}
        with get_context("spawn").Pool(N_WORKERS) as pool:
            for k, (v, e, seed, s, p) in enumerate(pool.imap_unordered(train_one_fold, jobs, chunksize=2), 1):
                probs[(v, e, seed, s)] = p
                remaining[(v, e, seed)] -= 1
                if remaining[(v, e, seed)] == 0:  # write each seed's file as soon as it completes
                    subs = subs_of[e]
                    pp = np.array([probs[(v, e, seed, s2)] for s2 in subs])
                    pd.DataFrame({"subject": subs, "y_true": y_of[e], "y_prob_OCD": pp}).to_csv(
                        pred_path(v, e, seed), index=False)
                    print(f"  [{v} {e} seed={seed}] AUC={roc_auc_score(y_of[e], pp):.4f}  "
                          f"({k}/{len(jobs)}, {time.time()-t0:.0f}s)", flush=True)

    rows = []
    for emotion in m.EMOTIONS:
        subs, y = subs_of[emotion], y_of[emotion]
        p_ref = seed_avg_probs("A0_full", emotion, subs)
        block = []
        for v in ["A0_full"] + list(VARIANTS):
            p = seed_avg_probs(v, emotion, subs)
            auc = roc_auc_score(y, p)
            lo, hi = m.bootstrap_ci(y, p)
            acc, sens, spec, f1 = m.metrics_at_threshold(y, p)
            seed_aucs = [roc_auc_score(y, pd.read_csv(pred_path(v, emotion, s)).set_index("subject")
                                       .loc[subs, "y_prob_OCD"].values) for s in SEEDS]
            row = dict(variant=v, emotion=emotion, n=len(subs), auc=round(auc, 4),
                       ci95_lo=round(float(lo), 4), ci95_hi=round(float(hi), 4),
                       seed_auc_mean=round(float(np.mean(seed_aucs)), 4),
                       seed_auc_sd=round(float(np.std(seed_aucs, ddof=1)), 4),
                       accuracy=round(acc, 3), sensitivity=round(sens, 3),
                       specificity=round(spec, 3), f1=round(f1, 3))
            if v == "A0_full":
                row.update(delta_auc=0.0, delta_ci95_lo=np.nan, delta_ci95_hi=np.nan, p_boot=np.nan)
            else:
                dlo, dhi, pb = paired_bootstrap_delta(y, p, p_ref)
                row.update(delta_auc=round(auc - roc_auc_score(y, p_ref), 4),
                           delta_ci95_lo=round(float(dlo), 4), delta_ci95_hi=round(float(dhi), 4),
                           p_boot=round(float(pb), 4))
            block.append(row)
        adj = holm([r["p_boot"] for r in block[1:]])
        block[0]["p_holm"] = np.nan
        for r, a in zip(block[1:], adj):
            r["p_holm"] = round(float(a), 4)
        rows += block
        print(f"[{emotion}] summary done", flush=True)

    df = pd.DataFrame(rows)
    out_csv = os.path.join(HERE, "hierarchical_attention_ablation_NOLEAK_results.csv")
    df.to_csv(out_csv, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.to_string(index=False))
    print(f"\nSaved to: {out_csv}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
