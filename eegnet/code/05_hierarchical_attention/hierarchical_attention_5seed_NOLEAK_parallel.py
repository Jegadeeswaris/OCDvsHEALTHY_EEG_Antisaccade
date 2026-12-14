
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
OUT_DIR = os.path.join(HERE, "hierarchical_5seed_NOLEAK")
os.makedirs(OUT_DIR, exist_ok=True)

SEEDS = [0, 1, 2, 3, 4]
N_WORKERS = max(1, (os.cpu_count() or 2) - 1)

_cache = {}


def _data(emotion):
    if emotion not in _cache:
        _cache[emotion] = m.load_subject_tensors(emotion)
    return _cache[emotion]


def train_one_fold(args):
    emotion, seed, test_subject = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    meta, s2f, subs, y_arr, max_trials = _data(emotion)
    out_x, out_mask = m.build_padded(emotion, s2f[test_subject], meta, subs, max_trials)
    y_of = {s: int(yy) for s, yy in zip(subs, y_arr)}

    tr_subj = [s for s in subs if s != test_subject]

    def batch(subj_list):
        xb = np.stack([out_x[s] for s in subj_list])
        mb = np.stack([out_mask[s] for s in subj_list])
        yb = np.array([y_of[s] for s in subj_list])
        return (torch.from_numpy(xb).float(), torch.from_numpy(mb).bool(),
                torch.from_numpy(yb).long())

    model = m.HierarchicalAttention()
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
    return emotion, seed, test_subject, prob


def main():
    subs_of, y_of = {}, {}
    jobs = []
    for emotion in m.EMOTIONS:
        _, _, subs, y, _ = _data(emotion)
        subs_of[emotion] = subs
        y_of[emotion] = np.asarray(y)
        jobs += [(emotion, seed, s) for seed in SEEDS for s in subs]

    print(f"{len(jobs)} fold-trainings on {N_WORKERS} workers", flush=True)
    t0 = time.time()
    probs = {}
    with get_context("spawn").Pool(N_WORKERS) as pool:
        for k, (emotion, seed, s, p) in enumerate(pool.imap_unordered(train_one_fold, jobs), 1):
            probs[(emotion, seed, s)] = p
            if k % 47 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} done ({time.time()-t0:.0f}s)", flush=True)

    final_rows = []
    for emotion in m.EMOTIONS:
        subs, y = subs_of[emotion], y_of[emotion]
        per_seed = []
        for seed in SEEDS:
            p = np.array([probs[(emotion, seed, s)] for s in subs])
            per_seed.append(p)
            pd.DataFrame({"subject": subs, "y_true": y, "y_prob_OCD": p}).to_csv(
                os.path.join(OUT_DIR, f"hierarchical_attention_{emotion}_seed{seed}.csv"), index=False)
            print(f"[{emotion} seed={seed}] single-seed AUC={roc_auc_score(y, p):.4f}", flush=True)

        
        y_prob = np.mean(per_seed, axis=0)
        auc = roc_auc_score(y, y_prob)
        lo, hi = m.bootstrap_ci(y, y_prob)
        acc, sens, spec, f1 = m.metrics_at_threshold(y, y_prob)
        print(f"=== [{emotion}] 5-SEED AVERAGED  AUC={auc:.4f} (95% CI {lo:.4f}-{hi:.4f}) ===", flush=True)
        final_rows.append(dict(
            model="hierarchical_attention_5seed_NOLEAK", emotion=emotion, n=len(subs),
            accuracy=round(acc, 3), auc=round(auc, 4),
            ci95_lo=round(float(lo), 4), ci95_hi=round(float(hi), 4),
            sensitivity=round(sens, 3), specificity=round(spec, 3), f1=round(f1, 3),
        ))

    df = pd.DataFrame(final_rows)
    out_csv = os.path.join(HERE, "hierarchical_attention_5seed_NOLEAK_results.csv")
    df.to_csv(out_csv, index=False)
    print("\nFinal 5-seed-averaged results:")
    print(df.to_string(index=False))
    print(f"\nSaved to: {out_csv}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
