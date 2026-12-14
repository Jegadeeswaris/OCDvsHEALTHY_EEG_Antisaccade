
import json
import os
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

PKG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..") 
EMB_ROOT = os.path.join(PKG, "embeddings")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "04_architecture_screen")
OUT_PRED = os.path.join(RES, "predictions_NOLEAK")
os.makedirs(OUT_PRED, exist_ok=True)

EMOTIONS = ["negative", "positive", "neutral"]
CAPS = {"neutral": 44, "positive": 25, "negative": 27}
EMB_DIM = 128
SEED = 0
MAX_EPOCHS, PATIENCE, MINIBATCH, LR, WD = 150, 20, 10, 5e-4, 1e-2
GRAD_CLIP = 1.0
LABEL_SMOOTH = 0.1
N_WORKERS = 48
N_BOOT = 20000


# data 
def load_subject_tensors(emotion):
    meta = pd.read_csv(os.path.join(EMB_ROOT, emotion, "metadata.csv"))
    with open(os.path.join(EMB_ROOT, emotion, "folds.json")) as fh:
        folds = json.load(fh)
    s2f = {subs[0]: int(i) for i, subs in folds.items()}
    subs = sorted(meta.subject.unique())
    y = np.array([int(meta.group[meta.subject == s].iloc[0] == "OCD") for s in subs])
    max_trials = CAPS[emotion]
    return meta, s2f, subs, y, max_trials


def build_padded(emotion, fold_idx, meta, subs, max_trials):
    E = np.load(os.path.join(EMB_ROOT, emotion, f"subj{fold_idx}", "post_stim.npy"))
    out_x, out_mask = {}, {}
    for s in subs:
        idx = np.where(meta.subject.values == s)[0]
        idx = idx[np.argsort(meta["local_trial_idx"].values[idx])]
        x = np.zeros((max_trials, EMB_DIM), dtype=np.float32)
        mask = np.zeros(max_trials, dtype=bool)
        n_s = len(idx)
        x[:n_s] = E[idx]
        mask[:n_s] = True
        out_x[s] = x
        out_mask[s] = mask
    return out_x, out_mask


# models
class CausalConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, dilation=1, dropout=0.3):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
        self.pad = pad
        self.proj = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = self.conv(x)[:, :, :-self.pad] if self.pad else self.conv(x)
        res = x if self.proj is None else self.proj(x)
        return self.dropout(self.act(out + res))


class TCN(nn.Module):
    """TCN: 3 causal convolutional blocks (dilations 1, 2, 4), masked mean pooling, linear head."""
    def __init__(self, emb_dim=EMB_DIM, hidden=32, dropout=0.3):
        super().__init__()
        self.blocks = nn.Sequential(
            CausalConvBlock(emb_dim, hidden, 3, 1, dropout),
            CausalConvBlock(hidden, hidden, 3, 2, dropout),
            CausalConvBlock(hidden, hidden, 3, 4, dropout),
        )
        self.head = nn.Linear(hidden, 2)

    def forward(self, x, mask):
        out = self.blocks(x.transpose(1, 2)).transpose(1, 2)
        mf = mask.unsqueeze(-1).float()
        pooled = (out * mf).sum(1) / mf.sum(1).clamp(min=1)
        return self.head(pooled)


class GRUModel(nn.Module):
    def __init__(self, emb_dim=EMB_DIM, hidden=32, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(emb_dim, hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x, mask):
        lengths = mask.sum(1).clamp(min=1).long().cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)
        return self.head(self.dropout(h[-1]))


class TransformerModel(nn.Module):
    def __init__(self, emb_dim=EMB_DIM, dropout=0.3):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model=emb_dim, nhead=2, dim_feedforward=64,
                                            dropout=dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Linear(emb_dim, 2)

    def forward(self, x, mask):
        out = self.enc(x, src_key_padding_mask=~mask)
        mf = mask.unsqueeze(-1).float()
        pooled = (out * mf).sum(1) / mf.sum(1).clamp(min=1)
        return self.head(pooled)


class AttentionMIL(nn.Module):
    """Gated attention pooling (Ilse et al. 2018)."""
    def __init__(self, emb_dim=EMB_DIM, hidden=32, dropout=0.3):
        super().__init__()
        self.V = nn.Linear(emb_dim, hidden)
        self.U = nn.Linear(emb_dim, hidden)
        self.w = nn.Linear(hidden, 1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(emb_dim, 2)

    def forward(self, x, mask):
        a = torch.tanh(self.V(x)) * torch.sigmoid(self.U(x))
        scores = self.w(a).squeeze(-1)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        pooled = (weights * x).sum(1)
        return self.head(self.dropout(pooled))


class BiLSTMModel(nn.Module):
    """BiLSTM over the trial sequence with masked mean pooling (Table 7 "BiLSTM").
    The convolutional stage is the EEGNet encoder that produced the trial embeddings."""
    def __init__(self, emb_dim=EMB_DIM, hidden=16, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, 2)

    def forward(self, x, mask):
        lengths = mask.sum(1).clamp(min=1).long().cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        mf = mask.unsqueeze(-1).float()
        pooled = (out * mf).sum(1) / mf.sum(1).clamp(min=1)
        return self.head(self.dropout(pooled))


class HierarchicalAttention(nn.Module):
    """Hierarchical attention: BiLSTM over the trial sequence followed by gated attention
    pooling over trials, rather than mean pooling. No region-level attention stage,
    because all models here use whole-scalp embeddings."""
    def __init__(self, emb_dim=EMB_DIM, hidden=16, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        out_dim = 2 * hidden
        self.V = nn.Linear(out_dim, hidden)
        self.U = nn.Linear(out_dim, hidden)
        self.w = nn.Linear(hidden, 1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(out_dim, 2)

    def forward(self, x, mask):
        lengths = mask.sum(1).clamp(min=1).long().cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        a = torch.tanh(self.V(out)) * torch.sigmoid(self.U(out))
        scores = self.w(a).squeeze(-1)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        pooled = (weights * out).sum(1)
        return self.head(self.dropout(pooled))


MODEL_BUILDERS = {
    "tcn": TCN, "gru": GRUModel, "transformer": TransformerModel,
    "attnmil": AttentionMIL, "bilstm": BiLSTMModel,
    "hierarchical_attention": HierarchicalAttention,
}


# training 
def train_one_fold(args):
    model_name, emotion, test_subject, fold_idx, meta, subs, max_trials, y_arr = args
    torch.set_num_threads(1)  
    torch.manual_seed(SEED)
    out_x, out_mask = build_padded(emotion, fold_idx, meta, subs, max_trials)
    y_of = {s: int(yy) for s, yy in zip(subs, y_arr)}

   
    tr_subj = [s for s in subs if s != test_subject]

    def batch(subj_list):
        xb = np.stack([out_x[s] for s in subj_list])
        mb = np.stack([out_mask[s] for s in subj_list])
        yb = np.array([y_of[s] for s in subj_list])
        return (torch.from_numpy(xb).float(), torch.from_numpy(mb).bool(),
                torch.from_numpy(yb).long())

    model = MODEL_BUILDERS[model_name]()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    crit = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)

    
    best_train, best_state, trigger = float("inf"), None, 0
    for epoch in range(MAX_EPOCHS):
        model.train()
        eperm = np.random.RandomState(SEED + epoch).permutation(len(tr_subj))
        epoch_loss, n_batches = 0.0, 0
        for i in range(0, len(eperm), MINIBATCH):
            bidx = eperm[i:i + MINIBATCH]
            bsubj = [tr_subj[j] for j in bidx]
            Xb, Mb, Yb = batch(bsubj)
            opt.zero_grad()
            loss = crit(model(Xb, Mb), Yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            epoch_loss += loss.item()
            n_batches += 1
        train_loss = epoch_loss / max(n_batches, 1)
        if train_loss < best_train - 1e-4:
            best_train, best_state, trigger = train_loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            trigger += 1
            if trigger >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    Xt, Mt, _ = batch([test_subject])
    with torch.no_grad():
        prob = torch.softmax(model(Xt, Mt), dim=1)[0, 1].item()
    return test_subject, prob


def run_model_emotion(model_name, emotion):
    meta, s2f, subs, y, max_trials = load_subject_tensors(emotion)
    jobs = [(model_name, emotion, s, s2f[s], meta, subs, max_trials, y) for s in subs]
    t0 = time.time()
    with get_context("spawn").Pool(N_WORKERS) as pool:
        results = pool.map(train_one_fold, jobs)
    probs = {s: p for s, p in results}
    y_true = y
    y_prob = np.array([probs[s] for s in subs])
    auc = roc_auc_score(y_true, y_prob)
    print(f"[{model_name}/{emotion}] AUC={auc:.4f} ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame({"subject": subs, "y_true": y_true, "y_prob_OCD": y_prob}).to_csv(
        os.path.join(OUT_PRED, f"{model_name}_{emotion}.csv"), index=False)
    return subs, y_true, y_prob, auc


def bootstrap_ci(y, p, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    aucs = []
    while len(aucs) < N_BOOT:
        idx = rng.integers(0, n, n)
        ys = y[idx]
        if ys.min() == ys.max():
            continue
        aucs.append(roc_auc_score(ys, p[idx]))
    return np.percentile(aucs, [2.5, 97.5])


def metrics_at_threshold(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    acc = (tp + tn) / len(y)
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    return acc, sens, spec, f1


def main():
    rows = []
    for model_name in ["tcn", "gru", "transformer", "attnmil", "bilstm", "hierarchical_attention"]:
        for emotion in EMOTIONS:
            subs, y_true, y_prob, auc = run_model_emotion(model_name, emotion)
            lo, hi = bootstrap_ci(y_true, y_prob)
            acc, sens, spec, f1 = metrics_at_threshold(y_true, y_prob)
            rows.append(dict(model=model_name, emotion=emotion, n=len(subs),
                             accuracy=round(acc, 3), auc=round(auc, 4),
                             ci95_lo=round(float(lo), 4), ci95_hi=round(float(hi), 4),
                             sensitivity=round(sens, 3), specificity=round(spec, 3),
                             f1=round(f1, 3)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "matched_comparison_results_NOLEAK.csv"), index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
