
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import sys
import json
import time
import random
import shutil
import numpy as np
from multiprocessing import get_context

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "shared_dependencies"))
from normalize_util import clip_extreme_amplitude

EMOTION = os.environ.get("EMOTION", "negative")
ROOT = os.path.join(os.environ.get("OUT_ROOT", "/root/Untitled Folder 2/ocd_vs_healthy_analysis/epochs_mixed_outcome"),
                    EMOTION)
CONSOL = os.path.join(ROOT, "consolidated")
EMB_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "embeddings", EMOTION)
PHASES = ["fix", "overlap", "post_stim", "feedback", "blackscreen"]
EMB_DIM = 128
MAX_EPOCHS = 15
PATIENCE = 5
BATCH_SIZE = 64
N_GPU_WORKERS = int(os.environ.get("N_GPU_WORKERS", "4"))
GPU_DEVICE = os.environ.get("GPU_DEVICE", "cuda:0")


def make_subject_folds():
    subject = np.load(os.path.join(CONSOL, "subject.npy"), allow_pickle=True)
    subjects_unique = sorted(set(subject.tolist()))
    assert len(subjects_unique) == 47
    return [[s] for s in subjects_unique]


def train_and_extract_gpu(phase, test_subjects_set):
    import torch
    torch.manual_seed(0)
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "shared_dependencies"))
    from eegnet_model import EEGNetEncoder
    device = torch.device(GPU_DEVICE)

    arr = np.load(os.path.join(CONSOL, f"{phase}.npy"))
    subject = np.load(os.path.join(CONSOL, "subject.npy"), allow_pickle=True)
    group = np.load(os.path.join(CONSOL, "group.npy"))
    train_mask = np.array([s not in test_subjects_set for s in subject])

    arr_uv = clip_extreme_amplitude(arr * 1e6)
    X = arr_uv[train_mask]
    y = group[train_mask]
    n = len(X)
    rng = np.random.RandomState(0)
    perm = rng.permutation(n)
    n_val = max(1, int(0.1 * n))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    X_tr = torch.from_numpy(X[tr_idx]).float().to(device)
    y_tr = torch.from_numpy(y[tr_idx]).long().to(device)
    X_val = torch.from_numpy(X[val_idx]).float().to(device)
    y_val = torch.from_numpy(y[val_idx]).long().to(device)

    n_times = arr_uv.shape[2]
    model = EEGNetEncoder(n_channels=arr_uv.shape[1], emb_dim=EMB_DIM, n_times=n_times).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    crit = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

    best_val = float("inf")
    best_state = None
    trigger = 0
    n_tr = len(X_tr)
    for epoch in range(MAX_EPOCHS):
        model.train()
        eperm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, BATCH_SIZE):
            idx = eperm[i:i + BATCH_SIZE]
            opt.zero_grad()
            loss = crit(model(X_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = crit(model(X_val), y_val).item()
        if vloss < best_val - 1e-4:
            best_val = vloss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            trigger = 0
        else:
            trigger += 1
            if trigger >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    Xall = torch.from_numpy(arr_uv).float().to(device)
    embs = []
    with torch.no_grad():
        for i in range(0, len(Xall), 1024):
            _, e = model(Xall[i:i + 1024], return_embedding=True)
            embs.append(e.cpu().numpy())
    return np.concatenate(embs, axis=0), best_val


def worker(args):
    fold_idx, test_subjects, phase = args
    t0 = time.time()
    out_dir = os.path.join(EMB_OUT, f"subj{fold_idx}")
    os.makedirs(out_dir, exist_ok=True)
    outpath = os.path.join(out_dir, f"{phase}.npy")
    if os.path.exists(outpath):
        return fold_idx, phase, 0.0, "skipped"
    try:
        emb, val_loss = train_and_extract_gpu(phase, set(test_subjects))
    except Exception as e:
        return fold_idx, phase, time.time() - t0, f"ERROR: {type(e).__name__}: {str(e)[:200]}"
    tmp = os.path.join(out_dir, f"{phase}.tmp{os.getpid()}.npy")
    np.save(tmp, emb.astype(np.float32))
    os.replace(tmp, outpath)
    dt = time.time() - t0
    print(f"  [{EMOTION}-47fold] subj{fold_idx} {phase:12s} val_loss={val_loss:.3f} time={dt:.1f}s", flush=True)
    return fold_idx, phase, dt, "done"


def main():
    os.makedirs(EMB_OUT, exist_ok=True)
    shutil.copy(os.path.join(ROOT, "metadata.csv"), os.path.join(EMB_OUT, "metadata.csv"))  # trial order of the embeddings
    folds = make_subject_folds()
    with open(os.path.join(EMB_OUT, "folds.json"), "w") as fh:
        json.dump({str(i): f for i, f in enumerate(folds)}, fh, indent=2)

    jobs = [(fold_idx, test_subjects, phase)
            for fold_idx, test_subjects in enumerate(folds)
            for phase in PHASES]
    random.Random(1).shuffle(jobs)
    print(f"[{EMOTION}-47fold] Total jobs: {len(jobs)} (47 subject-folds x {len(PHASES)} phases), device={GPU_DEVICE}, workers={N_GPU_WORKERS}", flush=True)

    ctx = get_context("spawn")
    t0 = time.time()
    # maxtasksperchild=1: a fresh process per job, so one CUDA OOM can't
    # poison a persistent worker's CUDA context for later jobs.
    with ctx.Pool(processes=N_GPU_WORKERS, maxtasksperchild=1) as pool:
        results = []
        for i, r in enumerate(pool.imap_unordered(worker, jobs), 1):
            results.append(r)
            if r[3].startswith("ERROR") or i % 50 == 0:
                print(f"[{i}/{len(jobs)}] fold={r[0]} {r[1]}: {r[3][:150]}", flush=True)
    n_errors = sum(1 for r in results if r[3].startswith("ERROR"))
    print(f"\n[{EMOTION}-47fold] {len(results)} jobs processed in {time.time() - t0:.1f}s total, {n_errors} errors (re-run this script to retry only the missing/errored ones)", flush=True)


if __name__ == "__main__":
    main()
