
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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "shared_dependencies"))
from normalize_util import clip_extreme_amplitude
from eegnet_model import EEGNetEncoder

REGIONS = {
    "frontal":  ["Fp1", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8"],
    "central":  ["FC5", "FC3", "FC1", "FC2", "FC4", "FC6", "C5", "C3", "C1", "Cz", "C2", "C4", "C6"],
    "parietal": ["CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8"],
    "temporal": ["T7", "T8", "TP9", "TP7", "TP8", "TP10", "FT7", "FT8", "FT10"],
    "occipital": ["O1", "O2", "Oz", "PO7", "PO3", "POz", "PO4", "PO8"],
}

EMOTION = os.environ.get("EMOTION", "negative")
REGION = os.environ.get("REGION", "frontal")
PHASE = "post_stim"
ROOT = os.path.join(os.environ.get("OUT_ROOT", "/root/Untitled Folder 2/ocd_vs_healthy_analysis/epochs_mixed_outcome"),
                    EMOTION)
CONSOL = os.path.join(ROOT, "consolidated")
EMB_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "embeddings", EMOTION, REGION)
EMB_DIM = 128
MAX_EPOCHS = 15
PATIENCE = 5
BATCH_SIZE = 64
N_GPU_WORKERS = int(os.environ.get("N_GPU_WORKERS", "4"))
GPU_DEVICE = os.environ.get("GPU_DEVICE", "cuda:0")


def get_region_indices(emotion, region):
    with open(os.path.join(f"/root/Untitled Folder 2/ocd_vs_healthy_analysis/epochs_mixed_outcome/{emotion}", "channels.txt")) as fh:
        ch_names = [l.strip() for l in fh if l.strip()]
    assert len(ch_names) == 62, f"expected 62 channels, got {len(ch_names)}"
    region_names = REGIONS[region]
    idx = [ch_names.index(c) for c in region_names]
    assert len(idx) == len(region_names), f"missing channels for region {region}"
    return idx, ch_names


def make_subject_folds():
    return make_subject_folds_for(EMOTION)


def make_subject_folds_for(emotion):
    consol = os.path.join(f"/root/Untitled Folder 2/ocd_vs_healthy_analysis/epochs_mixed_outcome/{emotion}", "consolidated")
    subject = np.load(os.path.join(consol, "subject.npy"), allow_pickle=True)
    subjects_unique = sorted(set(subject.tolist()))
    assert len(subjects_unique) == 47
    return [[s] for s in subjects_unique]


def train_and_extract_gpu(test_subjects_set, region_idx):
    return train_and_extract_gpu_for(EMOTION, test_subjects_set, region_idx, GPU_DEVICE)


def train_and_extract_gpu_for(emotion, test_subjects_set, region_idx, gpu_device):
    import torch
    torch.manual_seed(0)
    device = torch.device(gpu_device)

    consol = os.path.join(f"/root/Untitled Folder 2/ocd_vs_healthy_analysis/epochs_mixed_outcome/{emotion}", "consolidated")
    arr = np.load(os.path.join(consol, f"{PHASE}.npy"))
    subject = np.load(os.path.join(consol, "subject.npy"), allow_pickle=True)
    group = np.load(os.path.join(consol, "group.npy"))
    train_mask = np.array([s not in test_subjects_set for s in subject])

    arr_uv = clip_extreme_amplitude(arr * 1e6)
    arr_uv = arr_uv[:, region_idx, :] 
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
    n_channels = arr_uv.shape[1]
    model = EEGNetEncoder(n_channels=n_channels, emb_dim=EMB_DIM, n_times=n_times).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    crit = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

    best_val, best_state, trigger = float("inf"), None, 0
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
            best_val, best_state, trigger = vloss, {k: v.clone() for k, v in model.state_dict().items()}, 0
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
    fold_idx, test_subjects, region_idx = args
    t0 = time.time()
    out_dir = os.path.join(EMB_OUT, f"subj{fold_idx}")
    os.makedirs(out_dir, exist_ok=True)
    outpath = os.path.join(out_dir, f"{PHASE}.npy")
    if os.path.exists(outpath):
        return fold_idx, "skipped"
    try:
        emb, val_loss = train_and_extract_gpu(set(test_subjects), region_idx)
    except Exception as e:
        return fold_idx, f"ERROR: {type(e).__name__}: {str(e)[:200]}"
    tmp = os.path.join(out_dir, f"{PHASE}.tmp{os.getpid()}.npy")
    np.save(tmp, emb.astype(np.float32))
    os.replace(tmp, outpath)
    dt = time.time() - t0
    print(f"  [{EMOTION}-{REGION}] subj{fold_idx} val_loss={val_loss:.3f} time={dt:.1f}s", flush=True)
    return fold_idx, "done"


def main():
    os.makedirs(EMB_OUT, exist_ok=True)
    # trial order of the embeddings, read by ../02_regional_classification
    shutil.copy(os.path.join(ROOT, "metadata.csv"), os.path.join(EMB_OUT, "..", "metadata.csv"))
    region_idx, ch_names = get_region_indices(EMOTION, REGION)
    print(f"[{EMOTION}-{REGION}] {len(region_idx)} channels: {REGIONS[REGION]}", flush=True)
    folds = make_subject_folds()
    with open(os.path.join(EMB_OUT, "folds.json"), "w") as fh:
        json.dump({str(i): f for i, f in enumerate(folds)}, fh, indent=2)

    jobs = [(fold_idx, test_subjects, region_idx) for fold_idx, test_subjects in enumerate(folds)]
    random.Random(1).shuffle(jobs)
    print(f"[{EMOTION}-{REGION}] Total jobs: {len(jobs)}, device={GPU_DEVICE}, workers={N_GPU_WORKERS}", flush=True)

    ctx = get_context("spawn")
    t0 = time.time()
    with ctx.Pool(processes=N_GPU_WORKERS, maxtasksperchild=1) as pool:
        results = list(pool.imap_unordered(worker, jobs))
    n_errors = sum(1 for _, st in results if st.startswith("ERROR"))
    print(f"\n[{EMOTION}-{REGION}] {len(results)} jobs done in {time.time() - t0:.1f}s, {n_errors} errors", flush=True)


if __name__ == "__main__":
    main()
