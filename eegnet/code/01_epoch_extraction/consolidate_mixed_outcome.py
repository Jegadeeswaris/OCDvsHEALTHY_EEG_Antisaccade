
import numpy as np
import pandas as pd
import os
from joblib import Parallel, delayed

ROOT = os.environ.get("OUT_ROOT", "/root/Untitled Folder 2/ocd_vs_healthy_analysis/epochs_mixed_outcome")
PHASES = ["fix", "overlap", "post_stim", "feedback", "blackscreen"]
EMOTIONS = ["neutral", "positive", "negative"]


def main():
    for emotion in EMOTIONS:
        emo_root = os.path.join(ROOT, emotion)
        meta = pd.read_csv(os.path.join(emo_root, "metadata.csv"))
        trials_dir = os.path.join(emo_root, "trials")
        out_dir = os.path.join(emo_root, "consolidated")
        os.makedirs(out_dir, exist_ok=True)
        n = len(meta)
        print(f"{emotion}: {n} trials, consolidating {len(PHASES)} phases", flush=True)

        np.save(os.path.join(out_dir, "subject.npy"), meta["subject"].values)
        np.save(os.path.join(out_dir, "group.npy"), (meta["group"].values == "OCD").astype(np.int64))
        np.save(os.path.join(out_dir, "outcome.npy"), (meta["outcome"].values == "incorrect").astype(np.int64))
        np.save(os.path.join(out_dir, "rt_ms.npy"), meta["rt_ms"].values.astype(np.float32))

        rows = list(meta.itertuples(index=False))
        for phase in PHASES:
            def _load(row, phase=phase):
                fname = f"{row.subject}_{row.group}_{emotion}_trial{row.local_trial_idx:03d}_{phase}.npy"
                return np.load(os.path.join(trials_dir, fname))
            results = Parallel(n_jobs=-1, batch_size=64)(delayed(_load)(row) for row in rows)
            arr = np.stack(results).astype(np.float32)
            outpath = os.path.join(out_dir, f"{phase}.npy")
            np.save(outpath, arr)
            print(f"  {phase}: shape={arr.shape} -> {outpath}", flush=True)


if __name__ == "__main__":
    main()
