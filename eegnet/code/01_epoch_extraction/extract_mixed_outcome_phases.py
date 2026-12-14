
import os
import sys
import glob
import numpy as np
import pandas as pd
import mne

sys.path.insert(0, os.path.dirname(__file__))
from subject_pair_full_trials import full_trial_table

mne.set_log_level('ERROR')

SRC_ROOT = os.environ.get(
    "RAW_EEG_ROOT", "/root/Untitled Folder 2/ocd_vs_healthy_analysis/preprocessed")
# subject/group list of the 47 analysed participants (shared with the behavioral analysis)
BALANCED_META = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                             "behavioral", "features", "rt_metadata.csv")
OUT_ROOT = os.environ.get(
    "OUT_ROOT", "/root/Untitled Folder 2/ocd_vs_healthy_analysis/epochs_mixed_outcome")
SFREQ = 500.0
DROP_CHANNELS = {"FT9"}

EMOTIONS = ["neutral", "positive", "negative"]
CAPS = {"neutral": 44, "positive": 25, "negative": 27}

PHASE_WINDOWS = {
    # name: (onset_ms_col, n_samples, direction)
    "fix":         ("fix_ms", 350, "fwd"),
    "overlap":     ("ovl_ms", 100, "fwd"),
    "post_stim":   ("stim_ms", 400, "fwd"),
    "feedback":    ("fb_ms", 500, "fwd"),
    "blackscreen": ("blk_ms", 500, "fwd"),
}


def find_vhdr(subject, group):
    folder = "Antisaccade_control" if group == "control" else "Antisaccade_OCD"
    for f in glob.glob(os.path.join(SRC_ROOT, folder, f"{subject}_*.vhdr")):
        return f
    raise FileNotFoundError(subject)


def extract_subject_emotion(data, eeg_picks, ch_names_kept, subject, group, trials_df, emotion, out_dir):
    n_samples_total = data.shape[1]

    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for local_idx, row in enumerate(trials_df.itertuples(index=False)):
        ok = True
        segs = {}
        for phase, (col, n_samp, direction) in PHASE_WINDOWS.items():
            onset_ms = getattr(row, col)
            if onset_ms is None or (isinstance(onset_ms, float) and np.isnan(onset_ms)):
                ok = False
                break
            onset = int(round(onset_ms / 1000.0 * SFREQ))
            if direction == "fwd":
                start, end = onset, onset + n_samp
            else:
                start, end = onset - n_samp, onset
            if start < 0 or end > n_samples_total:
                ok = False
                break
            segs[phase] = data[eeg_picks, start:end]
        if not ok:
            continue
        for phase, seg in segs.items():
            fname = f"{subject}_{group}_{emotion}_trial{local_idx:03d}_{phase}.npy"
            np.save(os.path.join(out_dir, fname), seg.astype(np.float32))
        rows.append(dict(subject=subject, group=group, local_trial_idx=local_idx,
                          emotion=emotion, rt_ms=row.rt_ms, outcome=row.outcome))
    return rows, ch_names_kept


def main():
    bal_meta = pd.read_csv(BALANCED_META)
    subj_group = bal_meta.drop_duplicates("subject").set_index("subject")["group"].to_dict()
    all_subjects = sorted(subj_group.keys())

    all_rows = {emotion: [] for emotion in EMOTIONS}
    ch_names_seen = None
    for s in all_subjects:
        group = subj_group[s]
        vhdr = find_vhdr(s, group)
        raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose='ERROR')
        data = raw.get_data()
        ch_names = raw.ch_names
        eeg_picks = [i for i in mne.pick_types(raw.info, eeg=True, eog=False, misc=False)
                     if ch_names[i] not in DROP_CHANNELS]
        ch_names_kept = [ch_names[i] for i in eeg_picks]
        ch_names_seen = ch_names_kept

        trials = pd.DataFrame(full_trial_table(vhdr))
        for emotion in EMOTIONS:
            cap = CAPS[emotion]
            out_trials_dir = os.path.join(OUT_ROOT, emotion, "trials")
            sub = trials[(trials.emotion == emotion) & (trials.outcome.isin(["correct", "incorrect"]))]
            sub = sub.sort_values("fix_ms").iloc[:cap].reset_index(drop=True)
            rows, _ = extract_subject_emotion(data, eeg_picks, ch_names_kept, s, group, sub, emotion, out_trials_dir)
            all_rows[emotion].extend(rows)
            print(f"  {s} ({group}) {emotion}: {len(rows)}/{cap} trials "
                  f"({sum(1 for r in rows if r['outcome']=='incorrect')} incorrect)", flush=True)
        del data, raw

    for emotion in EMOTIONS:
        meta_out = pd.DataFrame(all_rows[emotion])
        os.makedirs(os.path.join(OUT_ROOT, emotion), exist_ok=True)
        meta_out.to_csv(os.path.join(OUT_ROOT, emotion, "metadata.csv"), index=False)
        with open(os.path.join(OUT_ROOT, emotion, "channels.txt"), "w") as fh:
            fh.write("\n".join(ch_names_seen))
        print(f"\nTOTAL {emotion}: {len(meta_out)} trials (expect up to {len(all_subjects)*CAPS[emotion]})")
        print(meta_out.groupby(["group", "outcome"]).size())


if __name__ == "__main__":
    main()
