
import mne
import numpy as np
import os

mne.set_log_level('ERROR')
SRC_ROOT = os.environ.get(
    "RAW_EEG_ROOT", "/root/Untitled Folder 2/ocd_vs_healthy_analysis/preprocessed")
SFREQ = 500.0

EMOTIONS = {
    1: dict(name="neutral",  fix="Stimulus/S 11", ovl={"Stimulus/S 12"},
            task_correct="Stimulus/S 10", task_incorrect="Stimulus/S 17",
            fb="Stimulus/S 14", blk="Stimulus/S 15", correct="Stimulus/S51", incorrect="Stimulus/S41"),
    2: dict(name="positive", fix="Stimulus/S 21", ovl={"Stimulus/S 22","Stimulus/S 23"},
            task_correct="Stimulus/S 20", task_incorrect="Stimulus/S 27",
            fb="Stimulus/S 24", blk="Stimulus/S 25", correct="Stimulus/S52", incorrect="Stimulus/S42"),
    3: dict(name="negative", fix="Stimulus/S 31", ovl={"Stimulus/R  1","Stimulus/S 33"},
            task_correct="Stimulus/S 30", task_incorrect="Stimulus/S 37",
            fb="Stimulus/S 34", blk="Stimulus/S 35", correct="Stimulus/S53", incorrect="Stimulus/S43"),
}
FIX_CODES = {e["fix"]: e["name"] for e in EMOTIONS.values()}
FB_CODES = {e["fb"] for e in EMOTIONS.values()}
TASK_CODES = {e["task_correct"] for e in EMOTIONS.values()} | {e["task_incorrect"] for e in EMOTIONS.values()}


def full_trial_table(vhdr_path):
    raw = mne.io.read_raw_brainvision(vhdr_path, preload=False, verbose='ERROR')
    events, event_id = mne.events_from_annotations(raw, verbose='ERROR')
    inv = {v: k for k, v in event_id.items()}
    seq = [(int(e[0]), inv[e[2]]) for e in events]

    rows = []
    for i, (samp, lab) in enumerate(seq):
        if lab not in FIX_CODES:
            continue
        emo_name = FIX_CODES[lab]
        emo = next(e for e in EMOTIONS.values() if e["name"] == emo_name)
        fix_onset = samp
        ovl_onset = task_onset = fb_onset = blk_onset = None
        outcome = "no_response"
        rt_ms = None

        j = i + 1
        while j < len(seq) and seq[j][1] not in TASK_CODES:
            if seq[j][1] in emo["ovl"]:
                ovl_onset = seq[j][0]
            j += 1
            if j - i > 30:
                break
        if j < len(seq) and seq[j][1] == emo["task_correct"]:
            task_onset = seq[j][0]
            expected = "correct"
        elif j < len(seq) and seq[j][1] == emo["task_incorrect"]:
            task_onset = seq[j][0]
            expected = "incorrect"
        else:
            rows.append(dict(fix_ms=fix_onset/SFREQ*1000, emotion=emo_name, outcome="malformed",
                              ovl_ms=None, stim_ms=None, fb_ms=None, blk_ms=None, rt_ms=None))
            continue

        k = j + 1
        while k < len(seq) and seq[k][1] not in FB_CODES:
            if seq[k][1] == emo["correct"]:
                outcome = "correct"
                rt_ms = (seq[k][0] - task_onset) / SFREQ * 1000
            elif seq[k][1] == emo["incorrect"]:
                outcome = "incorrect"
                rt_ms = (seq[k][0] - task_onset) / SFREQ * 1000
            k += 1
            if k - j > 30:
                break
        if outcome == "no_response":
            outcome = f"no_response_marker_{expected}_path"
        if k < len(seq) and seq[k][1] == emo["fb"]:
            fb_onset = seq[k][0]

        m = k + 1
        while m < len(seq) and seq[m][1] != emo["blk"]:
            m += 1
            if m - k > 15:
                break
        if m < len(seq) and seq[m][1] == emo["blk"]:
            blk_onset = seq[m][0]

        rows.append(dict(
            fix_ms=round(fix_onset/SFREQ*1000, 1), emotion=emo_name, outcome=outcome,
            ovl_ms=round(ovl_onset/SFREQ*1000, 1) if ovl_onset else None,
            stim_ms=round(task_onset/SFREQ*1000, 1) if task_onset else None,
            fb_ms=round(fb_onset/SFREQ*1000, 1) if fb_onset else None,
            blk_ms=round(blk_onset/SFREQ*1000, 1) if blk_onset else None,
            rt_ms=round(rt_ms, 1) if rt_ms is not None else None,
        ))
    return rows


if __name__ == "__main__":
    import pandas as pd
    for group, sub in [("control", "mra1312"), ("OCD", "aap0308")]:
        path = f"{SRC_ROOT}/Antisaccade_{group}/{sub}_{group}_antisaccade_markers.vhdr"
        rows = full_trial_table(path)
        df = pd.DataFrame(rows)
        df.insert(0, "trial_num", range(len(df)))
        outpath = f"/root/Untitled Folder 2/ocd_vs_healthy_analysis/epochs/example_{group}_{sub}_full_trials.csv"
        df.to_csv(outpath, index=False)
        print(f"\n=== {sub} ({group}) ===")
        print(f"Total trials: {len(df)}")
        print(df["outcome"].value_counts())
        print(df["emotion"].value_counts())
        print(f"saved -> {outpath}")
