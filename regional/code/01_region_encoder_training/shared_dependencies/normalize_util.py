"""
Signal cleanup utilities, applied before any model input.

1. clip_extreme_amplitude: winsorize per-sample amplitude at a fixed
   physiologically-plausible threshold. Motivation: QC audit found a
   handful of catastrophic single-trial-single-channel spikes (e.g.
   mmi0712/P3 max=85,680uV, omn0904/FC6 max=46,713uV -- both channels
   are otherwise completely normal, median ~4-5uV, only 1-8 of 75
   trials affected). This is standard EEG practice (a fixed amplitude
   bound, not adaptive), applied uniformly to all subjects/channels --
   not cherry-picked to the flagged subjects -- so it only ever
   affects genuinely implausible values.

2. normalize_per_trial: per-trial, per-channel z-score. Tried and
   found to REDUCE downstream classifier performance relative to the
   simple x1e6 scaling (0.478 vs 0.605 AUC on the positive-emotion
   region+phase model) -- likely because it also destroys genuine
   amplitude information on well-behaved trials, not just outliers.
   Kept here for reference/comparison but not the recommended default;
   clip_extreme_amplitude is the targeted, less destructive fix.
"""
import numpy as np

CLIP_THRESHOLD_UV = 150.0  # standard EEG artifact-rejection amplitude bound


def clip_extreme_amplitude(X_uv, threshold=CLIP_THRESHOLD_UV):
    """X_uv: array already in microvolts (any shape). Winsorizes in place-safe way."""
    return np.clip(X_uv, -threshold, threshold)


def normalize_per_trial(X):
    """X: (n_trials, n_channels, n_times) -> z-scored per trial per channel."""
    mean = X.mean(axis=2, keepdims=True)
    std = X.std(axis=2, keepdims=True) + 1e-8
    return (X - mean) / std
