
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
