# OCD vs healthy controls: behavioral and EEG features during an emotional antisaccade task

This repository holds the code and results for "Classifying OCD from Behavioral and EEG Features During an
Emotional Antisaccade Task: An Exploratory Secondary Analysis"

Reanalysed a public EEG dataset (Liaukovich, Khayrullina & Martynova, 2025, *Preprocessed EEG recordings during
an emotional antisaccade task*, Mendeley Data V1, https://doi.org/10.17632/fttr63xt5k.1) to see how well
behavioral and EEG features distinguish 24 people with OCD from 23 healthy controls. Every model is evaluated with
leave-one-subject-out validation: each participant is predicted by a model that never saw their data.

## What's in each folder

- **`behavioral/`**: reaction-time variability, EEG amplitude trial-to-trial variability, and the two combined
  (Table 8, first three models). Everything runs on CPU in a few seconds from two small feature files that are
  included, and it reproduces the paper exactly.
- **`eegnet/`**: the learned EEG representations:
  - the five-phase comparison (Table 6)
  - the EEGNet mean-embedding model (Table 8)
  - the PCA robustness check (Discussion)
  - the six-architecture screen (Table 7)
  - hierarchical attention with five seeds (Table 8) and its ablation (Figure 4)
- **`regional/`**: the same EEGNet approach restricted to one scalp region at a time (Table 9, Figure 6).

## Requirements

Python 3.10 with numpy, pandas, scikit-learn and torch 2.5.1. MNE and joblib are needed only for epoch extraction.
