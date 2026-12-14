# EEGNet embeddings, phase selection, architecture screen and hierarchical attention

This folder has the learned-representation part of the study: everything built on top of EEGNet trial
embeddings. It produces Table 6 (phase comparison), Table 7 (architecture screen), the EEGNet
mean-embedding and hierarchical-attention rows of Table 8, and Figure 4 (ablation). The sample is 47
participants (24 OCD, 23 healthy controls), and every model is evaluated with leave-one-subject-out (LOSO)
validation.

## How the pipeline fits together

The code runs in five steps, one folder each:

1. **`01_epoch_extraction/`** cuts each trial of the raw BrainVision recordings into phase windows
   (fixation, overlap, post-stimulus, feedback, black screen). It keeps both correct and incorrect trials, up to
   27 negative, 25 positive and 44 neutral trials per participant, and then stacks them per emotion. This step
   needs the raw Mendeley data and MNE. Its output (epoch arrays) is not included. (§2.5)
2. **`02_encoder_training/`** trains the EEGNet encoders. For every emotion, phase and LOSO fold, one encoder is
   trained on the 46 training participants, then used to turn every trial into a 128-number embedding. This
   step needs a GPU. (§2.8, Fig. 2a)
3. **`03_mean_embedding_phase_sweep/`** averages each participant's trial embeddings and classifies them
   (StandardScaler → PCA with 8 components → balanced logistic regression). It does this for each of the five
   phases (Table 6) and for the post-stimulus phase on its own (Table 8). It also runs a check that the result
   doesn't hinge on the choice of 8 PCA components (Discussion). It runs on CPU in about a minute.
4. **`04_architecture_screen/`** compares six sequence and pooling models on the post-stimulus embeddings,
   with a single seed: TCN, GRU, transformer, attention-MIL, BiLSTM and hierarchical attention. Results go to
   `matched_comparison_results_NOLEAK.csv`, with per-subject predictions in `predictions_NOLEAK/`. It runs on CPU
   in about 30 minutes. (Table 7)
5. **`05_hierarchical_attention/`** evaluates the selected model, hierarchical attention, with five seeds
   (Table 8), and runs the six single-component ablations A1–A6 (Figure 4). It runs on CPU in about 55 minutes.

## About the embeddings

The embeddings are not included. Step 02 creates them in `embeddings/{emotion}/` (`metadata.csv`, `folds.json` and
`subj{k}/{phase}.npy`), and steps 03–05 read them from there. Regenerated embeddings may give slightly different
numbers, because GPU training isn't perfectly deterministic. You don't need them to check the reported results:
every table value comes from the per-subject held-out predictions saved in `results/`.

## Running steps 03–05

```
cd code/03_mean_embedding_phase_sweep
python row4_mean_embedding_per_subject.py    # post-stimulus predictions for each participant (Table 8)
python row4_metrics_with_ci.py               # Table 8 metrics for the EEGNet mean-embedding model
python row4_pca_sensitivity_sweep.py         # PCA 2–45 components check
python phase_sweep_ci.py                     # five-phase comparison (Table 6)

cd ../04_architecture_screen
python matched_architecture_comparison_NOLEAK.py   # all six architectures (Table 7)

cd ../05_hierarchical_attention
python hierarchical_attention_5seed_NOLEAK_parallel.py
python hierarchical_attention_ablation_NOLEAK.py   # needs the 5-seed results, which it uses as A0
```

Steps 04 and 05 use multiprocessing, so run them as scripts rather than from a notebook.

## Keeping the evaluation leak-free

- A participant's embeddings always come from the encoder of the fold that left that participant out.
- The downstream models are trained on all 46 remaining participants.
- Early stopping watches the training loss (patience 20) instead of a validation split. A validation split
  would leak: its participants' embeddings come from an encoder trained on their own labels.
- No hyperparameters were tuned for any architecture.

## How closely this reproduces the paper

Table 7, Table 8 (both the EEGNet mean-embedding and hierarchical-attention rows) and Figure 4 reproduce
exactly.

For Table 6, 9 of the 15 cells reproduce exactly. The other six differ by 0.003 at most:
- **Negative and neutral feedback:** the AUC comes out 1/552 higher, meaning one of the 552 OCD–control pairs swaps
  order. Two held-out probabilities are nearly tied, and the tie resolves differently on different platforms.
- **Neutral fixation and black screen:** a CI endpoint moves by 0.001, because the value sits on a rounding
  boundary.
- **Post-stimulus row:** the paper reports the Table 8 values here. Those use a different bootstrap
  (`RandomState(0)`, vectorized) from the one in this script.

The original run behind Table 6 is included as
`results/03_mean_embedding_phase_sweep/T_phase_sweep_with_CI_original_server_run.csv`. It also contains a
pre-stimulus phase, which the paper does not report.

All confidence intervals are percentile bootstraps over 20,000 participant resamples.

## Requirements

Python 3.10 with torch 2.5.1, numpy, pandas and scikit-learn. A CPU is enough for steps 03–05. Step 01 also needs
MNE and joblib, and step 02 needs a CUDA GPU.
