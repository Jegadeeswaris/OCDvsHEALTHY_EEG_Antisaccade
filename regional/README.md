# Regional EEGNet analysis (Table 9, Figure 6)

This analysis asks a simple question: how well does EEG from a single scalp region, on its own, tell OCD apart
from healthy controls? It uses the same 47 participants (24 OCD, 23 healthy controls), only the post-stimulus
phase, and leave-one-subject-out (LOSO) validation, like the rest of the study.

The five regions are defined in advance:

| Region | Channels |
|---|---|
| Frontal (16) | Fp1, Fp2, AF7, AF3, AFz, AF4, AF8, F7, F5, F3, F1, Fz, F2, F4, F6, F8 |
| Central (13) | FC5, FC3, FC1, FC2, FC4, FC6, C5, C3, C1, Cz, C2, C4, C6 |
| Parietal (16) | CP5, CP3, CP1, CPz, CP2, CP4, CP6, P7, P5, P3, P1, Pz, P2, P4, P6, P8 |
| Temporal (9) | T7, T8, TP9, TP7, TP8, TP10, FT7, FT8, FT10 |
| Occipital (8) | O1, O2, Oz, PO7, PO3, POz, PO4, PO8 |

## How it works

1. **Train the regional encoders** (`code/01_region_encoder_training/train_region_encoders_gpu.py`). For each
   emotion, region and LOSO fold, an EEGNet encoder is trained on that region's channels only, using the 46
   training participants. It then embeds every trial. This step needs a GPU and the mixed-outcome epochs from
   `../eegnet/code/01_epoch_extraction`. Set `OUT_ROOT` to that epoch folder, and `EMOTION` and `REGION` to choose
   what to train.
2. **Classify** (`code/02_regional_classification/regional_discrimination_analysis.py`). For each of the 15
   region × emotion cells, each participant's trial embeddings are averaged and classified with the same pipeline
   as the whole-scalp model: StandardScaler → PCA with 8 components → balanced logistic regression, LOSO. Every
   participant's held-out probability is saved to `results/regional_per_subject_predictions.npz`.
3. **Compute the Table 9 numbers** (`code/02_regional_classification/regional_metrics_with_ci.py`). This gives
   accuracy, sensitivity, specificity and F1 at a 0.5 threshold, and the AUC with a 95% percentile-bootstrap CI
   (20,000 participant resamples, `RandomState(0)`). It's the same method as Table 8. The output is
   `results/T_regional_metrics_with_CI.csv`.

## What's included

The regional embeddings are not included, so steps 1 and 2 only run after you regenerate them with step 1.
Regenerated embeddings may give slightly different numbers, because GPU training isn't perfectly deterministic.
The held-out predictions behind Table 9 are included, so step 3 runs straight away and reproduces Table 9 exactly:

```
cd code/02_regional_classification
python regional_metrics_with_ci.py
```

After regenerating the embeddings, run the classifier first:

```
python regional_discrimination_analysis.py
python regional_metrics_with_ci.py
```
