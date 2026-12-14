# Behavioral and amplitude-variability features (Table 8, Rows 1–3)

Participant-level leave-one-subject-out (LOSO) classification of OCD vs healthy controls
(n = 47; 24 OCD, 23 HC) from three feature sets, for each emotion (negative, positive, neutral):

| Script | Model | Features per participant and emotion |
|---|---|---|
| `code/row1_rt_cv.py` | RT-CV | 1: reaction-time coefficient of variation over 25 correct trials |
| `code/row2_amplitude_ttv.py` | Amplitude-TTV | 6: amplitude trial-to-trial variability in fixation, overlap, post-stimulus, feedback, black screen and presaccadic windows |
| `code/row3_rt_amp_ttv_combined.py` | RT-CV + Amplitude-TTV | 7: RT-CV plus the 6 TTV features |
| `code/compute_table8_metrics.py` | All three | Accuracy, AUC with 95% CI, sensitivity, specificity, F1 |

## Method

- **Classifier:** in each LOSO fold, a `StandardScaler` and a logistic regression (`class_weight="balanced"`,
  `max_iter=1000`) are fitted on the 46 training participants only, then applied to the held-out participant.
- **Threshold metrics:** accuracy, sensitivity, specificity and F1 at a probability threshold of 0.5.
- **AUC 95% CI:** percentile bootstrap over 20,000 participant resamples, `RandomState(0)`, rank-sum AUC.
- **Precision:** per-subject probabilities are saved at full precision. Rounding them would create ties that shift
  the recomputed AUC.

## Inputs (`features/`)

- `rt_metadata.csv`: one row per trial (subject, group, emotion, rt_ms). 25 correct trials per participant and emotion.
- `amplitude_ttv_by_phase_per_subject.csv`: one amplitude-TTV value per participant, emotion and phase.

Both were derived from the public dataset (Liaukovich et al., 2025, Mendeley Data,
https://doi.org/10.17632/fttr63xt5k.1). No raw EEG is needed to run these scripts.

## Run

```
cd code
python row1_rt_cv.py
python row2_amplitude_ttv.py
python row3_rt_amp_ttv_combined.py
python compute_table8_metrics.py
```

Requirements: Python 3.10, numpy, pandas and scikit-learn. Everything runs on CPU in a few seconds.

## Outputs (`results/`)

| File | Contents |
|---|---|
| `T0*_per_subject_{emotion}.csv` | Held-out prediction per participant: subject, y_true, y_pred, y_prob_OCD |
| `T_rows1to3_metrics_with_CI.csv` | The Table 8 values: accuracy, AUC (95% CI), sensitivity, specificity, F1 |
