# Matched SICKLE representation probe

The cohort is the 240 historical training questions (150 plots) and 24 historical validation questions (18 other plots) from the matched v9 pilot. The same records, prompts, metadata, and pooled RGB baseline are shared across views. Plot identity is excluded from the feature vector. This is an internal diagnostic of predictive accessibility.

- **Physical summaries** use the frozen cache of pooled visible and full Sentinel-2 features. The original uncompressed incremental nonvisible block is a separate sensitivity check.
- **Stage 1** uses the cached spatial tokens from the pilot's common frozen encoder. The downstream sinusoidal day-offset embedding is removed before taking spatial means and standard deviations and the same family of eight temporal summaries. The readout excludes explicit band tokens, consistent with the pilot.
- **Query-Former** uses the frozen v9 Stage-2 query token slots before projection into the language model. Invalid slots are zero-masked and the remaining tensor is flattened in slot order. All 528 paired feature requests are label-blind Stage-2 forwards. There is no language-model decoding or training.

Every matched view adds the corresponding RGB or full-spectrum block to the same metadata and pooled RGB baseline. Each added block is standardized and compressed to eight PCA components within the training fold. The direct pooled-MSI increment is also compared with the common baseline at eight components and, separately, with the uncompressed 144 nonvisible features. These choices are fixed before scoring.

Five plot-grouped outer folds estimate out-of-fold performance on training plots. Four group folds within each outer fit select ridge alpha or logistic C using the common fixed grid. Categorical encoders, scalers and PCA are fit within the appropriate training folds. The final model for each view is selected with grouped CV on all training plots, then evaluated once on historical validation. Report crop accuracy and macro F1, and transplanting-day MAE and ±7-day hits. Positive paired effects denote improved accuracy or lower MAE. The aggregate reports per-plot gains, the number of improved, tied and worsened plots, and the equal-plot effect after excluding the best plot. Plot intervals are descriptive and do not account for reuse, task selection, or dependence among nested-CV estimates.

The current mechanism statement is suitable for the manuscript:

> On a reused historical validation cohort, adding pooled MSI features reduced transplanting-date MAE, but this improvement was not reproduced in training-fold evaluation. Separately, targeted interventions showed that spectral inputs affected language-model predictions without establishing an accuracy advantage for correctly paired MSI.

## Results

The registered run completed 528 feature-only forwards and verified the frozen Stage-2 fingerprint before and after extraction. Stage-1 and Query-Former blocks both had 4,096 values before reduction. All six CPU tests passed. The transplanting-day estimates below use 120 nested held-fold questions from 86 training plots and 12 historical validation questions from nine plots. Positive gains mean lower MAE after adding or substituting full-spectrum features.

| Comparison | Nested OOF RGB → MSI MAE (days) | Nested gain (days) | Historical Val RGB → MSI MAE (days) | Historical gain (days) |
|---|---:|---:|---:|---:|
| Matched eight-component physical summaries | 6.57 → 6.93 | −0.36 | 6.07 → 5.26 | +0.81 |
| Direct nonvisible increment, eight components | 6.54 → 6.91 | −0.38 | 6.15 → 5.06 | +1.10 |
| Direct nonvisible increment, uncompressed | 6.54 → 6.82 | −0.29 | 6.15 → 4.43 | +1.72 |
| Matched eight-component Stage 1 | 6.89 → 6.97 | −0.08 | 5.50 → 5.29 | +0.21 |
| Matched eight-component Query-Former | 7.01 → 7.51 | −0.50 | 5.66 → 5.90 | −0.24 |

On historical validation, seven of nine transplanting plots improved under each direct nonvisible-summary increment. With the most improved plot excluded, the remaining equal-plot MAE reductions were 0.84 days (eight components) and 1.04 days (uncompressed). The uncompressed increment changed ±7-day hits from 9/12 to 8/12. The matched Stage-1 contrast's equal-plot gain after removing its best plot was −0.07 days. With the same accuracy metric, crop gains also varied by comparison and split. All preprocessing, fold selections, crop results and descriptive intervals appear in the aggregate.

The historical decrease in transplanting-day MAE is not isolated to one plot. Its absence even at the physical-summary level in nested training estimates prevents localizing a reliable loss of spectral predictive accessibility to either the encoder or Query-Former. [Aggregate results and audit](../experiment_results/sickle_representation_probe_20261203.json)
