# Matched SICKLE representation probe

The cohort is the 240 historical training questions (150 plots) and 24 historical validation questions (18 other plots) from the matched v9 pilot. The same records, prompts, metadata, and pooled RGB baseline are shared across views. Plot identity is excluded from the feature vector. This is an internal diagnostic of predictive accessibility.

- **Physical summaries** use the frozen cache of pooled visible and full Sentinel-2 features. The original uncompressed incremental nonvisible block is a separate sensitivity check.
- **Stage 1** uses the cached spatial tokens from the pilot's common frozen encoder. The downstream sinusoidal day-offset embedding is removed before taking spatial means and standard deviations and the same family of eight temporal summaries. The readout excludes explicit band tokens, consistent with the pilot.
- **Query-Former** uses the frozen v9 Stage-2 query token slots before projection into the language model. Invalid slots are zero-masked and the remaining tensor is flattened in slot order. All 528 paired feature requests are label-blind Stage-2 forwards. There is no language-model decoding or training.

Every matched view adds the corresponding RGB or full-spectrum block to the same metadata and pooled RGB baseline. Each added block is standardized and compressed to eight PCA components within the training fold. The direct pooled-MSI increment is also compared with the common baseline at eight components and, separately, with the uncompressed 144 nonvisible features. These choices are fixed before scoring.

Five plot-grouped outer folds estimate out-of-fold performance on training plots. Four group folds within each outer fit select ridge alpha or logistic C using the common fixed grid. Encoders, scalers and PCA are fit within the appropriate training folds. The final model for each view is selected with grouped CV on all training plots, then evaluated once on historical validation. Report crop accuracy and macro F1, and transplanting-day MAE and ±7-day hits. Positive paired effects denote improved accuracy or lower MAE. The aggregate reports per-plot gains, the number of improved, tied and worsened plots, and the equal-plot effect after excluding the best plot. Plot intervals are descriptive and do not account for reuse, task selection, or dependence among nested-CV estimates.

The current mechanism statement is suitable for the manuscript:

> On a reused historical validation cohort, adding pooled MSI features reduced transplanting-date MAE, but this improvement was not reproduced in training-fold evaluation. Separately, targeted interventions showed that spectral inputs affected language-model predictions without establishing an accuracy advantage for correctly paired MSI.
