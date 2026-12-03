# SICKLE incremental spectral feature probe

This internal diagnostic asks whether pooled nonvisible Sentinel-2 features add predictive value beyond the same acquisition metadata and RGB features. It reuses exactly the 240 training questions and 24 historical validation questions from the matched v9 pilot. `PLOT_ID` is used for grouping only. No new independent holdout is claimed.

The three nested inputs are regional-season metadata, metadata plus pooled visible-band features, and metadata plus visible and nonvisible features. Shared metadata comprises the published river region (with missingness retained), standard season, year, acquisition count, date endpoints, and simple temporal summaries. Crop labels, event dates, yield, and plot identifiers are excluded from the feature vector. Eight temporal summaries of per-plot band means and standard deviations yield 48 RGB and 144 additional spectral features from the existing frozen feature cache. The cached acquisition count is checked against the registered dates.

Crop identification uses multinomial logistic regression. The transplanting-day regressor is ridge. Five `GroupKFold` folds on training plots choose logistic C or ridge alpha from 0.01, 0.1, 1, 10, and 100. Categorical encoding and numeric scaling are fit within each training fold. The chosen configuration is refit on training records before validation targets are materialized. The three views use the same folds but each has its own training-only regularization selection.

Report crop accuracy and macro F1, and transplanting-day MAE and the number of predictions within seven days. Report metadata-to-RGB and RGB-to-full-spectrum incremental differences with paired plot-cluster bootstrap intervals on the unchanged historical validation records. Positive differences denote improved accuracy or reduced MAE. This small internal cohort supports descriptive comparisons and cannot establish stable generalization or a causal dependence on correct spectral pairing.

## Results

The completed run is `sickle_feature_increment_20261203_v2`. The initial run stopped during training CV because the installed SciPy API no longer accepts an argument used by the old default ridge solver. V2 used the SVD solver for the same ridge objective and retained the registered features, folds, and regularization grid. Four CPU tests passed.

| Inputs | Crop accuracy | Crop macro F1 | Transplant MAE (days) | Transplant within seven days |
|---|---:|---:|---:|---:|
| Metadata | 9/12 (75.0%) | 0.737 | 6.77 | 7/12 |
| Metadata + RGB | 10/12 (83.3%) | 0.832 | 6.15 | 9/12 |
| Metadata + RGB + additional MSI | 8/12 (66.7%) | 0.655 | 4.43 | 8/12 |

The additional bands reduced transplanting-day MAE by 1.72 days relative to metadata + RGB (paired 95% plot-cluster interval 0.10 to 3.40 days of reduction, nine plots). Crop accuracy fell 16.7 percentage points (paired 95% interval −41.7 to 0.0 points, ten plots). These exploratory intervals are reported without multiplicity adjustment. The transplant MAE and seven-day threshold capture different aspects of the error distribution.

The selected transplanting-day models had training-fold CV MAEs of 6.33 days for metadata, 6.54 for metadata + RGB, and 6.82 for the full feature set. The holdout ranking therefore differs from the training-fold selection scores. The pooled spectral probe suggests additional information for transplanting-day estimation on this historical validation cohort. With the frozen language model, targeted perturbations change some predictions while the correctly paired MSI condition has yet to show an accuracy advantage over the targeted mismatches. The two results motivate checking which aspects of the feature predictor's signal survive spatial tokenization, temporal aggregation, and the query-to-language interface. [Feature results](../experiment_results/sickle_feature_increment_20261203.json) · [Frozen language-model diagnostics](../experiment_results/sickle_targeted_spectral_probe_20261203.json)
