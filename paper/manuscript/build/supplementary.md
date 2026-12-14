# Supplementary Materials

**How Well Do Machine-Learning Flood Extent Models Transfer to Unseen Regions? A Global Assessment with 879 Flood Events**

**Table S1.** Area of applicability (AOA) on each unseen continent under two dissimilarity-index (DI) thresholds (XGBoost, all predictors).

| Continent | Threshold | DI threshold | Samples | Share (%) | ROC-AUC | ECE | n |
|---|---|---|---|---|---|---|---|
| Africa | Q3 + 1.5 IQR | 2.279 | inside | 94.5 | 0.928 | 0.055 | 72,873 |
| Africa | Q3 + 1.5 IQR | 2.279 | outside | 5.5 | 0.917 | 0.106 | 4,230 |
| Africa | 0.95 quantile | 2.56 | inside | 96.4 | 0.928 | 0.055 | 74,347 |
| Africa | 0.95 quantile | 2.56 | outside | 3.6 | 0.906 | 0.12 | 2,756 |
| Asia | Q3 + 1.5 IQR | 2.299 | inside | 89.0 | 0.922 | 0.025 | 201,797 |
| Asia | Q3 + 1.5 IQR | 2.299 | outside | 11.0 | 0.909 | 0.038 | 24,889 |
| Asia | 0.95 quantile | 2.434 | inside | 90.4 | 0.923 | 0.025 | 204,848 |
| Asia | 0.95 quantile | 2.434 | outside | 9.6 | 0.904 | 0.036 | 21,838 |
| Europe | Q3 + 1.5 IQR | 2.262 | inside | 83.5 | 0.841 | 0.054 | 44,336 |
| Europe | Q3 + 1.5 IQR | 2.262 | outside | 16.5 | 0.769 | 0.113 | 8,791 |
| Europe | 0.95 quantile | 2.561 | inside | 87.8 | 0.839 | 0.056 | 46,621 |
| Europe | 0.95 quantile | 2.561 | outside | 12.2 | 0.758 | 0.115 | 6,506 |
| North America | Q3 + 1.5 IQR | 2.264 | inside | 89.2 | 0.923 | 0.028 | 68,527 |
| North America | Q3 + 1.5 IQR | 2.264 | outside | 10.8 | 0.842 | 0.031 | 8,339 |
| North America | 0.95 quantile | 2.546 | inside | 91.7 | 0.922 | 0.027 | 70,467 |
| North America | 0.95 quantile | 2.546 | outside | 8.3 | 0.836 | 0.041 | 6,399 |
| Oceania | Q3 + 1.5 IQR | 2.271 | inside | 96.4 | 0.898 | 0.024 | 31,366 |
| Oceania | Q3 + 1.5 IQR | 2.271 | outside | 3.6 | 0.843 | 0.113 | 1,182 |
| Oceania | 0.95 quantile | 2.543 | inside | 97.4 | 0.897 | 0.024 | 31,701 |
| Oceania | 0.95 quantile | 2.543 | outside | 2.6 | 0.848 | 0.116 | 847 |
| South America | Q3 + 1.5 IQR | 2.288 | inside | 95.1 | 0.942 | 0.015 | 52,732 |
| South America | Q3 + 1.5 IQR | 2.288 | outside | 4.9 | 0.944 | 0.024 | 2,689 |
| South America | 0.95 quantile | 2.534 | inside | 96.3 | 0.942 | 0.015 | 53,379 |
| South America | 0.95 quantile | 2.534 | outside | 3.7 | 0.935 | 0.027 | 2,042 |

**Table S2.** Sensitivity to the cloud-free observation filter: the same 148 randomly selected events extracted with clear_perc ≥ 0.5 (main analysis) and ≥ 0.8 (XGBoost, five-fold).

| Filter | Validation | ROC-AUC | PR-AUC | MCC | ECE | Events | Samples |
|---|---|---|---|---|---|---|---|
| clear>=0.5 | unseen events | 0.92 | 0.927 | 0.685 | 0.032 | 148 | 88,030 |
| clear>=0.5 | random pixels | 0.953 | 0.954 | 0.766 | 0.021 | 148 | 88,030 |
| clear>=0.8 | unseen events | 0.92 | 0.927 | 0.687 | 0.032 | 148 | 88,029 |
| clear>=0.8 | random pixels | 0.952 | 0.954 | 0.765 | 0.02 | 148 | 88,029 |

**Table S3.** (a) XGBoost trained on the Global Flood Database and evaluated on Sen1Floods11 hand labels aggregated to 250 m, overall and by event (flooded share 20%).

| Training data | Sen1Floods11 event | ROC-AUC | PR-AUC | MCC | Cells |
|---|---|---|---|---|---|
| GFD minus overlapping events | all | 0.856 | 0.544 | 0.459 | 16,056 |
| GFD minus overlapping events | Bolivia | 0.836 | 0.593 | 0.512 | 641 |
| GFD minus overlapping events | Ghana | 0.912 | 0.658 | 0.572 | 1,570 |
| GFD minus overlapping events | India | 0.866 | 0.611 | 0.549 | 2,664 |
| GFD minus overlapping events | Mekong | 0.924 | 0.817 | 0.555 | 1,196 |
| GFD minus overlapping events | Nigeria | 0.95 | 0.897 | 0.604 | 677 |
| GFD minus overlapping events | Pakistan | 0.865 | 0.574 | 0.403 | 961 |
| GFD minus overlapping events | Paraguay | 0.837 | 0.563 | 0.397 | 2,463 |
| GFD minus overlapping events | Somalia | 0.694 | 0.374 | 0.273 | 1,042 |
| GFD minus overlapping events | Spain | 0.84 | 0.448 | 0.428 | 1,103 |
| GFD minus overlapping events | Sri-Lanka | 0.935 | 0.723 | 0.571 | 1,407 |
| GFD minus overlapping events | USA | 0.931 | 0.535 | 0.435 | 2,332 |
| GFD minus the 11 countries | all | 0.854 | 0.54 | 0.425 | 16,056 |
| GFD minus the 11 countries | Bolivia | 0.829 | 0.564 | 0.519 | 641 |
| GFD minus the 11 countries | Ghana | 0.913 | 0.649 | 0.496 | 1,570 |
| GFD minus the 11 countries | India | 0.865 | 0.614 | 0.542 | 2,664 |
| GFD minus the 11 countries | Mekong | 0.925 | 0.817 | 0.525 | 1,196 |
| GFD minus the 11 countries | Nigeria | 0.952 | 0.899 | 0.506 | 677 |
| GFD minus the 11 countries | Pakistan | 0.887 | 0.581 | 0.482 | 961 |
| GFD minus the 11 countries | Paraguay | 0.835 | 0.558 | 0.391 | 2,463 |
| GFD minus the 11 countries | Somalia | 0.703 | 0.382 | 0.243 | 1,042 |
| GFD minus the 11 countries | Spain | 0.782 | 0.366 | 0.162 | 1,103 |
| GFD minus the 11 countries | Sri-Lanka | 0.942 | 0.741 | 0.618 | 1,407 |
| GFD minus the 11 countries | USA | 0.9 | 0.478 | 0.292 | 2,332 |

(b) Agreement between GFD and Sen1Floods11 labels where a GFD event covers the same place within ±15 days of the Sentinel-1 acquisition.

| Event | Cells | Agreement | Cohen's κ | P(GFD flooded | hand-labelled flooded) | P(GFD flooded | hand-labelled dry) |
|---|---|---|---|---|---|
| all | 8654 | 0.844 | 0.498 | 0.473 | 0.042 |
| Bolivia | 639 | 0.814 | 0.453 | 0.37 | 0.0 |
| Ghana | 1564 | 0.9 | 0.491 | 0.4 | 0.014 |
| India | 2241 | 0.786 | 0.43 | 0.489 | 0.094 |
| Mekong | 1159 | 0.733 | 0.065 | 0.046 | 0.0 |
| Nigeria | 650 | 0.914 | 0.794 | 0.763 | 0.011 |
| Paraguay | 2401 | 0.906 | 0.671 | 0.711 | 0.052 |

**Table S4.** (a) Pooled out-of-fold ROC-AUC of XGBoost by validation scheme with 95% event-bootstrap confidence intervals (300 resamples of events), and the mean and s.d. over folds. (b) Paired differences between schemes.

| Scheme | pooled ROC-AUC | CI low | CI high | fold mean | fold s.d. | folds |
|---|---|---|---|---|---|---|
| random | 0.94 | 0.937 | 0.944 | 0.94 | 0.0 | 5 |
| block_1deg | 0.932 | 0.928 | 0.936 | 0.932 | 0.004 | 5 |
| block_2.5deg | 0.928 | 0.924 | 0.933 | 0.928 | 0.003 | 5 |
| block_5deg | 0.924 | 0.92 | 0.929 | 0.924 | 0.006 | 5 |
| block_10deg | 0.921 | 0.916 | 0.926 | 0.921 | 0.009 | 5 |
| event_5fold | 0.931 | 0.926 | 0.935 | 0.931 | 0.008 | 5 |
| country_5fold | 0.921 | 0.916 | 0.926 | 0.918 | 0.026 | 5 |
| leave_one_continent_out | 0.913 | 0.908 | 0.919 | 0.906 | 0.04 | 6 |

| comparison | difference | CI low | CI high | share of resamples > 0 |
|---|---|---|---|---|
| random - event_5fold | 0.01 | 0.008 | 0.012 | 1.0 |
| random - leave_one_continent_out | 0.027 | 0.024 | 0.03 | 1.0 |
| event_5fold - block_1deg | -0.001 | -0.003 | -0.0 | 0.01 |
| event_5fold - country_5fold | 0.01 | 0.008 | 0.011 | 1.0 |
| country_5fold - leave_one_continent_out | 0.007 | 0.006 | 0.008 | 1.0 |
| block_1deg - block_10deg | 0.011 | 0.01 | 0.013 | 1.0 |

**Table S5.** Europe under leave-one-continent-out (pooled ROC-AUC) and per-event ROC-AUC under event hold-out, by flood mechanism, flooded share of the event footprint (terciles) and country.

| group | events | samples | pooled ROC-AUC (unseen continent) | median per-event ROC-AUC (unseen event) |
|---|---|---|---|---|
| cause: snowmelt/ice | 30 | 17987 | 0.792 | 0.847 |
| cause: heavy/torrential rain | 58 | 34547 | 0.845 | 0.912 |
| flooded fraction: small | 30 | 17837 | 0.918 | 0.935 |
| flooded fraction: medium | 30 | 17958 | 0.83 | 0.891 |
| flooded fraction: large | 29 | 17332 | 0.726 | 0.764 |
| country: United Kingdom | 11 | 6491 | 0.636 | 0.705 |
| Europe without UK | 78 | 46636 | 0.861 | 0.906 |
| Europe, all | 89 | 53127 | 0.831 | 0.886 |

**Table S6.** Pooled out-of-fold ROC-AUC of XGBoost when the evaluation is restricted to gentle slopes (where the GFD slope rule cannot act) and/or to low-lying non-flooded samples (HAND ≤ 10 m).

| Scheme / share | all samples | slope <= 5 deg (both classes) | hard negatives: dry only where HAND <= 10 m | hard negatives + slope <= 5 deg |
|---|---|---|---|---|
| share of dry kept | 1.0 | 0.768 | 0.687 | 0.612 |
| share of flooded kept | 1.0 | 0.951 | 1.0 | 0.951 |
| random | 0.94 | 0.937 | 0.921 | 0.925 |
| block_1deg | 0.932 | 0.928 | 0.911 | 0.914 |
| block_2.5deg | 0.928 | 0.924 | 0.906 | 0.909 |
| block_5deg | 0.924 | 0.92 | 0.901 | 0.905 |
| block_10deg | 0.921 | 0.917 | 0.897 | 0.901 |
| event_5fold | 0.931 | 0.927 | 0.909 | 0.913 |
| country_5fold | 0.921 | 0.917 | 0.897 | 0.902 |
| leave_one_continent_out | 0.913 | 0.909 | 0.887 | 0.891 |
| gap random - continents | 0.027 | 0.028 | 0.034 | 0.034 |

**Table S7.** Fixed number of training events (40), drawn from a single source continent or spread over all source continents: mean ROC-AUC on the held-out continent (five repeats).

| target | single source continent | spread over all sources | spread - single |
|---|---|---|---|
| Africa | 0.897 | 0.911 | 0.014 |
| Asia | 0.899 | 0.912 | 0.013 |
| Europe | 0.801 | 0.82 | 0.019 |
| North America | 0.879 | 0.885 | 0.006 |
| Oceania | 0.865 | 0.869 | 0.004 |
| South America | 0.921 | 0.932 | 0.011 |
| mean | 0.877 | 0.888 | 0.011 |

**Table S8.** Coverage of marginal and class-conditional (Mondrian) 90% conformal sets on each unseen continent (XGBoost, Platt-calibrated on source events).

| region | conformal | roc_auc | ece | coverage | coverage_flooded | coverage_dry | mean_set_size |
|---|---|---|---|---|---|---|---|
| Africa | marginal | 0.927 | 0.076 | 0.881 | 0.804 | 0.957 | 1.073 |
| Africa | mondrian | 0.927 | 0.076 | 0.885 | 0.824 | 0.945 | 1.066 |
| Asia | marginal | 0.922 | 0.035 | 0.884 | 0.903 | 0.865 | 1.103 |
| Asia | mondrian | 0.922 | 0.035 | 0.88 | 0.921 | 0.84 | 1.104 |
| Europe | marginal | 0.826 | 0.044 | 0.817 | 0.762 | 0.871 | 1.118 |
| Europe | mondrian | 0.826 | 0.044 | 0.816 | 0.806 | 0.827 | 1.126 |
| North America | marginal | 0.915 | 0.023 | 0.896 | 0.872 | 0.92 | 1.131 |
| North America | mondrian | 0.915 | 0.023 | 0.899 | 0.89 | 0.908 | 1.141 |
| Oceania | marginal | 0.895 | 0.013 | 0.873 | 0.844 | 0.9 | 1.118 |
| Oceania | mondrian | 0.895 | 0.013 | 0.873 | 0.878 | 0.868 | 1.123 |
| South America | marginal | 0.943 | 0.018 | 0.908 | 0.924 | 0.892 | 1.09 |
| South America | mondrian | 0.943 | 0.018 | 0.906 | 0.938 | 0.875 | 1.094 |

**Table S9.** Mean |SHAP| of XGBoost models trained without the continent they explain: values on 4000 samples of each held-out continent (target) and, for snowmelt, the ratio to the same model's training samples (source). Ten most important predictors.

| predictor | Africa | Asia | Europe | North America | Oceania | South America |
|---|---|---|---|---|---|---|
| slope | 0.935 | 0.944 | 0.82 | 0.871 | 0.89 | 1.008 |
| hand | 0.958 | 0.873 | 0.869 | 0.737 | 0.817 | 0.964 |
| lc_cropland | 0.366 | 0.511 | 0.452 | 0.486 | 0.307 | 0.358 |
| lc_shrub_grass | 0.446 | 0.407 | 0.392 | 0.381 | 0.455 | 0.395 |
| dist_river | 0.363 | 0.428 | 0.415 | 0.371 | 0.415 | 0.399 |
| elevation | 0.37 | 0.415 | 0.427 | 0.507 | 0.381 | 0.29 |
| twi | 0.284 | 0.301 | 0.41 | 0.331 | 0.354 | 0.284 |
| snowmelt_30d | 0.272 | 0.302 | 0.348 | 0.27 | 0.224 | 0.284 |
| lc_forest | 0.144 | 0.207 | 0.124 | 0.163 | 0.156 | 0.264 |
| sm_antecedent | 0.271 | 0.146 | 0.145 | 0.098 | 0.14 | 0.111 |
| snowmelt target/source | 0.92 | 1.1 | 2.08 | 1.26 | 0.89 | 1.08 |

**Table S10.** XGBoost ROC-AUC under country and continent hold-outs with events assigned to their DFO primary country (main design) and with every training event that touches the test region removed (strict). Test sets are identical.

| scheme | fold | ROC-AUC (main) | ROC-AUC (strict) | training events removed |
|---|---|---|---|---|
| country_5fold | fold 0 | 0.914 | 0.911 | 191 |
| country_5fold | fold 1 | 0.903 | 0.902 | 274 |
| country_5fold | fold 2 | 0.885 | 0.881 | 141 |
| country_5fold | fold 3 | 0.939 | 0.934 | 156 |
| country_5fold | fold 4 | 0.948 | 0.942 | 196 |
| country_5fold | pooled | 0.921 | 0.917 |  |
| leave_one_continent_out | Africa | 0.927 | 0.927 | 12 |
| leave_one_continent_out | Asia | 0.922 | 0.921 | 42 |
| leave_one_continent_out | Europe | 0.831 | 0.825 | 20 |
| leave_one_continent_out | North America | 0.916 | 0.915 | 11 |
| leave_one_continent_out | Oceania | 0.895 | 0.896 | 1 |
| leave_one_continent_out | South America | 0.943 | 0.942 | 1 |
| leave_one_continent_out | pooled | 0.913 | 0.912 |  |