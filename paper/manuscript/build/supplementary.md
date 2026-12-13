# Supplementary Materials

**How Well Do Machine-Learning Flood Extent Models Transfer to Unseen Regions? A Global Assessment with 879 Flood Events**

**Table S1.** Area of applicability (AOA) on each unseen continent under two dissimilarity-index (DI) thresholds (XGBoost, all predictors).

| Continent | Threshold | DI threshold | Samples | Share (%) | ROC-AUC | ECE | n |
|---|---|---|---|---|---|---|---|
| Africa | Q3 + 1.5 IQR | 2.285 | inside | 94.5 | 0.928 | 0.054 | 72,877 |
| Africa | Q3 + 1.5 IQR | 2.285 | outside | 5.5 | 0.916 | 0.109 | 4,226 |
| Africa | 0.95 quantile | 2.581 | inside | 96.5 | 0.929 | 0.055 | 74,435 |
| Africa | 0.95 quantile | 2.581 | outside | 3.5 | 0.904 | 0.128 | 2,668 |
| Asia | Q3 + 1.5 IQR | 2.308 | inside | 89.2 | 0.922 | 0.025 | 202,154 |
| Asia | Q3 + 1.5 IQR | 2.308 | outside | 10.8 | 0.907 | 0.038 | 24,532 |
| Asia | 0.95 quantile | 2.475 | inside | 90.7 | 0.923 | 0.025 | 205,557 |
| Asia | 0.95 quantile | 2.475 | outside | 9.3 | 0.902 | 0.037 | 21,129 |
| Europe | Q3 + 1.5 IQR | 2.245 | inside | 80.2 | 0.842 | 0.054 | 42,586 |
| Europe | Q3 + 1.5 IQR | 2.245 | outside | 19.8 | 0.779 | 0.11 | 10,541 |
| Europe | 0.95 quantile | 2.6 | inside | 85.8 | 0.839 | 0.056 | 45,609 |
| Europe | 0.95 quantile | 2.6 | outside | 14.2 | 0.768 | 0.113 | 7,518 |
| North America | Q3 + 1.5 IQR | 2.278 | inside | 88.6 | 0.924 | 0.028 | 68,069 |
| North America | Q3 + 1.5 IQR | 2.278 | outside | 11.4 | 0.842 | 0.028 | 8,797 |
| North America | 0.95 quantile | 2.56 | inside | 91.1 | 0.922 | 0.027 | 70,040 |
| North America | 0.95 quantile | 2.56 | outside | 8.9 | 0.836 | 0.034 | 6,826 |
| Oceania | Q3 + 1.5 IQR | 2.259 | inside | 96.2 | 0.898 | 0.024 | 31,323 |
| Oceania | Q3 + 1.5 IQR | 2.259 | outside | 3.8 | 0.843 | 0.109 | 1,225 |
| Oceania | 0.95 quantile | 2.542 | inside | 97.4 | 0.897 | 0.024 | 31,687 |
| Oceania | 0.95 quantile | 2.542 | outside | 2.6 | 0.849 | 0.116 | 861 |
| South America | Q3 + 1.5 IQR | 2.281 | inside | 95.1 | 0.942 | 0.015 | 52,731 |
| South America | Q3 + 1.5 IQR | 2.281 | outside | 4.9 | 0.945 | 0.025 | 2,690 |
| South America | 0.95 quantile | 2.531 | inside | 96.3 | 0.942 | 0.015 | 53,386 |
| South America | 0.95 quantile | 2.531 | outside | 3.7 | 0.937 | 0.029 | 2,035 |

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