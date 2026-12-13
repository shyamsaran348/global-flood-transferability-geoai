---
title: "How Well Do Machine-Learning Flood Extent Models Transfer to Unseen Regions? A Global Assessment with 879 Flood Events"
---

**Type of the Paper:** Article

**Shyam [Surname]** ^1,\*^ **and [Supervisor Full Name]** ^1^

^1^ [Department, Institution, City, Postcode, State, Country]; [email]

\* Correspondence: [email]

**Abstract:** Machine-learning models of flood extent often report very high accuracy, but they are usually trained and tested within one region using random splits, so their skill in unseen regions is unknown. We used 879 events from the Global Flood Database (2000–2018, 107 countries) and 17 terrain, hydrographic, meteorological and land-cover predictors to measure how well logistic regression, random forest and XGBoost transfer between geographic domains. The ROC-AUC of XGBoost fell from 0.940 under random splits to 0.931 for unseen events, 0.918 for unseen countries and 0.906 for unseen continents. The gap between internal and transfer skill shrank from 0.100 with 10 training events to 0.044 with 320, but not for Europe, where snowmelt-driven floods and conditions outside the model's area of applicability kept transfer ROC-AUC near 0.82. Split-conformal prediction sets lost coverage on unseen continents (0.878 against a 0.90 target; 0.819 in Europe), and 50 local labels restored it. Hydrographic predictors carried the most transferable information. Against independent Sentinel-1 hand labels, the model reached a ROC-AUC of 0.85. Geographic hold-outs, area-of-applicability checks and local recalibration should accompany any flood extent model used outside its training regions.

**Keywords:** flood extent; Global Flood Database; spatial transferability; geographic cross-validation; machine learning; conformal prediction; area of applicability; SHAP; GeoAI

# 1. Introduction

Floods are among the most widespread natural hazards. Satellite observations of 913 large flood events show 255–290 million people directly affected between 2000 and 2018, and the population living in observed flood areas grew by 58–86 million from 2000 to 2015, a 20–24% increase in the share of the global population exposed [1]. Machine-learning (ML) models trained on mapped flood locations and terrain, hydrological and climatic predictors are now widely used to map where floods occur [2,3]. They routinely report very high accuracy. A systematic review of 200 flood susceptibility studies found mean reported ROC-AUC values of 0.92 for ensemble ML and 0.93 for deep learning [3]. Most such studies train and test within a single catchment, city or country [4–10]. In the same review, 73% of studies evaluated their models on random train–test splits or random k-fold cross-validation, and only 6% held out whole regions [3].

Random splits are optimistic for spatial data. Neighbouring pixels share terrain, rainfall and mapping errors, so a random test set is close to a copy of the training set [11]. In ecology, spatial validation reduced the apparent skill of large-scale biomass models from explaining more than half of the variance to almost none [12]. Flood studies that compared the two designs found that random splits inflated ROC-AUC by 0.06–0.09 within one event [13], and that a model with a test ROC-AUC of 0.970 fell to as low as 0.737 beyond its training region [14]. Event-level hold-outs reduce the accuracy of deep-learning flood maps on the Sen1Floods11 benchmark by 24–26 intersection-over-union points [15], and generalisation to unseen case studies is considered a major open challenge for deep-learning flood mapping [16]. Flood mapping has an additional dependence structure: all pixels of one event share a single storm, a single set of satellite acquisitions and a single mapping procedure. A model can therefore appear accurate because it has learned the event rather than the flood process. For anyone who wants to use a model where floods have not yet been mapped, the relevant question is different: how well does a model trained on floods elsewhere predict in a region it has never seen, can its uncertainty be trusted there, and why does it fail where it fails?

Three gaps stand in the way of answering this question. First, a large set of mapped flood events spanning many climates and continents has only recently become available. The Global Flood Database (GFD) maps 913 large flood events between 2000 and 2018 from MODIS imagery [1], which makes it possible to hold out events, countries and whole continents. Existing transfer tests stay within one country or a few basins [14,17]. Second, uncertainty is rarely reported. Nearly half of the reviewed flood susceptibility studies give no uncertainty-quantified output, and only 6% report calibration metrics [3]. Recent studies that calibrate their models [18] or add conformal prediction [13] do so within a single region. Conformal prediction offers finite-sample coverage guarantees, but only when calibration and test data are exchangeable [19], an assumption that a new region violates by construction. Whether coverage survives geographic shift is therefore an empirical question. Third, explanations of flood models are usually reported for a single model fitted to one study area. They do not show whether a model fails in a new region because the flood process is different there or because the region's conditions lie outside the training data. The area-of-applicability concept [20] offers a way to separate these two causes.

This study addresses these gaps with the GFD and simple, widely used models (logistic regression, random forest and XGBoost). The contribution is not a new classifier but a measured account of geographic transferability for observed flood extent. Specifically, we (1) compare validation schemes of increasing geographic strictness, from random pixel splits through spatial blocks and event and country hold-outs to leave-one-continent-out and continent swaps; (2) quantify how the gap between internal and transfer performance depends on the number and diversity of training events; (3) test whether calibration and split-conformal coverage hold on unseen continents, and how many local labels restore them; (4) explain regional success and failure with feature-group ablations, regional SHAP values and the area of applicability; and (5) check the models against independent hand-labelled flood maps. We treat GFD labels as observed flood extent. Our models are cross-event inundation classifiers, not susceptibility, hazard or forecasting models, and our conclusions are limited to the large, satellite-observed events that the GFD represents.

# 2. Materials and Methods

## 2.1. Flood Events and Labels

Flood labels come from the Global Flood Database v1 [1], accessed through Google Earth Engine [21] (collection `GLOBAL_FLOOD_DB/MODIS_EVENTS/V1`). Each event is a multiband image with a binary `flooded` band, a `jrc_perm_water` band that identifies permanent water from the JRC Global Surface Water dataset [22], and `clear_views`/`clear_perc` bands that give the number and share of cloud-free observations. The native resolution of the `flooded` band is 250 m (EPSG:4326), read from the image projection. We treat GFD as the observed maximum flood extent of each event.

Within each event, pixels were removed when they were permanent water (`jrc_perm_water` = 1) or when fewer than half of the observations during the event were cloud-free (`clear_perc` < 0.5; the band is stored as a 0–1 fraction). Events were retained when at least 1000 valid flooded and 1000 valid non-flooded pixels remained, which gave 879 of the 913 events, in 107 countries (Figure 1). Each event was assigned to the main country recorded by the Dartmouth Flood Observatory (`dfo_country`; eight misspelt or sub-national entries were corrected), and to a continent using the seven-continent scheme of the `country_converter` package [23]; 615 of the 913 events span more than one country. The free-text flood causes (`dfo_main_cause`, 90 distinct strings) were grouped into five mechanisms: heavy or torrential rain, monsoon, tropical cyclone, snowmelt or ice, and dam or levee failure.

![**Figure 1.** Study events. (**a**) Location of the 879 Global Flood Database events used in this study, coloured by the recorded flood mechanism (one event with an unclassified cause is shown with heavy/torrential rain). (**b**) Number of events per continent.](../../outputs/figures/paper/fig1_study_events.png){#fig:events}

## 2.2. Predictors

All predictors were computed in Google Earth Engine and aggregated (mean) onto the 250 m grid of each event (Table 1). Population and other exposure variables were deliberately excluded from the predictors.

- **Terrain:** elevation and slope from the Copernicus GLO-30 digital elevation model (2024 release). Slope was computed at 30 m before aggregation, to avoid the flattening that results from computing slope on a coarse grid. GLO-30 is a surface model, so elevations include buildings and canopy.
- **Hydrography:** height above the nearest drainage (HAND), log~10~ upstream area, topographic wetness index (TWI = ln(*a*/tan *β*), with *a* the specific catchment area and *β* the local slope) and distance to the nearest river (upstream area ≥ 100 km², capped at about 23 km), from MERIT Hydro v1.0.1 [24].
- **Meteorology:** total precipitation during the event and in the 7 and 30 days before it, mean top-layer soil moisture in the 3 days before the event, and snowmelt in the 30 days before it, from ERA5-Land daily aggregates [25]. ERA5-Land was preferred over CHIRPS because CHIRPS does not cover latitudes above 50°, which would leave high-latitude events without rainfall data.
- **Land cover:** fractions of six grouped IGBP classes from MODIS MCD12Q1 v061 [26] for the year before each event (2001 for events in 2000). Using land cover from the year before each event avoids applying recent products, such as 2020–2021 land cover, to floods from 2000–2018.

Table: Table 1. Predictors and data sources. All predictors were aggregated to the 250 m GFD grid of each event.

| Group | Predictors | Source | Native resolution |
|---|---|---|---|
| Labels | flooded / not flooded; permanent water mask | GFD v1 [1]; JRC GSW [22] | 250 m; 30 m |
| Terrain | elevation, slope | Copernicus GLO-30 (2024 release) | 30 m |
| Hydrography | HAND, log~10~ upstream area, TWI, distance to river | MERIT Hydro v1.0.1 [24] | ~90 m |
| Meteorology | event, 7-day and 30-day antecedent precipitation; antecedent soil moisture; 30-day snowmelt | ERA5-Land daily [25] | ~9 km |
| Land cover | forest, shrub/grass, wetland, cropland, urban, barren/snow fractions | MODIS MCD12Q1 v061 [26] | 500 m |

## 2.3. Sampling

From each event, we drew a stratified random sample of 300 flooded and 300 non-flooded valid pixels (Earth Engine `stratifiedSample`, seed 42). Points were selected on the label band first, and predictors were then evaluated at those points. This two-stage procedure gives identical values and avoids computation time-outs on very large event footprints. Points where any predictor was masked (for example, ERA5-Land over open water near coasts) were dropped during sampling, which removed 1.1% of points and left 521,751 samples (mean 594 per event). Balanced sampling is a design choice. It fixes the prevalence at 50% in every event, so threshold-dependent metrics and probabilities refer to this balanced setting, not to the real prevalence of flooding.

## 2.4. Models

Logistic regression (standardised predictors), random forest [27] (300 trees, minimum leaf size 5, bootstrap fraction 0.5) and XGBoost [28] (400 trees, maximum depth 6, learning rate 0.05, histogram method) were fitted with fixed hyperparameters and seed 42, using scikit-learn 1.10.0 [29] and xgboost 3.4.1 in Python 3.12. The models were deliberately kept simple: the aim is to measure transferability, not to propose a new classifier.

## 2.5. Validation Schemes

The same data were evaluated under schemes of increasing geographic strictness: random stratified five-fold cross-validation at the pixel level; five-fold spatial blocking on 1°, 2.5°, 5° and 10° grids; five-fold cross-validation grouped by event; five-fold cross-validation grouped by country; leave-one-continent-out; and a continent-swap design that trains on a single continent and tests on each of the others. Groups were assigned to folds by a seeded random permutation. We report ROC-AUC, PR-AUC, the F1 score and the Matthews correlation coefficient (MCC) at a threshold of 0.5, the Brier score, and the expected calibration error (ECE, 10 equal-width bins).

To test how much training data a model needs before it transfers, for each held-out continent we drew N ∈ {10, 20, 40, 80, 160, 320} training events at random from the other continents (five repeats). For each draw, we report the ROC-AUC of a random 80/20 pixel split within the N events, which is the figure a single-study evaluation would report, and the ROC-AUC of the same model configuration on the held-out continent.

## 2.6. Calibration and Conformal Prediction under Shift

For each held-out continent, events from the remaining continents were split by event into fitting (70%), calibration (15%) and in-distribution test (15%) sets. Platt scaling and isotonic regression were fitted on the calibration events, together with a split-conformal threshold (least-ambiguous-set score 1 − p̂(y); target coverage 90%) [19]. Coverage, set size and class-conditional coverage were measured on the in-distribution events and on the held-out continent. The conformal guarantee assumes exchangeability between calibration and test data. A held-out continent violates this assumption, so coverage there is an empirical result, not a guarantee. We also tested local recalibration, which refits Platt scaling and the conformal threshold on k ∈ {25, 50, 100, 200} labelled samples from the held-out continent (10 random repeats) and evaluates on the remaining samples. As a simple transfer strategy, models trained with continent-balanced sample weights were compared with pooled training.

## 2.7. Explaining Transfer Success and Failure

Four analyses were used to explain where and why transfer succeeds or fails.

1. **Feature-group ablations:** A1 terrain; A2 terrain + hydrography; A3 A2 + meteorology; A4 all predictors; A5 static predictors only; A6 all except terrain. Each was evaluated under random, event and continent hold-out.
2. **SHAP values:** computed with TreeExplainer [30,31] from one global XGBoost model on up to 4000 samples per continent, and averaged by continent and by flood mechanism. Rank agreement between continents was summarised with Spearman's ρ.
3. **Area of applicability (AOA):** an importance-weighted dissimilarity index (DI) between each held-out sample and the training data [20], with the threshold set from cross-validated training dissimilarities (Q3 + 1.5 IQR, with the 0.95 quantile as a sensitivity check). Performance was compared inside and outside the AOA.
4. **Event-level diagnostics:** Moran's I of event-held-out residuals within each event (eight nearest neighbours, great-circle distance, 99 permutations), to test for remaining spatial structure; and Spearman correlations between per-event held-out ROC-AUC and event characteristics (latitude, slope, HAND, rainfall, snowmelt, flooded fraction, severity and year).

## 2.8. Sensitivity Analyses and Independent Labels

To test the label-quality filter, a random subset of 150 events was re-extracted with `clear_perc` ≥ 0.8, and event-held-out performance was compared on the same events.

As an independent check, the 446 hand-labelled chips of Sen1Floods11 v1.1 [32] (10 m, 11 events in 2016–2019) were aggregated onto a global grid with the GFD cell size (0.002246°). Cells with at least 90% labelled pixels were kept. A cell was labelled flooded when at least half of it was water that was not permanent water (JRC seasonality of 12 months), and dry when less than 5% of it was water; mixed cells were dropped. Up to 30 cells per class were drawn from each chip. Predictors were computed as in Section 2.2. Because Sen1Floods11 provides only the Sentinel-1 acquisition date, the meteorological event window was set to the 12 days before it, which is the median duration of GFD events. Models were trained on GFD after removing either (a) the 10 GFD events that overlap these floods in space and within ±15 days, or (b) all GFD events from the 11 countries. Where GFD and Sen1Floods11 cover the same flood, their labels were also compared directly (agreement and Cohen's κ).

## 2.9. Reproducibility and Use of Generative AI

All code, configuration (seeds, thresholds and event lists) and run logs are available in the project repository (see the Data Availability Statement). Each experiment writes its configuration and per-fold metrics to a time-stamped folder. GFD data are licensed CC BY-NC 4.0 and are not redistributed; the extracted samples can be regenerated with the provided code.

[AUTHOR TO CONFIRM] Generative AI (Claude, Anthropic; model Claude Opus 5.5, used through Claude Code) was used to write and debug the analysis code, run the experiments, search for and check literature, and draft the text of this manuscript. The research questions, scientific decisions and interpretation were set and reviewed by the authors. All numbers in this paper are produced by the code in the repository, and no data, results or images were generated or altered by the AI tool other than through that code.

# 3. Results

## 3.1. Performance Declines as Validation Becomes Geographically Stricter

The ROC-AUC of XGBoost fell steadily as the test data moved further from the training data (Table 2, Figure 2): 0.940 for random pixel splits, 0.932 for 1° spatial blocks, 0.921 for 10° blocks, 0.931 for unseen events, 0.918 for unseen countries and 0.906 for unseen continents. PR-AUC (0.944 → 0.915) and MCC (0.736 → 0.664) followed the same order. Calibration degraded faster than ranking: ECE more than doubled, from 0.015 under random splits to 0.035 on unseen continents. Random forest behaved like XGBoost but had the most optimistic random-split score (0.949 → 0.906). Logistic regression was lower but nearly flat (0.863 → 0.850). The most flexible models therefore gained the most from leakage.

Holding out an event was not the same as holding out a region. Event hold-out (0.931) was about as optimistic as 1° spatial blocking (0.932), because events from the same country and season still inform each other. The largest drop came only when whole countries or continents were withheld.

Table: Table 2. Performance by validation scheme (mean over folds). The left four columns are for XGBoost. ECE = expected calibration error.

| Validation scheme | ROC-AUC | PR-AUC | MCC | ECE | ROC-AUC RF | ROC-AUC LR |
|---|---|---|---|---|---|---|
| Random pixels (5-fold) | 0.940 | 0.944 | 0.736 | 0.015 | 0.949 | 0.863 |
| Spatial blocks 1° | 0.932 | 0.935 | 0.713 | 0.012 | 0.931 | 0.863 |
| Spatial blocks 2.5° | 0.928 | 0.932 | 0.706 | 0.011 | 0.927 | 0.862 |
| Spatial blocks 5° | 0.924 | 0.929 | 0.696 | 0.018 | 0.924 | 0.861 |
| Spatial blocks 10° | 0.921 | 0.927 | 0.694 | 0.019 | 0.920 | 0.863 |
| Unseen events (5-fold) | 0.931 | 0.936 | 0.714 | 0.013 | 0.937 | 0.863 |
| Unseen countries (5-fold) | 0.918 | 0.925 | 0.687 | 0.025 | 0.919 | 0.858 |
| Unseen continents (leave-one-out) | 0.906 | 0.915 | 0.664 | 0.035 | 0.906 | 0.850 |

![**Figure 2.** ROC-AUC under validation schemes of increasing geographic strictness, for XGBoost, random forest and logistic regression. The shaded area marks spatial blocks of 1° to 10°.](../../outputs/figures/paper/fig2_validation_schemes.png){#fig:schemes}

## 3.2. Transfer Is Uneven between Continents

With leave-one-continent-out, South America (0.943), Africa (0.927), Asia (0.922) and North America (0.916) transferred well, Oceania was intermediate (0.895), and Europe was clearly the worst (0.831). The continent-swap matrix (Figure 3) shows that this is a property of the target, not of the size of the training set. Europe was the hardest target from every source continent (0.765–0.829), even though a model trained only on Europe's 89 events transferred reasonably well to the other continents (0.868–0.909). Training on Oceania alone gave the weakest transfer overall (0.765 to Europe and 0.859 to North America).

![**Figure 3.** Continent swap: ROC-AUC of XGBoost trained on the events of one continent (rows) and tested on another (columns).](../../outputs/figures/paper/fig3_continent_swap.png){#fig:swap}

Per-event performance under event hold-out was high for most events (median ROC-AUC 0.951) but had a long tail: 8.4% of events scored below 0.80, and 20 events scored below 0.70 (Figure 4). The tail was concentrated by flood mechanism. Thirty-five percent of snowmelt/ice events scored below 0.80, compared with 9% of heavy-rain events, 3% of monsoon events and 1% of tropical-cyclone events (median ROC-AUC: snowmelt 0.857, rain 0.953, monsoon 0.947, cyclone 0.969). Event-level skill declined with absolute latitude (Spearman ρ = −0.41), snowmelt (ρ = −0.41), the flooded fraction of the footprint (ρ = −0.33) and mean elevation (ρ = −0.30). It was unrelated to mean slope (ρ ≈ 0) and to the DFO severity class (ρ = −0.03, *p* = 0.45). The weakest events include several rain-driven floods in the United Kingdom (2003, 2013 and 2015) and Spain (2014).

![**Figure 4.** Per-event ROC-AUC of XGBoost when each event is held out. (**a**) Map of event skill; the weakest events are drawn on top. (**b**) Distribution of per-event ROC-AUC by recorded flood mechanism.](../../outputs/figures/paper/fig4_per_event_skill.png){#fig:events_auc}

## 3.3. How Much Training Diversity Is Needed?

The size of the optimism gap depended strongly on how many events the model was trained on (Figure 5). With 10 randomly chosen training events, the internal random split reported a ROC-AUC of 0.966, whereas the same configuration reached only 0.867 on the held-out continent, a gap of 0.100. As training events increased, the two scores converged from both sides. Internal ROC-AUC fell (0.966 → 0.947 at 320 events), because a random split over many heterogeneous events is a harder task, while transfer ROC-AUC rose (0.867 → 0.902). The gap shrank to 0.063 at 80 events and 0.044 at 320 events. Differences between held-out continents (s.d. of continent means ≈ 0.04 at every N) were much larger than differences between random draws of training events (within-continent s.d. ≤ 0.013 at N = 10 and 0.002 at N = 320). Which region a model is transferred to therefore matters more than which events it was trained on.

Training diversity did not close the gap everywhere. For South America (0.037 → 0.003), Africa (0.076 → 0.020) and Asia (0.064 → 0.022), the gap nearly vanished at 320 events. North America (0.129 → 0.036) and Oceania (0.112 → 0.058) improved but kept a gap. For Europe, the gap barely moved (0.181 → 0.127), and transfer ROC-AUC levelled off at about 0.82. At N ≤ 40, draws also spanned fewer continents (mean 3.7 at N = 10 and 5.0 from N = 80), so the number of events and their geographic diversity increased together in this design.

![**Figure 5.** Training diversity. (**a**) ROC-AUC of an internal random 80/20 split within the training events and of the same model on a held-out continent, as a function of the number of training events (mean ± s.d. over continents and five repeats). (**b**) The optimism gap (internal minus transfer ROC-AUC) for each held-out continent; Europe is highlighted.](../../outputs/figures/paper/fig5_training_diversity.png){#fig:diversity}

## 3.4. Calibration and Conformal Coverage under Geographic Shift

In distribution, XGBoost was well calibrated (ECE 0.015; 0.010 after Platt scaling), and the 90% split-conformal sets reached their nominal coverage (0.899; mean set size 1.10). On a held-out continent, coverage fell to 0.878 on average, and coverage of the flooded class fell to 0.84–0.85. Platt or isotonic recalibration on source-domain events did not change this (0.878–0.879), because the problem is a shift between domains, not miscalibration within the source domain. Coverage loss followed transfer difficulty: Europe fell to 0.819, while North America (0.897) and Asia (0.894) stayed close to the target (Figure 6).

Re-estimating the conformal threshold from a few labelled target samples restored coverage. With 50 labelled pixels from the target continent, coverage was 0.90–0.94 on every continent, including Europe (0.922). With 25 samples, the sets became conservative (coverage 0.93–0.97) and calibration was noisy. Weighting training samples to balance continents gave no benefit for either logistic regression or XGBoost (held-out ROC-AUC 0.905 vs. 0.904; coverage 0.879 vs. 0.878).

![**Figure 6.** Conformal coverage under geographic shift (XGBoost, 90% target). (**a**) Empirical coverage on each unseen continent without target labels. (**b**) Coverage after re-estimating the calibration and conformal threshold from k labelled pixels of the unseen continent (mean of 10 repeats); Europe is highlighted.](../../outputs/figures/paper/fig6_conformal_coverage.png){#fig:conformal}

## 3.5. What Transfers and Why

Terrain alone reached a ROC-AUC of 0.834 on unseen continents (Table 3). Adding hydrography gave the largest single gain (+0.051, to 0.885). Meteorology added a further +0.008, and land cover +0.013 (all predictors: 0.906). The optimism gap between random and continent hold-out grew when meteorology was added (0.025 → 0.034), whereas static predictors alone kept it at 0.026.

Table: Table 3. Feature-group ablation: XGBoost ROC-AUC under three validation schemes, and the gap between random and leave-one-continent-out (LOCO) validation.

| Predictor set | Random | Unseen events | Unseen continents | Gap (random − LOCO) |
|---|---|---|---|---|
| A1 Terrain | 0.856 | 0.855 | 0.834 | 0.022 |
| A2 Terrain + hydrography | 0.910 | 0.909 | 0.885 | 0.025 |
| A3 A2 + meteorology | 0.927 | 0.918 | 0.893 | 0.034 |
| A4 All predictors | 0.940 | 0.931 | 0.906 | 0.034 |
| A5 Static only (no meteorology) | 0.923 | 0.921 | 0.897 | 0.026 |
| A6 All except terrain | 0.923 | 0.913 | 0.893 | 0.030 |

Slope and HAND dominated the global model (mean |SHAP| 0.88 and 0.86), followed by shrub/grass fraction (0.40), distance to river (0.40), cropland fraction (0.39) and elevation (0.39) (Figure 7a). Rankings agreed closely between continents (Spearman ρ with the global ranking 0.97–0.99). Europe was the exception (ρ = 0.94): there, snowmelt importance was about 1.6 times the global value. By mechanism, snowmelt was the leading meteorological predictor for snowmelt/ice events (mean |SHAP| 0.56 vs. 0.26 globally), and slope and HAND mattered less for these events (0.62 and 0.70).

The share of target samples outside the AOA was highest for Europe (19.8%), followed by North America (11.4%) and Asia (10.8%), and lowest for Oceania (3.8%) and South America (4.9%) (Figure 7b). Outside the AOA, ROC-AUC was lower on five of the six continents: Europe 0.778 vs. 0.842 inside, North America 0.842 vs. 0.924 and Oceania 0.843 vs. 0.898; South America was the exception (0.945 vs. 0.942). With the 0.95 quantile threshold, fewer samples fell outside the AOA, but Europe still had the largest share outside (14.2%), and the gap widened (0.768 vs. 0.839; Table S1).

![**Figure 7.** Explaining transfer. (**a**) Mean absolute SHAP value of the ten most important predictors, by continent. (**b**) ROC-AUC on each unseen continent for samples inside and outside the area of applicability (AOA); the share of samples outside the AOA is given in brackets.](../../outputs/figures/paper/fig7_explanation.png){#fig:explain}

Within-event residuals under event hold-out remained spatially autocorrelated: Moran's I had a mean of 0.29 and was significant (*p* < 0.05) in 99.7% of events.

## 3.6. Sensitivity and Independent Labels

Re-extracting 150 events with `clear_perc` ≥ 0.8 (148 succeeded; two failed on Earth Engine request limits) left 99.9% of sample points unchanged (87,913 of 88,030), and event-held-out ROC-AUC was identical (0.920 under both filters; Table S2). Almost all GFD footprint pixels were observed cloud-free for most of the event, so this filter is not a meaningful source of uncertainty in our results.

On Sen1Floods11 hand labels (16,056 cells; 20% flooded), a model trained only on GFD reached a ROC-AUC of 0.856 (XGBoost; random forest 0.849; logistic regression 0.761) after the 10 overlapping GFD events were removed, and 0.854 when all GFD events from the 11 countries were removed. Per event, ROC-AUC ranged from 0.69 (Somalia) to 0.95 (Nigeria) (Table S3). Spain improved from 0.78 to 0.84 when other Spanish GFD events were allowed in training. PR-AUC, F1 and MCC are not comparable with the GFD results because the flooded share here is 20%, not 50%. Where a GFD event covered the same place within ±15 days of the Sentinel-1 date (6 events, 8654 cells), the two label sources agreed on 84% of cells (Cohen's κ = 0.50). Almost all disagreement was omission by GFD: GFD marked as flooded only 47% of the cells that were flooded in the hand labels, but only 4% of the hand-labelled dry cells.

# 4. Discussion

## 4.1. Over-Optimism Depends on the Training Set, Not Only on the Split

Our central hypothesis, that random-split scores overstate how a flood extent model performs in a new region, holds, but its size depends on the training data. Trained on all 879 events, XGBoost loses 0.034 ROC-AUC between a random split and an unseen continent. Trained on 10 events, it loses 0.100, and its internal score is higher (0.966). A typical single-region study therefore combines the two conditions that produce the largest gap: few events and evaluation on the same events. Its internal score is the least informative about transfer. Random-split accuracy was also a poor guide to which configuration transfers best: internal ROC-AUC fell as training events were added, while transfer ROC-AUC rose.

A model intended for use outside its study area should therefore be reported with at least one geographic hold-out, of unseen events and of unseen regions, because the two are not interchangeable. In our data, holding out events was barely stricter than 1° spatial blocking and less strict than holding out countries. This agrees with the general case for blocked validation of structured data [11,33] and with the large drops reported for ecological mapping [12] and single-region flood studies [13,14]. We note that spatial cross-validation can be pessimistic when the aim is to estimate map accuracy within a sampled area [34]. Our aim is different: prediction in regions without labels, for which held-out regions are the appropriate test. Model choice interacts with the validation design. Logistic regression was the lowest-scoring model but almost insensitive to the scheme, whereas random forest had the highest random-split score and lost the most. In a single Charlotte watershed, logistic regression outperformed XGBoost [9]. Rankings of algorithms from single sites depend on how the test data were split and should not be generalised.

## 4.2. Where Transfer Fails, and Why

The average hides a clear failure mode. Europe was the hardest target from every training continent; its gap with 320 training events remained 0.127, and its transfer ROC-AUC levelled off near 0.82. Three independent lines of evidence point to the same explanation. First, the flood process differs: snowmelt/ice floods had the lowest per-event skill, skill declined with latitude and snowmelt, and SHAP showed that snowmelt replaces slope and HAND as a leading predictor for these events and is about 1.6 times more important in Europe than globally. Second, Europe shows the strongest covariate shift: it had the largest share of samples outside the AOA (19.8%; 14.2% with the stricter threshold), and performance was lower there. Third, more data did not help: adding events from other continents barely changed Europe's gap, whereas it closed the gap for Africa, Asia and South America.

We read this as a domain limit rather than a sample-size limit. A model that has learned that floods occupy low, flat, well-connected terrain after heavy rain transfers well wherever that is the dominant mechanism, which is the case for most GFD events. It does not transfer to regions where a different process, here snowmelt and rain-on-snow in mid- and high-latitude catchments, controls which parts of the landscape flood. A similar dependence of transfer on hydro-climatic similarity has been reported between basins in Türkiye [17]. Several of the weakest individual events (United Kingdom 2003, 2013 and 2015; Spain 2014) are recorded as rain-driven, so cause labels alone do not explain all European failures. Small, fragmented flood extents in engineered river corridors are probably harder to map at 250 m; the negative correlation between event skill and flooded fraction (ρ = −0.33) is consistent with this, but we did not test it directly.

The dissimilarity index is useful because it can be computed without labels. It flagged the continents and samples where the model performed worse, under both thresholds tested. We recommend reporting it alongside any transferred flood map, so that users know which areas are extrapolations.

On Sen1Floods11 hand labels from countries the model had never seen, ROC-AUC was 0.85, lower than within GFD (0.918 for unseen countries) but similar to the weakest GFD continent. Part of this drop reflects a change of label definition (10 m single-date hand labels instead of a 250 m MODIS maximum extent), so it is an upper bound on the true loss of skill, not an estimate of it. The label comparison shows that GFD is a conservative label source. A model trained on it learns where floods are reliably observed from MODIS, which favours large, open, flat floodplains. This is a further reason to restrict claims to the kind of events that the GFD represents.

## 4.3. Which Predictors Transfer

Hydrography transferred best: adding HAND, upstream area, TWI and distance to river to terrain gave the largest gain on unseen continents. Meteorological predictors still improved transfer, but they widened the gap between random and continent hold-out more than any other group. They partly describe the individual event, which a model can exploit within an event but which does not generalise in the same way. Static, physically based predictors of drainage position were the most portable information in this setting, consistent with the SHAP ranking, in which slope and HAND dominate on every continent.

## 4.4. Uncertainty under Shift

Split-conformal prediction met its nominal coverage in distribution, as theory guarantees. On unseen continents, it fell to 0.878 on average and 0.819 for Europe, and under-coverage was concentrated in the flooded class. Recalibrating on source data did not help, and neither did continent-balanced training weights. The guarantee depends on exchangeability [19], and geographic shift breaks it in the regions where reliable uncertainty matters most. Because the loss was modest on average, it is easy to miss if only the mean is reported. Within a single region, spatially conformalised flood models can achieve their target coverage [13]; our results show that this does not carry over to new continents without local data.

The remedy we found is inexpensive: 50 labelled pixels from the target region were enough to bring coverage back to 0.90–0.94 on every continent. In practice, one manually checked flood scene from the new region could turn an uncalibrated transferred model into one with honest uncertainty. With 25 labels, the sets became over-conservative and calibration noisy, so 50 should be treated as a minimum rather than a target.

## 4.5. Limitations

The GFD maps 913 large, MODIS-observable events. Small, short, urban and cloud-covered floods are under-represented, so our results describe transfer among large observed floods, not all floods. MODIS pixels of 250 m mix flooded and dry land, and residuals remain spatially autocorrelated within events, so part of the error is label or scale error rather than model error. Against independent hand labels, GFD missed about half of the flooded cells, so GFD "non-flooded" samples contain flooded land; this label noise affects every score we report. Balanced 50:50 sampling fixes the prevalence: ROC-AUC is unaffected, but F1, MCC, Brier scores and conformal set sizes refer to the balanced setting. Multi-country events were assigned to their primary country, so country hold-out is approximate; continents are coarse and unequal (Asia holds 44% of events). The Copernicus DEM is a surface model, and ERA5-Land (~9 km) is coarse relative to the 250 m labels. We used fixed hyperparameters and simple tabular models deliberately. Spatial deep learning might exploit the remaining spatial structure, but it would need to be evaluated with the same geographic hold-outs before any gain is accepted. Finally, the models classify observed inundation within mapped event footprints; they are not susceptibility, hazard or forecast models.

# 5. Conclusions

Random-split evaluation overstated transfer to unseen continents by 0.034 ROC-AUC when the model was trained on 879 events, and by 0.100 when it was trained on 10. The size of this optimism gap should be reported, because it depends on how many diverse events the model was trained on. Holding out events is not a substitute for holding out regions. Transfer failed systematically where a different flood process dominates, as for European and snowmelt-driven floods; there, more training events from elsewhere did not help, and the area of applicability flagged the affected samples without labels. Conformal coverage was not maintained under geographic shift, but 50 local labels restored it. Drainage-position predictors carried the most transferable information, while event meteorology improved fit but increased optimism. For flood extent models applied outside their training regions, we recommend training on many events from many regions, validating on held-out regions, reporting the area of applicability, and recalibrating uncertainty with a small set of local labels before use.

# Supplementary Materials

The following supporting information can be downloaded at: [link]. Table S1: Area-of-applicability results under two thresholds; Table S2: Sensitivity of results to the cloud-free observation filter; Table S3: Results on Sen1Floods11 hand labels by event, and agreement between GFD and Sen1Floods11 labels.

**Author Contributions:** [AUTHOR TO CONFIRM] Conceptualization, S.[S]. and [S.N].; methodology, S.[S].; software, S.[S].; validation, S.[S].; formal analysis, S.[S].; investigation, S.[S].; data curation, S.[S].; writing—original draft preparation, S.[S].; writing—review and editing, S.[S]. and [S.N].; visualization, S.[S].; supervision, [S.N]. All authors have read and agreed to the published version of the manuscript.

**Funding:** [AUTHOR TO CONFIRM] This research received no external funding.

**Data Availability Statement:** The code, configuration files and run logs that reproduce all results are openly available at https://github.com/shyamsaran348/global-flood-transferability-geoai. The Global Flood Database v1 is available through Google Earth Engine (`GLOBAL_FLOOD_DB/MODIS_EVENTS/V1`) under a CC BY-NC 4.0 licence and is not redistributed. Copernicus GLO-30, MERIT Hydro, ERA5-Land, MODIS MCD12Q1 and JRC Global Surface Water are available through Google Earth Engine, and Sen1Floods11 is available from its public cloud storage bucket. The extracted samples can be regenerated with the provided code.

**Acknowledgments:** [AUTHOR TO CONFIRM] During the preparation of this study, the authors used Claude (Anthropic; Claude Opus 5.5, via Claude Code) to write and debug analysis code, run the experiments, search for and check literature, and draft the manuscript text. The authors have reviewed and edited the output and take full responsibility for the content of this publication.

**Conflicts of Interest:** The authors declare no conflicts of interest.

# References

1. Tellman, B.; Sullivan, J.A.; Kuhn, C.; Kettner, A.J.; Doyle, C.S.; Brakenridge, G.R.; Erickson, T.A.; Slayback, D.A. Satellite imaging reveals increased proportion of population exposed to floods. *Nature* **2021**, *596*, 80–86. https://doi.org/10.1038/s41586-021-03695-w
2. Mosavi, A.; Ozturk, P.; Chau, K.-W. Flood prediction using machine learning models: literature review. *Water* **2018**, *10*, 1536. https://doi.org/10.3390/w10111536
3. Sen, D.; Das, S. Geospatial AI for flood susceptibility mapping: a systematic literature review of parameters, methods, uncertainty quantification, and resilience frameworks. *Front. Environ. Sci.* **2026**, *14*, 1896243. https://doi.org/10.3389/fenvs.2026.1896243
4. Tehrany, M.S.; Pradhan, B.; Jebur, M.N. Flood susceptibility mapping using a novel ensemble weights-of-evidence and support vector machine models in GIS. *J. Hydrol.* **2014**, *512*, 332–343. https://doi.org/10.1016/j.jhydrol.2014.03.008
5. Rahmati, O.; Pourghasemi, H.R.; Zeinivand, H. Flood susceptibility mapping using frequency ratio and weights-of-evidence models in the Golastan Province, Iran. *Geocarto Int.* **2016**, *31*, 42–70. https://doi.org/10.1080/10106049.2015.1041559
6. Khosravi, K.; Pham, B.T.; Chapi, K.; Shirzadi, A.; Shahabi, H.; Revhaug, I.; Prakash, I.; Tien Bui, D. A comparative assessment of decision trees algorithms for flash flood susceptibility modeling at Haraz watershed, northern Iran. *Sci. Total Environ.* **2018**, *627*, 744–755. https://doi.org/10.1016/j.scitotenv.2018.01.266
7. Tien Bui, D.; Ngo, P.T.T.; Pham, T.D.; Jaafari, A.; Minh, N.Q.; Hoa, P.V.; Samui, P. A novel hybrid approach based on a swarm intelligence optimized extreme learning machine for flash flood susceptibility mapping. *Catena* **2019**, *179*, 184–196. https://doi.org/10.1016/j.catena.2019.04.009
8. Abedi, R.; Costache, R.; Shafizadeh-Moghadam, H.; Pham, Q.B. Flash-flood susceptibility mapping based on XGBoost, random forest and boosted regression trees. *Geocarto Int.* **2022**, *37*, 5479–5496. https://doi.org/10.1080/10106049.2021.1920636
9. Shrestha, S.; Dahal, D.; Bhattarai, N.; Regmi, S.; Sewa, R.; Kalra, A. Machine learning-based flood risk assessment in urban watershed: mapping flood susceptibility in Charlotte, North Carolina. *Geographies* **2025**, *5*, 43. https://doi.org/10.3390/geographies5030043
10. Dawson, G.; Butt, J.; Jones, A.; Fraccaro, P. Flood susceptibility mapping at the country scale using machine learning approaches. *Appl. AI Lett.* **2023**, *4*, e88. https://doi.org/10.1002/ail2.88
11. Roberts, D.R.; Bahn, V.; Ciuti, S.; Boyce, M.S.; Elith, J.; Guillera-Arroita, G.; Hauenstein, S.; Lahoz-Monfort, J.J.; Schröder, B.; Thuiller, W.; et al. Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* **2017**, *40*, 913–929. https://doi.org/10.1111/ecog.02881
12. Ploton, P.; Mortier, F.; Réjou-Méchain, M.; Barbier, N.; Picard, N.; Rossi, V.; Dormann, C.; Cornu, G.; Viennois, G.; Bayol, N.; et al. Spatial validation reveals poor predictive performance of large-scale ecological mapping models. *Nat. Commun.* **2020**, *11*, 4540. https://doi.org/10.1038/s41467-020-18321-y
13. Diptho, R.; Ghosh, P.; Chowdhury, S. Physically consistent and spatially conformalized machine learning for trustworthy flood susceptibility mapping of the 2024 Feni flash flood. *Discov. Geosci.* **2026**, *4*, 390. https://doi.org/10.1007/s44288-026-00759-0
14. Kurugama, K.; Kazama, S.; Hiraga, Y.; Samarasuriya, C. A comparative spatial analysis of flood susceptibility mapping using boosting machine learning algorithms in Rathnapura, Sri Lanka. *J. Flood Risk Manag.* **2024**, *17*, e12980. https://doi.org/10.1111/jfr3.12980
15. Ubaida, A.; Haider, K.Z.; Naqvi, S.A.A.; Rehman, A.; Aadil, F.; Khalid, S. Integrating multi-source geospatial data and evaluating model architecture for deep learning-based flood inundation mapping. *Remote Sens.* **2026**, *18*, 3769. https://doi.org/10.3390/rs18213769
16. Bentivoglio, R.; Isufi, E.; Jonkman, S.N.; Taormina, R. Deep learning methods for flood mapping: a review of existing applications and future research directions. *Hydrol. Earth Syst. Sci.* **2022**, *26*, 4345–4378. https://doi.org/10.5194/hess-26-4345-2022
17. Yükseler, U.; Dursun, Ö.F.; Mohammadian, A. A similar-basin learning framework for flood susceptibility prediction using historical flood inventories. *Water* **2026**, *18*, 2986. https://doi.org/10.3390/w18232986
18. Hussain, S.; Mehmood, M.S.; Jiang, J.; Yaochen, Q. Uncertainty-aware flood susceptibility mapping using calibrated ensemble machine learning in the Indus River Basin, Pakistan. *Earth* **2026**, *7*, 175. https://doi.org/10.3390/earth7060175
19. Angelopoulos, A.N.; Bates, S. Conformal prediction: a gentle introduction. *Found. Trends Mach. Learn.* **2023**, *16*, 494–591. https://doi.org/10.1561/2200000101
20. Meyer, H.; Pebesma, E. Predicting into unknown space? Estimating the area of applicability of spatial prediction models. *Methods Ecol. Evol.* **2021**, *12*, 1620–1633. https://doi.org/10.1111/2041-210X.13650
21. Gorelick, N.; Hancher, M.; Dixon, M.; Ilyushchenko, S.; Thau, D.; Moore, R. Google Earth Engine: planetary-scale geospatial analysis for everyone. *Remote Sens. Environ.* **2017**, *202*, 18–27. https://doi.org/10.1016/j.rse.2017.06.031
22. Pekel, J.-F.; Cottam, A.; Gorelick, N.; Belward, A.S. High-resolution mapping of global surface water and its long-term changes. *Nature* **2016**, *540*, 418–422. https://doi.org/10.1038/nature20584
23. Stadler, K. The country converter coco—a Python package for converting country names between different classification schemes. *J. Open Source Softw.* **2017**, *2*, 332. https://doi.org/10.21105/joss.00332
24. Yamazaki, D.; Ikeshima, D.; Sosa, J.; Bates, P.D.; Allen, G.H.; Pavelsky, T.M. MERIT Hydro: a high-resolution global hydrography map based on latest topography dataset. *Water Resour. Res.* **2019**, *55*, 5053–5073. https://doi.org/10.1029/2019WR024873
25. Muñoz-Sabater, J.; Dutra, E.; Agustí-Panareda, A.; Albergel, C.; Arduini, G.; Balsamo, G.; Boussetta, S.; Choulga, M.; Harrigan, S.; Hersbach, H.; et al. ERA5-Land: a state-of-the-art global reanalysis dataset for land applications. *Earth Syst. Sci. Data* **2021**, *13*, 4349–4383. https://doi.org/10.5194/essd-13-4349-2021
26. Sulla-Menashe, D.; Gray, J.M.; Abercrombie, S.P.; Friedl, M.A. Hierarchical mapping of annual global land cover 2001 to present: the MODIS Collection 6 Land Cover product. *Remote Sens. Environ.* **2019**, *222*, 183–194. https://doi.org/10.1016/j.rse.2018.12.013
27. Breiman, L. Random forests. *Mach. Learn.* **2001**, *45*, 5–32. https://doi.org/10.1023/A:1010933404324
28. Chen, T.; Guestrin, C. XGBoost: a scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, San Francisco, CA, USA, 13–17 August 2016; pp. 785–794. https://doi.org/10.1145/2939672.2939785
29. Pedregosa, F.; Varoquaux, G.; Gramfort, A.; Michel, V.; Thirion, B.; Grisel, O.; Blondel, M.; Prettenhofer, P.; Weiss, R.; Dubourg, V.; et al. Scikit-learn: machine learning in Python. *J. Mach. Learn. Res.* **2011**, *12*, 2825–2830.
30. Lundberg, S.M.; Lee, S.-I. A unified approach to interpreting model predictions. In *Advances in Neural Information Processing Systems 30*; Curran Associates: Red Hook, NY, USA, 2017; pp. 4765–4774.
31. Lundberg, S.M.; Erion, G.; Chen, H.; DeGrave, A.; Prutkin, J.M.; Nair, B.; Katz, R.; Himmelfarb, J.; Bansal, N.; Lee, S.-I. From local explanations to global understanding with explainable AI for trees. *Nat. Mach. Intell.* **2020**, *2*, 56–67. https://doi.org/10.1038/s42256-019-0138-9
32. Bonafilia, D.; Tellman, B.; Anderson, T.; Issenberg, E. Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1. In *Proceedings of the 2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)*, Seattle, WA, USA, 14–19 June 2020; pp. 835–845. https://doi.org/10.1109/CVPRW50498.2020.00113
33. Meyer, H.; Reudenbach, C.; Wöllauer, S.; Nauss, T. Importance of spatial predictor variable selection in machine learning applications—moving from data reproduction to spatial prediction. *Ecol. Model.* **2019**, *411*, 108815. https://doi.org/10.1016/j.ecolmodel.2019.108815
34. Wadoux, A.M.J.-C.; Heuvelink, G.B.M.; de Bruin, S.; Brus, D.J. Spatial cross-validation is not the right way to evaluate map accuracy. *Ecol. Model.* **2021**, *457*, 109692. https://doi.org/10.1016/j.ecolmodel.2021.109692
