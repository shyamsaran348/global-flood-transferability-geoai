# 2. Materials and Methods (draft)

> Draft generated from the code in this repository. Numbers come from the runs in `experiments/`;
> every reference marked [verify] must be checked against the original source before submission.

## 2.1 Flood events and labels

Flood labels come from the Global Flood Database v1 (GFD; Tellman et al., 2021), which maps
913 flood events between 2000 and 2018 from MODIS imagery. Each event is a multiband image with
a binary `flooded` band, a `jrc_perm_water` band identifying permanent water (JRC Global Surface
Water), and `clear_views`/`clear_perc` bands giving the number and share of cloud-free
observations. We accessed the collection through Google Earth Engine (`GLOBAL_FLOOD_DB/MODIS_EVENTS/V1`).
The native resolution of the `flooded` band is 250 m (EPSG:4326; read from the image projection,
which differs from the 30 m stated in the catalogue's band table).

We treat GFD as **observed maximum flood extent** for each event. Our models therefore perform
cross-event inundation classification; they are not susceptibility, hazard or forecast models.

Per event, pixels were removed when they were permanent water (`jrc_perm_water` = 1) or when
fewer than half of the observations during the event were cloud-free (`clear_perc` < 0.5; note
that this band is stored as a 0–1 fraction). In practice this filter removes very few pixels:
in a check of six random events, ≥ 99.9% of non-permanent-water footprint pixels had
`clear_perc` ≥ 0.8. A sensitivity run with the stricter threshold is reported in Section 3.7. Events were retained when at least 1,000 valid
flooded and 1,000 valid non-flooded pixels remained, giving 879 events in 107 countries
(Table 1).

Each event was assigned to the main country recorded by the Dartmouth Flood Observatory
(`dfo_country`, eight misspelt or sub-national entries corrected), and to a continent with the
seven-continent scheme of `country_converter` (Stadler, 2017). 615 of the 913 events span more
than one country. Free-text flood causes (`dfo_main_cause`, 90 distinct strings) were grouped into
five mechanisms: heavy/torrential rain, monsoon, tropical cyclone, snowmelt/ice, and dam/levee
failure (rules in `src/data/inventory.py`).

## 2.2 Predictors

All predictors were computed in Earth Engine and aggregated (mean) onto each event's 250 m grid
(Table 2). Population and other exposure variables were excluded from the predictors.

- **Terrain**: elevation and slope from the Copernicus GLO-30 DEM (2024 release). Slope was
  computed at 30 m before aggregation to avoid the flattening produced by computing slope on a
  coarse grid. GLO-30 is a surface model, so elevations include buildings and canopy.
- **Hydrography**: height above nearest drainage (HAND), log10 upstream area, topographic wetness
  index (TWI = ln(a / tan β), with a the specific catchment area from upstream area and β the
  local slope) and distance to the nearest river (upstream area ≥ 100 km², capped at ~23 km),
  from MERIT Hydro v1.0.1 (Yamazaki et al., 2019).
- **Meteorology** (ERA5-Land daily aggregates; Muñoz-Sabater et al., 2021): total
  precipitation during the event and in the 7 and 30 days before it, mean top-layer soil moisture
  in the 3 days before the event, and snowmelt in the 30 days before it. ERA5-Land was preferred
  over CHIRPS because CHIRPS does not cover latitudes above 50°, which would leave the
  high-latitude events without rainfall data.
- **Land cover**: fractions of six grouped IGBP classes from MODIS MCD12Q1 v061 for the year
  before each event (2001 for the 2000 events). Using land cover from the year before each event
  avoids applying 2020–2021 land cover (e.g. ESA WorldCover) to 2000–2018 floods.

## 2.3 Sampling

From each event we drew a stratified random sample of 300 flooded and 300 non-flooded valid
pixels (Earth Engine `stratifiedSample`, seed 42). Points were selected on the label band first
and predictors were then evaluated at those points; this two-stage procedure gives identical
values and avoids computation time-outs on very large event footprints. Points where any
predictor was masked (e.g. ERA5-Land over open water near coasts) were dropped during sampling,
which removed 1.1% of points (521,751 samples remain, mean 594 per event). Balanced sampling is a design choice: it fixes the prevalence at
50% in every event, so probabilities and F1 refer to this balanced setting and not to real flood
prevalence.

## 2.4 Models

Logistic regression (standardised predictors), random forest (300 trees, minimum leaf size 5,
bootstrap fraction 0.5) and XGBoost (400 trees, depth 6, learning rate 0.05, hist method) were
used with fixed hyperparameters and seed 42. The architecture was deliberately kept simple: the
aim is to measure transferability, not to propose a new classifier.

## 2.5 Validation schemes

The same data were evaluated under schemes of increasing geographic strictness:
random stratified 5-fold (pixel level); 5-fold spatial blocking on 1°, 2.5°, 5° and 10° grids;
5-fold grouped by event; 5-fold grouped by country; leave-one-continent-out; and a continent-swap
design training on a single continent and testing on each of the others. Groups were assigned to
folds by a seeded random permutation. Metrics: ROC-AUC, PR-AUC, F1 and MCC at a threshold of
0.5, Brier score, and expected calibration error (ECE, 10 equal-width bins).

## 2.6 Calibration and conformal prediction under shift

For each held-out continent, events from the remaining continents were split by event into
fitting (70%), calibration (15%) and in-distribution test (15%) sets. Platt scaling and isotonic
regression were fitted on the calibration events, together with a split-conformal threshold
(least-ambiguous-set score 1 − p̂(y); target coverage 90%; Angelopoulos & Bates, 2023).
Coverage, set size and class-conditional coverage were then measured on the in-distribution
events and on the held-out continent. The conformal guarantee assumes exchangeability between
calibration and test data. A held-out continent violates that assumption, so coverage there is
an empirical result rather than a guarantee. We also tested local recalibration: refitting Platt
scaling and the conformal threshold on k ∈ {25, 50, 100, 200} labelled samples from the held-out
continent (10 random repeats), and evaluating on the remaining samples. As a simple transfer
strategy, models trained with continent-balanced sample weights were compared with pooled
training.

## 2.7 Explanation of transfer success and failure

- Feature-group ablations (A1 terrain; A2 +hydrography; A3 +meteorology; A4 all; A5 static
  predictors only; A6 all except terrain) under random, event and continent hold-out.
- SHAP values (TreeExplainer; Lundberg & Lee, 2017) from one global XGBoost model,
  computed on up to 4,000 samples per continent and averaged by continent and by flood
  mechanism. Rank agreement between continents was summarised with Spearman's ρ.
- Moran's I of event-held-out residuals within each event (8 nearest neighbours, great-circle
  distance, 99 permutations), to test for remaining spatial structure.
- Area of applicability (AOA; Meyer & Pebesma, 2021): an importance-weighted
  dissimilarity index between each held-out-continent sample and the training data, with the
  threshold set from cross-validated training dissimilarities (Q3 + 1.5 IQR; the 0.95 quantile was
  tested as a sensitivity check). Performance was compared inside and outside the AOA.
- Training diversity: for each held-out continent, N ∈ {10, 20, 40, 80, 160, 320} training events
  were drawn at random from the other continents (5 repeats). For each draw we report the ROC-AUC
  of a random 80/20 pixel split within the N events (the figure a single-study evaluation would
  report) and the ROC-AUC of the same configuration on the held-out continent.
- Spearman correlation between per-event held-out ROC-AUC and event characteristics (latitude,
  slope, HAND, rainfall, snowmelt, flooded fraction, severity, year), and per-event performance
  by flood mechanism.

## 2.8 Independent labels (Sen1Floods11)

The 446 hand-labelled chips of Sen1Floods11 v1.1 (Bonafilia et al., 2020; 10 m, 11 events in
2016–2019) were aggregated onto a global grid with the GFD cell size (0.002246°). Cells with at least
90% labelled pixels were kept. A cell was labelled flooded when at least half of it was water
that is not permanent water (JRC Global Surface Water seasonality of 12 months). A cell was labelled
dry when less than 5% of it was water and it was not mostly permanent water. Mixed cells were dropped.
Up to 30 cells per class were drawn from each chip (seed 42). Predictors were computed as in
Section 2.2. Sen1Floods11 provides only the Sentinel-1 date, so the meteorological "event" window was
set to the 12 days before it (the median GFD event duration). Models were trained on GFD after
removing (a) the 10 GFD events that overlap these floods in space and within ±15 days, or (b) all GFD
events from the 11 countries. Where GFD and Sen1Floods11 cover the same flood, their labels were
compared directly (agreement and Cohen's κ).

## 2.9 Reproducibility

All code, configuration (seeds, thresholds, event lists) and run logs are in the project
repository; each experiment writes its configuration and per-fold metrics to `experiments/`.
GFD data are licensed CC BY-NC 4.0 and are not redistributed; the extracted samples can be
regenerated with the provided code.
