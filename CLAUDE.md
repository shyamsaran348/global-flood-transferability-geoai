# Global Flood Transferability GeoAI — Project Brief

Context for Claude Code. Carried over from a planning conversation (Dec 2026).

## Researcher & constraints
- Researcher: Shyam (solo), supervised by his ma'am
- Timeline: 4–6 months
- Compute: local Mac + Google Earth Engine (cloud processing) + Colab if a GPU is needed
- Target journal: MDPI *Geographies*, regular issue (scope covers hydrology, geomatics,
  spatial analysis, GIS, geostatistics). Article type: research paper, no length limit,
  reproducibility expected.

## Working title
Towards Geographically Generalizable Flood Intelligence: An Explainable and
Uncertainty-Aware Multi-Source GeoAI Framework for Global Flood Extent Modelling

## Problem statement (short)
ML flood models usually report high accuracy, but they are trained and tested in one region,
often with random pixel splits. Spatial leakage inflates these scores. This study tests whether a
model trained on flood events from multiple regions predicts reliably in geographically
UNSEEN regions, whether its uncertainty estimates stay calibrated there, and why it succeeds
or fails in different regions.

## Central hypothesis
Random-split performance is optimistic. Event-held-out and region-held-out performance will be
lower, and that gap is a key finding. Appropriate features, geographic validation and
calibration improve transfer.

## Key scientific decisions (do not drift from these)
- The main contribution is GEOGRAPHICAL TRANSFERABILITY. Uncertainty, explainability and
  rigorous validation support it. Do not frame the paper as "new model beats old models".
- Terminology: GFD labels are observed flood EXTENT, not susceptibility. Use "flood extent
  modelling" or "cross-event inundation classification" unless the framing is extended later.
  Susceptibility ≠ forecasting ≠ risk.
- Keep the architecture simple at first (LR, RF, XGBoost, CatBoost). Add a CNN, GNN or
  Transformer only if experiments justify it.
- Avoid temporal leakage. Do not use 2020/2021 land cover (WorldCover) for 2000–2018 events.
  Use temporally matched products or leave land cover out of historical experiments.
- Population (WorldPop) only goes into a separate exposure analysis, never into the predictors.
- Holding out events ≠ holding out regions. Later milestones need country/spatial-block holdouts.
- Conformal prediction does NOT guarantee coverage under geographic shift. Test this
  empirically.
- Balanced 50:50 sampling is a design choice and does not reflect real flood prevalence.
- Claims are limited to the represented events and regions (GFD = 913 successfully mapped
  events, not all floods).
- Prefer an honest strict-validation score (e.g. 0.86 AUC) over an inflated random-split score.
- Unverified literature: a "2026 Frontiers in Env. Sci. review of 200 flood susceptibility studies"
  and a "Nov 2026 Remote Sensing paper on Sen1Floods11 multi-source flood mapping" came from
  an AI-generated plan. Verify both before citing or basing novelty claims on them.
- Geographies precedent: Charlotte NC flood susceptibility with RF/XGBoost/LR
  (Geographies 2025, 5(3), 43). A single-area ML benchmark is NOT novel for this journal.
  Transferability is the differentiator.

## Datasets
| Dataset | Earth Engine ID / source | Role |
|---|---|---|
| Global Flood Database v1 | `GLOBAL_FLOOD_DB/MODIS_EVENTS/V1` | Labels (913 events, 2000–2018). Bands: flooded, duration, clear_views, clear_perc, jrc_perm_water. CC BY-NC 4.0: don't redistribute raw data |
| Copernicus DEM GLO-30 | `COPERNICUS/DEM/GLO30` (check current ID; band `DEM`) | Elevation, slope, terrain derivatives (note: surface model, includes buildings/trees) |
| CHIRPS | EE catalog (daily) | Antecedent/accumulated rainfall (Phase 2), coverage ~50–60°N–S |
| ERA5-Land | EE catalog | Soil moisture and other climate variables (Phase 2) |
| HydroSHEDS | EE catalog | Drainage and distance-to-river features (Phase 2) |
| Sen1Floods11 | GitHub (cloudtostreet) | Independent check using the 446 hand-labelled chips |

Resolution caveat: the GFD catalog says ~250 m MODIS but its band table shows 30 m pixels.
Always read `projection().nominalScale()` and record the actual value.

## Pilot sampling rules (Milestone 01)
- label = flooded (1/0); mask jrc_perm_water == 1; quality filter clear_perc >= 50 (pilot choice,
  run a sensitivity test later)
- stratifiedSample, N_PER_CLASS = 300, seed = 42, scale = native flooded scale, tileScale = 4
- Attach event_id, country, event_time to every sample
- 12–15 pilot events chosen from the inventory across different continents, causes and climates

## Milestones
1. **M01 Dataset feasibility (weeks 1–2): CURRENT.** Export the GFD inventory CSV, summarise
   events by country, continent, cause and severity, record the flooded-band native scale, pick
   pilot events, extract samples (elevation and slope only), and run the baseline (LR + RF), random
   split vs GroupKFold by event_id. Metrics: ROC-AUC, PR-AUC, F1, MCC, Brier.
   Stop if: there's only one class, most events have few samples, one region dominates, many
   predictor values are NaN, or event IDs are missing.
2. M02 Multi-source features (weeks 3–5): rainfall, terrain derivatives (TWI, HAND if feasible),
   hydrology, temporally matched land cover.
3. M03 Geographic generalisation (weeks 6–9): spatial blocks, leave-one-country-out,
   leave-one-continent-out, swapping train and test continents.
4. M04 Method (weeks 10–14): transfer strategy, calibration, conformal (MAPIE), coverage under shift.
5. M05 Explainability + ablation (weeks 15–17): global vs regional SHAP, Moran's I on residuals,
   feature-group ablations A1–A6.
6. M06 Manuscript (weeks 18–24).

First things to report back after M01: total events, number of unique countries, top 15 countries,
distribution of flood causes, native scale of the flooded band.

### M01 inventory findings (notebook 02, 2026-12-13)
- 913 events, 2000–2018, no missing/duplicate ids. Flooded band native scale = **250 m** (EPSG:4326),
  so use scale=250 for sampling, not 30 m.
- 110 primary countries (DFO `dfo_country`), 168 countries touched. 615/913 events span several
  countries: `cc` lists all of them and its first entry is NOT the main country. For leave-one-country-out,
  decide whether to clip events to country borders or assign by primary country.
- Continents (continent_7): Asia 398, Africa 143, N America 130, S America 93, Europe 92, Oceania 57.
  Asia ≈ 44%: large but not a stop condition; watch it in leave-one-continent-out.
- Median 4 events per primary country; only 21 countries have ≥10 events.
- `dfo_main_cause` is messy free text → grouped (src/data/inventory.py CAUSE_GROUPS): heavy/torrential
  rain 599, monsoon 152, tropical cyclone 95, snowmelt/ice 52, dam/levee 14.
- Severity: 1.0 → 541, 1.5 → 201, 2.0 → 171.
- Earth Engine project: `e-shyam-flood` (noncommercial, registered, currently in "Restricted Mode"
  = reduced concurrency; use ≤ 8 parallel requests), set in `.env`.

### Implementation decisions (2026-12-13), deviations from the original plan in bold
- **`clear_perc` is a 0–1 fraction**: the quality filter is `clear_perc >= 0.5`, not `>= 50`.
- **DEM = `COPERNICUS/DEM/GLO30_2024_1`** (GLO30 v1 is deprecated). Slope at 30 m, then mean to 250 m.
- **Rainfall from ERA5-Land, not CHIRPS** (CHIRPS stops at 50°; it would leave high-latitude events without rain).
- Land cover = MODIS MCD12Q1 for the year before the event (temporally matched). Hydrography = MERIT Hydro.
- Two-stage sampling (stratifiedSample on the label, then sampleRegions for the predictors): same values, ~6× faster, no time-outs.
- Study set: events with ≥ 1000 valid flooded and dry pixels → 879 events, 107 countries, 521,751 samples
  (`configs/study_events.csv`, `data/processed/global_v1/`). Pilot: 15 events, `configs/pilot_events.csv`.
- Country hold-out assigns each whole event to its DFO primary country; spatial blocks are the purely geometric complement.

### Main results so far (full data, XGBoost; details in outputs/tables)
- ROC-AUC: random 0.940 → 1° blocks 0.932 → unseen event 0.931 → unseen country 0.918 → unseen continent 0.906.
  The gap is modest with 879 diverse events but was 0.10 in the 15-event pilot → training-diversity
  experiment (notebook 08) tests "how many events before a model transfers".
- Europe transfers worst (0.83); 20% of its samples fall outside the AOA, and AUC is lower there. Snowmelt
  is the distinguishing driver (SHAP).
- Conformal (90%): coverage 0.90 on unseen events, 0.88 on unseen continents (Europe 0.82); 50–100 local labels restore it.
  Continent-balanced weighting does not help (negative result).
- Ablation: hydrography adds the most transferable skill; meteorology widens the random-vs-continent gap.
- Within-event residuals are spatially autocorrelated in 99.7% of events (Moran's I median 0.27).
- **Training diversity (headline, nb08):** internal-vs-continent gap 0.100 at 10 events → 0.063 at 80 → 0.044 at 320.
  Internal AUC falls as events are added, while transfer AUC rises. Europe's gap stays at 0.127 even at 320 events (domain limit,
  not sample size). Figure: `scripts/fig_training_diversity.py`.
- Continent swap: Europe is the hardest target from every source (0.77–0.83), yet Europe-trained models transfer OK (0.87–0.91).
- AOA finding robust to the threshold (0.95 quantile: Europe 14.2% outside, AUC 0.768 vs 0.839).
- clear_perc filter is nearly inactive (≥99.9% of footprint pixels ≥ 0.8). The 0.8 rerun on 148 events gives identical AUC.
- Sen1Floods11 check (`scripts/sen1floods11_check.py`): GFD-trained XGB gives AUC 0.856 on 16,056 hand-labelled 250 m cells
  (0.854 with those countries removed); GFD misses ~53% of hand-labelled flooded cells (κ 0.50) → GFD labels are conservative.
- **Review-driven revisions (2026-12-13):** few-shot recalibration with labels from the same events was optimistic. Event-disjoint
  labels from 5 events restore mean coverage (0.902) but 1 event makes it worse (0.867). Robustness: `scripts/robustness_checks.py`
  (slope ≤ 5°, HAND ≤ 10 m negatives, event-bootstrap CIs, Europe decomposition: UK 0.636, large floods 0.726), `scripts/fixed_n_diversity.py`
  (+0.011 for spread vs single source at N = 40), `scripts/morans_within_class.py`. The AOA now uses weights without the target continent (Europe 16.5% outside).
- **Manuscript (Geographies/MDPI): `paper/manuscript/`.** Edit `manuscript_src.md` + `references.py` only; `python paper/manuscript/build.py`
  numbers citations by first appearance and writes `build/manuscript.docx` + `supplementary.docx`. Figures: `scripts/make_paper_figures.py`
  (600 dpi). Open items: `SUBMISSION_CHECKLIST.md` (names, CRediT, AI declaration, MDPI template, reviewers).
- Drafts in paper/: introduction, methods, results, discussion+conclusions. References confirmed in references_verified.md.

## Repository layout
```
global-flood-transferability-geoai/
├── configs/            # m01_feasibility.yaml, pilot_events.csv, study_events.csv
├── data/               # raw/ interim/ processed/  (gitignored; GFD is CC BY-NC)
├── notebooks/          # 01 EE setup · 02 inventory · 03 feasibility · 04 pilot baseline · 05 geographic (M03)
│                       # 06 uncertainty under shift (M04) · 07 explainability+ablation (M05) · 08 training diversity
├── src/
│   ├── data/           # earth_engine.py, inventory.py, extraction.py, validation.py
│   ├── preprocessing/  # feature_engineering.py, sampling.py
│   ├── models/         # baselines.py (lr, rf, xgb, catboost)
│   ├── evaluation/     # metrics, validation_schemes, run_cv, uncertainty, shift_experiment,
│   │                   # spatial_stats (Moran's I), training_diversity
│   └── explainability/ # shap_analysis.py, regional_analysis.py (area of applicability)
├── experiments/        # run outputs, one folder per run
├── outputs/            # figures, maps, metric tables
├── paper/              # lit matrix, manuscript drafts
├── tests/
├── requirements.txt
├── README.md
└── .gitignore          # data/, credentials, .ipynb_checkpoints, EE tokens
```

## Local setup notes
- Python venv at `.venv` (3.12 is what's installed on this Mac; 3.11 was the original plan, either works).
  Packages in requirements.txt.
- Earth Engine: run `earthengine authenticate` once, then `ee.Initialize(project=PROJECT_ID)`.
  PROJECT_ID lives in `.env` (`EE_PROJECT_ID=...`, see `.env.example`); never commit credentials.
- Inventory is pulled with `getInfo()` (913 rows is small) and saved locally to `data/raw/`.
  Larger EE exports go to Google Drive.
- Fix random seeds everywhere and log each run's config to experiments/.
