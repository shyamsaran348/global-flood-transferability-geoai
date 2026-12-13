# Reference check (2026-12-13)

Status: ✅ = bibliographic details confirmed from publisher/indexing page · ⚠️ = candidate found, must read before citing

## Confirmed
| Key | Citation | Used for |
|---|---|---|
| ✅ Tellman2021 | Tellman, B. et al. (2021). Satellite imaging reveals increased proportion of population exposed to floods. *Nature* 596, 80–86. doi:10.1038/s41586-021-03695-w | GFD labels (913 events, 2000–2018, 250 m) |
| ✅ Yamazaki2019 | Yamazaki, D., Ikeshima, D., Sosa, J., Bates, P.D., Allen, G.H., Pavelsky, T.M. (2019). MERIT Hydro: A high-resolution global hydrography map based on latest topography dataset. *Water Resources Research* 55(6), 5053–5073. doi:10.1029/2019WR024873 | HAND, upstream area, TWI, rivers. Licence CC BY-NC 4.0 / ODbL |
| ✅ MunozSabater2021 | Muñoz-Sabater, J. et al. (2021). ERA5-Land: a state-of-the-art global reanalysis dataset for land applications. *Earth System Science Data* 13, 4349–4383. doi:10.5194/essd-13-4349-2021 | Rainfall, soil moisture, snowmelt |
| ✅ MeyerPebesma2021 | Meyer, H., Pebesma, E. (2021). Predicting into unknown space? Estimating the area of applicability of spatial prediction models. *Methods in Ecology and Evolution* 12(9), 1620–1633. doi:10.1111/2041-210X.13650 | AOA / dissimilarity index |
| ✅ AngelopoulosBates2023 | Angelopoulos, A.N., Bates, S. (2023). Conformal Prediction: A Gentle Introduction. *Foundations and Trends in Machine Learning* 16(4), 494–591. doi:10.1561/2200000101 | Split conformal, LAC score |
| ✅ LundbergLee2017 | Lundberg, S.M., Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems* 30, 4765–4774. arXiv:1705.07874 | SHAP |
| ✅ Roberts2017 | Roberts, D.R. et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* 40(8), 913–929. doi:10.1111/ecog.02881 | Block CV; also warns that blocking can induce extrapolation (relevant to our AOA results) |
| ✅ Ploton2020 | Ploton, P. et al. (2020). Spatial validation reveals poor predictive performance of large-scale ecological mapping models. *Nature Communications* 11, 4540. doi:10.1038/s41467-020-18321-y | Over-optimism of random CV |
| ✅ Bonafilia2020 | Bonafilia, D., Tellman, B., Anderson, T., Issenberg, E. (2020). Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1. *CVPR Workshops*, 210–211 (CVF) / 835–845 (IEEE). doi:10.1109/CVPRW50498.2020.00113 | Independent label check (11 events, 6 continents). Use the IEEE page range |
| ✅ Stadler2017 | Stadler, K. (2017). The country converter coco – a Python package for converting country names between different classification schemes. *Journal of Open Source Software* 2(16), 332. doi:10.21105/joss.00332 | Country/continent assignment |
| ✅ Shrestha2025 | Shrestha, ..., Kalra (2025). Machine Learning-Based Flood Risk Assessment in Urban Watershed: Mapping Flood Susceptibility in Charlotte, North Carolina. *Geographies* 5(3), 43. doi:10.3390/geographies5030043 | Journal precedent: single-watershed RF/XGB/LR; there LR beat XGB. Check full author list |

Note on AOA: Meyer & Pebesma's best-performing threshold in simulations was the 0.95 quantile of training DI; our code
uses Q3 + 1.5·IQR (the outlier-removed maximum in the CAST package). State which one you use and consider a sensitivity check.

## Still to confirm
MCD12Q1 v061: cite the dataset DOI 10.5067/MODIS/MCD12Q1.061 (Friedl & Sulla-Menashe); check the author/year on the LP DAAC page.
Copernicus GLO-30 DEM: cite the ESA/Copernicus DEM product handbook (check current version).
TreeExplainer: Lundberg et al. (2020) Nature Machine Intelligence 2, 56–67, if exact tree SHAP is described (check before citing).

## The two AI-plan citations flagged in CLAUDE.md: RESOLVED (full text read 2026-12-13)
- ✅ Sen, D., Das, S. (2026). Geospatial AI for flood susceptibility mapping: a systematic literature review of parameters,
  methods, uncertainty quantification, and resilience frameworks. *Front. Environ. Sci.* 14, 1896243 (19 Oct 2026).
  doi:10.3389/fenvs.2026.1896243. **200 studies confirmed** ("compiles 200 peer-reviewed FSM studies (2010–2024) from 4,624
  records"; PRISMA 635 − 435 = 200). Validation table (Table 3) verified. The numbers are descriptive, not meta-analytic. Safe to cite.
- ✅ Ubaida, A., Haider, K.Z., Naqvi, S.A.A., Rehman, A., Aadil, F., Khalid, S. (2026). Integrating multi-source geospatial data
  and evaluating model architecture for deep learning-based flood inundation mapping. *Remote Sens.* 18(21), 3769 (2 Nov 2026).
  doi:10.3390/rs18213769. **Uses Sen1Floods11** (431 hand-labelled chips; Bolivia excluded). Event hold-out drops IoU by 24–26 points.
  Safe to cite for "event-level evaluation"; it does NOT test cross-region transfer.
- Neither paper undermines our novelty: A1 documents the validation gap; D6 shows the event-hold-out drop for deep learning on chips.

## Tellman 2021 figures (checked against the abstract via Europe PMC; main text paywalled)
"913 large flood events from 2000 to 2018" at "250-metre resolution"; "255-290 million people directly affected";
"total population in locations with satellite-observed inundation grew by 58-86 million from 2000 to 2015", an "increase of 20 to
24 per cent in the proportion of the global population exposed to floods". The 20–24% is the change in the *share* of the
population exposed, not the population growth. Limitations in the main text (cloud, short or urban floods) are not yet checked:
read the paper's Methods/Discussion with library access before citing them.

Full literature list with verification levels: `literature_review.md`.

Sources: nature.com/articles/s41586-021-03695-w · onlinelibrary/doi 10.1111/2041-210X.13650 (via arxiv.org/abs/2005.07939) ·
research-information.bris.ac.uk (Yamazaki 2019 PDF) · essd.copernicus.org/articles/13/4349/2021 ·
nowpublishers.com/article/Details/MAL-101 · frontiersin.org/…/fenvs.2026.1896243/full · mdpi.com/2072-4292/18/21/3769

## Added 2026-12-13 (close prior work, cited in Introduction and Discussion)
- ✅ Ratté-Fortin, C., Chokmani, K., Turcotte, R. (2026). A transferable deep learning framework for flood mapping: spatial generalization across hydro-climatic regimes using satellite imagery. *Int. J. Appl. Earth Obs. Geoinf.* 149, 105321. doi:10.1016/j.jag.2026.105321. Leave-one-location-out over 18 events (C2S-MS), S1/S2 U-Nets. Publisher page blocked (403); details from search + SSRN preprint (10.2139/ssrn.6282373). Check the final author list on the version of record.
- ✅ Kolluru, V. et al. (2026). Land cover and flood type govern the detection limits of satellite-based flood mapping across diverse global flood events. arXiv:2606.07780. Prithvi-EO-2.0 on 19 unseen events, 6 continents; tree cover/built-up IoU ≈ 4%.
- ✅ Simantiris, G. et al. (2026). AIFloodSense. *Remote Sens.* 18(6), 938. doi:10.3390/rs18060938. Aerial images, 230 events; leave-one-continent-out (Africa weakest). LOCO details not read verbatim; check in the PDF.
- ✅ Nisfer, I. et al. (2026). Conformal risk control for Sentinel-1 flood maps under event shift and local recalibration. arXiv:2611.33235, accepted at IEEE AGERS 2026. 10 leave-one-event-out folds; source thresholds fail in 8/10; local recalibration meets target in 0.95% (10 groups) / 8% (20 groups) of draws. Closest prior work for our conformal section.
