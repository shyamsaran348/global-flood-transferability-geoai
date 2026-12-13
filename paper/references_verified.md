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

## The two AI-plan citations flagged in CLAUDE.md
- ⚠️ "2026 Frontiers in Env. Sci. review of ~200 flood susceptibility studies": the likely match is Sen & Das (2026),
  "Geospatial AI for flood susceptibility mapping: a systematic literature review of parameters, methods,
  uncertainty quantification, and resilience frameworks", *Front. Environ. Sci.*, doi:10.3389/fenvs.2026.1896243.
  A table in it reports "182 (91.0%)", which implies about 200 studies, but the total was NOT confirmed. Read the full text.
  Its stated gap (no calibrated, probabilistic outputs) supports our M04 framing.
- ⚠️ "Nov 2026 Remote Sensing paper on Sen1Floods11 multi-source mapping": no exact match found. The closest is
  "Integrating Multi-Source Geospatial Data and Evaluating Model Architecture for Deep Learning-Based Flood
  Inundation Mapping", *Remote Sensing* 18(21), 3769 (https://www.mdpi.com/2072-4292/18/21/3769). Vol. 18 issue 21
  would be about November 2026. Read it to confirm whether it uses Sen1Floods11 before citing it.

Sources: nature.com/articles/s41586-021-03695-w · onlinelibrary/doi 10.1111/2041-210X.13650 (via arxiv.org/abs/2005.07939) ·
research-information.bris.ac.uk (Yamazaki 2019 PDF) · essd.copernicus.org/articles/13/4349/2021 ·
nowpublishers.com/article/Details/MAL-101 · frontiersin.org/…/fenvs.2026.1896243/full · mdpi.com/2072-4292/18/21/3769
