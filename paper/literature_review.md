# Literature for the Introduction and Discussion (collected 2026-12-13)

How each entry was checked:
- **[V]**: bibliographic details confirmed from Crossref or the publisher page, *and* the number we use
  confirmed from the abstract or full text.
- **[B]**: bibliographic details confirmed; the specific number or claim NOT yet confirmed. Read the
  paper before quoting a number from it.
- **[P]**: preprint, not peer-reviewed. Cite only with "preprint" and only if nothing peer-reviewed says the same.

Several publishers (Elsevier, Wiley, Taylor & Francis, ResearchGate) block automated reading, so
abstracts came from Crossref or Semantic Scholar where possible.

---

## A. Reviews that set up the problem

| # | Reference | Status | What we use it for |
|---|---|---|---|
| A1 | Sen, D., Das, S. (2026). Geospatial AI for flood susceptibility mapping: a systematic literature review of parameters, methods, uncertainty quantification, and resilience frameworks. *Front. Environ. Sci.* 14, 1896243. doi:10.3389/fenvs.2026.1896243 | **[V]** for abstract, Tables 2, 3, 6 and 7. Sections 9–13 not read word for word | **Key citation.** Reviews 200 studies (2010–2024). Of these, 59% used a random 70:30/80:20 split (mean AUC 0.934) and 14% random k-fold (0.928). Only 13% used spatial blocks (0.886) and 6% leave-region-out (0.871). The abstract says 73% of studies report AUCs "inflated by an estimated 0.05 units due to … spatially naive validation". It also reports that 48% give no uncertainty-quantified output and only 6% report calibration metrics. AUC by method family: ensemble ML mean 0.921, deep learning 0.931, metaheuristic hybrids 0.961 (range 0.93–0.99). Caveat: the review says its numbers are descriptive, not pooled meta-analysis estimates, so cite them as "reported", not as an effect size. |
| A2 | Mosavi, A., Ozturk, P., Chau, K. (2018). Flood prediction using machine learning models: literature review. *Water* 10(11), 1536. doi:10.3390/w10111536 | [V] (abstract) | Rapid growth of ML in flood modelling, and the push for "more accurate" hybrids. It is about *forecasting* more than extent; cite only for general context. |
| A3 | Bentivoglio, R., Isufi, E., Jonkman, S.N., Taormina, R. (2022). Deep learning methods for flood mapping: a review of existing applications and future research directions. *HESS* 26, 4345–4378. doi:10.5194/hess-26-4345-2022 | [V] (abstract quote) | "A major challenge lies in developing deep learning models that can generalize to unseen case studies." |

## B. Single-region studies with high accuracy on random or in-area validation

These show the typical design our study questions. **Do not describe any of them as "wrong".**
They answer a different, in-area question. Phrase it as: "most studies evaluate within the
study area, e.g. [B1–B7]".

| # | Reference | Status | Study area / design / reported skill |
|---|---|---|---|
| B1 | Tehrany, M.S., Pradhan, B., Jebur, M.N. (2014). Flood susceptibility mapping using a novel ensemble weights-of-evidence and support vector machine models in GIS. *J. Hydrol.* 512, 332–343. doi:10.1016/j.jhydrol.2014.03.008 | [B] | Kuala Terengganu, Malaysia; WoE+SVM. A classic early ML flood susceptibility paper. AUC not checked. |
| B2 | Rahmati, O., Pourghasemi, H.R., Zeinivand, H. (2016). Flood susceptibility mapping using frequency ratio and weights-of-evidence models in the Golastan Province, Iran. *Geocarto Int.* 31(1), 42–70. doi:10.1080/10106049.2015.1041559 | [B] | Statistical baseline (FR, WoE). Online 2015, issue 2016. AUC not checked. |
| B3 | Khosravi, K. et al. (2018). A comparative assessment of decision trees algorithms for flash flood susceptibility modeling at Haraz watershed, northern Iran. *Sci. Total Environ.* 627, 744–755. doi:10.1016/j.scitotenv.2018.01.266 | [V] (abstract) | 201 flood locations, 11 factors, LMT/REPT/NBT/ADT; ADT best. The exact AUC is not in the abstract. |
| B4 | Bui, D.T. et al. (2019). A novel hybrid approach based on a swarm intelligence optimized extreme learning machine for flash flood susceptibility mapping. *CATENA* 179, 184–196. doi:10.1016/j.catena.2019.04.009 | [V] (abstract) | NW Vietnam, 654 flash-flood locations; PSO-ELM **AUC-ROC = 0.954**. An example of a "novel hybrid" with a high single-area score. |
| B5 | Abedi, R., Costache, R., Shafizadeh-Moghadam, H., Pham, Q.B. (2022). Flash-flood susceptibility mapping based on XGBoost, random forest and boosted regression trees. *Geocarto Int.* 37(19), 5479–5496. doi:10.1080/10106049.2021.1920636 | [V] (abstract) | Bâsca Chiojdului basin, Romania; 962 events; **RF AUC = 0.956**, BRT 0.899, XGBoost 0.892, CART 0.868. Published online 2021. |
| B6 | Shrestha, … Kalra (2025). Machine learning-based flood risk assessment in urban watershed: mapping flood susceptibility in Charlotte, North Carolina. *Geographies* 5(3), 43. doi:10.3390/geographies5030043 | [B] (abstract only; check the full author list) | **Same journal.** Briar Creek, Charlotte; 750 inventory points; LR beat RF (bagging) and XGBoost. |
| B7 | Kurugama, K., Kazama, S., Hiraga, Y., Samarasuriya, C. (2024). A comparative spatial analysis of flood susceptibility mapping using boosting machine learning algorithms in Rathnapura, Sri Lanka. *J. Flood Risk Manag.* 17(2), e12980. doi:10.1111/jfr3.12980 | [V] (abstract) | **Best bridge citation**: LightGBM AUC = 0.970 on the test set, but for "predictions beyond the training region" performance was only moderate (minimum AUC 0.737). |
| B8 | Dawson, G., Butt, J., Jones, A., Fraccaro, P. (2023). Flood susceptibility mapping at the country scale using machine learning approaches. *Applied AI Letters* 4(4), e88. doi:10.1002/ail2.88 | [V] (abstract) | England, country scale; XGBoost AUC 0.93; "performed well on unseen areas" (within England). A country-scale example. |

## C. Spatial validation: the methodological basis

| # | Reference | Status | Use |
|---|---|---|---|
| C1 | Roberts, D.R. et al. (2017). *Ecography* 40(8), 913–929. doi:10.1111/ecog.02881 | [V] | Block CV for structured data; blocking can also force extrapolation. |
| C2 | Ploton, P. et al. (2020). *Nat. Commun.* 11, 4540. doi:10.1038/s41467-020-18321-y | [V] | Random CV suggested >50% of biomass variance explained; spatial CV showed almost none. |
| C3 | Meyer, H., Reudenbach, C., Wöllauer, S., Nauss, T. (2019). Importance of spatial predictor variable selection in machine learning applications – moving from data reproduction to spatial prediction. *Ecol. Model.* 411, 108815. doi:10.1016/j.ecolmodel.2019.108815 | [B] | Spatial prediction vs data reproduction. |
| C4 | Meyer, H., Pebesma, E. (2021). *Methods Ecol. Evol.* 12(9), 1620–1633. doi:10.1111/2041-210X.13650 | [V] | Area of applicability (AOA). |
| C5 | Wadoux, A.M.J.-C., Heuvelink, G.B.M., de Bruin, S., Brus, D.J. (2021). Spatial cross-validation is not the right way to evaluate map accuracy. *Ecol. Model.* 457, 109692. doi:10.1016/j.ecolmodel.2021.109692 | [V] (bibliographic + main argument) | **Counter-argument to cite fairly.** Spatial CV can be *pessimistic* when the aim is map accuracy within an area. We answer it by stating our aim: prediction in *new* regions, where held-out regions are the right test. |

## D. Closest recent work: position our novelty against these

| # | Reference | Status | What they did, and how we differ |
|---|---|---|---|
| D1 | Diptho, R., Ghosh, P., Chowdhury, S. (2026). Physically consistent and spatially conformalized machine learning for trustworthy flood susceptibility mapping of the 2024 Feni flash flood. *Discover Geoscience* 4(1), 390. doi:10.1007/s44288-026-00759-0 | [V] (abstract) | **Closest in spirit.** One event (Feni, Bangladesh, 2024). Random splitting inflates AUC by **0.06–0.09** vs spatial blocks. Unconstrained models are hydrologically implausible. Outputs are uncalibrated, so they add monotone constraints and spatial conformal prediction. *Difference:* one event and one region; we use 879 events on 6 continents and test coverage on *unseen continents*. |
| D2 | Han, S., Lee, W., Lee, S. (2026). Evaluating flood-susceptibility models under leakage-controlled spatial validation in Yeoju, Republic of Korea. *Geomat. Nat. Hazards Risk* 17(1), 2764487. doi:10.1080/19475705.2026.2764487 | [B] (abstract not available) | A search snippet reported AUC differences of 0.017–0.136 and changes in model ranking; **not verified**. Single county. |
| D3 | Hussain, S., Mehmood, M.S., Jiang, J., Qin, Y. [check name order] (2026). Uncertainty-aware flood susceptibility mapping using calibrated ensemble machine learning in the Indus River Basin, Pakistan. *Earth* 7(6), 175. doi:10.3390/earth7060175 | [V] (page read) | Isotonic-calibrated ensemble; 32 × 32 km spatial-block CV; AUC 0.878. Single basin, no geographic transfer test of calibration. |
| D4 | Yükseler, U., Dursun, Ö.F., Mohammadian, A. (2026). A similar-basin learning framework for flood susceptibility prediction using historical flood inventories. *Water* 18(23), 2986. doi:10.3390/w18232986 | [V] (abstract) | Türkiye: trains in Rize and transfers to other basins, AUC **0.77–0.89**; "performance gradient closely reflected the degree of hydro-climatic similarity". Supports our Europe/snowmelt finding at a regional scale. |
| D5 | Sharma, P., Sharma, S. (2026). Flood risk follows valleys, not grids: graph neural networks for flash flood susceptibility mapping in Himachal Pradesh with conformal uncertainty quantification. arXiv:2603.15681 | **[P]** | Leave-one-basin-out CV; conformal coverage 82.9% on a temporal hold-out, and only 45–59% in high-risk zones. Single state. Cite only if needed, marked as a preprint. |
| D6 | Ubaida, A., Haider, K.Z., Naqvi, S.A.A., Rehman, A., Aadil, F., Khalid, S. (2026). Integrating multi-source geospatial data and evaluating model architecture for deep learning-based flood inundation mapping. *Remote Sens.* 18(21), 3769. doi:10.3390/rs18213769 | [V] (page read; some table values came from a summary) | Sen1Floods11, 431 hand-labelled chips. The official chip-level IID split "may originate from the same flood events as training chips". On three held-out events, **IoU drops by 24–26 points for every model**. Input preparation explains ~95% of IoU variance and architecture ~1%. It did not test cross-region transfer (the Bolivia hold-out is unused). This is strong support for our "honest evaluation over architecture" framing. |

**Novelty statement these support.** Spatial leakage and miscalibration are now recognised in
single-region flood studies (D1–D5), and event hold-out losses are large even in deep learning (D6).
What is missing is a **global, multi-event test** of the following:
- how large the gap is across continents;
- how it depends on the number and diversity of training events;
- whether calibrated or conformal uncertainty survives *geographic* shift;
- what explains the regions where transfer fails.

Sen & Das (A1) find that only 6% of 200 studies use leave-region-out validation.

## E. Data and methods references (already confirmed, see references_verified.md)
Tellman 2021; Yamazaki 2019 (MERIT Hydro); Muñoz-Sabater 2021 (ERA5-Land); Bonafilia 2020
(Sen1Floods11); Angelopoulos & Bates 2023; Lundberg & Lee 2017; Stadler 2017. New this round:
- Lundberg, S.M. et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nat. Mach. Intell.* 2(1), 56–67. doi:10.1038/s42256-019-0138-9 [V bibliographic]. Use it for TreeExplainer.
- Sulla-Menashe, D., Gray, J.M., Abercrombie, S.P., Friedl, M.A. (2019). Hierarchical mapping of annual global land cover 2001 to present: the MODIS Collection 6 Land Cover product. *Remote Sens. Environ.* 222, 183–194. doi:10.1016/j.rse.2018.12.013 [V bibliographic]. Use it for MCD12Q1. Also cite the dataset DOI 10.5067/MODIS/MCD12Q1.061.

## Still for you to do
1. Read B1, B2, B3 and B6 and record the AUC and split each actually used.
2. Read D2 (Yeoju) on your institution's access before citing any number from it.
3. Gaps not yet covered: a source for "floods affect more people than any other hazard" (e.g. a
   UNDRR/CRED report), and one or two papers on MODIS under-detection of short or urban floods (for
   Section 4.2). Search these in Google Scholar with your library access.
