# 4. Discussion (draft)

## 4.1 Over-optimism is a property of the training set, not only of the split

Our central hypothesis, that random-split scores overstate how a flood-extent model performs in a
new region, holds, but its size depends on the training data. Trained on all 879 events, XGBoost
loses 0.034 ROC-AUC between a random split and an unseen continent (0.940 → 0.906). Trained on 10
events, the loss is 0.100, and the internal score is *higher* (0.966). A typical single-region study
therefore combines the two conditions that produce the largest gap: few events and evaluation on
the same events. Its internal score is the least informative about transfer. Random-split accuracy
is also a poor guide to which configuration will transfer best: internal AUC fell as training
events were added, while transfer AUC rose (Section 3.4).

This has a simple practical consequence. A model intended for use outside its study area should be
reported with at least one geographic hold-out (unseen events *and* unseen regions), because the
two are not interchangeable. In our data, holding out events (0.931) was barely stricter than 1°
spatial blocking (0.932) and less strict than holding out countries (0.918). Events from the same
country, season and river system still share information. This agrees with the general argument for
blocked validation of structured data (Roberts et al., 2017) and with the large drops reported for
ecological mapping (Ploton et al., 2020). In our case the drop is moderate because the training
set is large and diverse.

Model choice interacts with this. Logistic regression was the lowest-scoring model but almost
insensitive to the validation scheme (0.863 → 0.850). Random forest had the highest random-split
score and fell the most. In the *Geographies* study of a single Charlotte watershed, logistic
regression outperformed XGBoost (Shrestha et al., 2025). Single-site rankings of this kind
depend on how the test data were split, and they should not be read as general rankings of
algorithms.

## 4.2 Where transfer fails, and why

The average result hides a clear failure mode. Europe is the hardest target from every
training continent, its gap with 320 training events remains 0.127, and its transfer AUC levels off near
0.82. Three independent lines of evidence point to the same explanation.
(i) *Process*: snowmelt/ice floods have the lowest per-event skill (median 0.857; 35% below 0.80),
skill declines with latitude and snowmelt, and SHAP shows that snowmelt replaces slope and HAND as
a leading driver for these events and is about 1.6× more important in Europe than globally.
(ii) *Covariate shift*: Europe has the largest share of samples outside the area of applicability
(19.8%; 14.2% with the stricter threshold), and performance is lower there.
(iii) *Data volume does not help*: adding events from other continents barely changes Europe's
gap, whereas it closes the gap for Africa, Asia and South America.

We read this as a domain limit rather than a sample-size limit. A model that has learned that floods
occupy low, flat, well-connected terrain after heavy rain transfers well wherever that is the
dominant mechanism, and that covers most GFD events. It does not transfer to regions where a
different process, here snowmelt and rain-on-snow in mid- and high-latitude catchments, controls
which parts of the landscape flood. Several of the weakest individual events (United Kingdom
2003, 2013, 2015; Spain 2014) are recorded as rain-driven, so cause labels alone do not explain
all European failures. Small, fragmented flood extents in densely engineered river corridors
are likely to be harder to map at 250 m [cite]. The negative correlation between event skill and
flooded fraction (ρ = −0.33) is consistent with this, but we did not test it directly.

The dissimilarity index is useful because it can be computed without labels. It flagged the
continents and samples where the model performed worse, under both thresholds we tested. We
recommend reporting it alongside any transferred flood map, so that users know which areas are
extrapolations.

**Independent labels.** On Sen1Floods11 hand labels from countries the model had never seen, ROC-AUC was
0.85, lower than within GFD (0.918 for unseen countries) but of the same order as the weakest GFD
continent. Part of this drop is a change of label definition (10 m single-date hand labels vs a
250 m MODIS maximum extent), so it is an upper bound on the true loss of skill, not an estimate of it.
The agreement analysis shows that GFD is a conservative label source. A model trained on it learns
where floods are *reliably observed from MODIS*, which favours large, open, flat floodplains. This is
one more reason to restrict claims to the kind of events the GFD represents.

## 4.3 Which predictors transfer

Hydrography transferred best: adding HAND, upstream area, TWI and distance to river to terrain gave
the largest gain on unseen continents (+0.051 AUC). Meteorological predictors (event and antecedent
rainfall, soil moisture, snowmelt) still improved transfer, but they widened the gap between random
and continent hold-out more than any other group. They partly describe the individual event, which
a model can exploit within an event but which does not generalise in the same way. Static,
physically based predictors of drainage position are the most portable information in this setting.
This matches the SHAP ranking, in which slope and HAND dominate on every continent
(rank agreement with the global model ρ ≥ 0.94).

## 4.4 Uncertainty under shift

Split-conformal prediction met its nominal coverage in distribution (0.899 for a 90% target), as
theory guarantees. On unseen continents it fell to 0.878 on average and 0.819 for Europe, and
under-coverage was concentrated in the flooded class (0.84–0.85). Recalibrating on source data
(Platt, isotonic) did not help, and continent-balanced training weights did not help either. The guarantee
depends on exchangeability (Angelopoulos & Bates, 2023), and geographic shift breaks it in the
regions where reliable uncertainty matters most. The loss was modest on average, so it is easy to
miss if only the mean is reported.

The remedy we found is cheap: 50 labelled pixels from the target region were enough to bring
coverage back to 0.90–0.94 on every continent. In practice, one manually checked flood scene from
the new region, or a short field campaign, can turn an uncalibrated transferred model into one with
honest uncertainty. With 25 labels the sets became over-conservative and the calibration noisy, so
this number should be treated as a minimum rather than a target.

## 4.5 Limitations

- **Labels.** The GFD maps 913 large, MODIS-observable events. Small, short, urban and cloud-covered
  floods are under-represented, so our results describe transfer among large observed floods,
  not all floods. MODIS 250 m pixels mix flooded and dry land, and residuals stay spatially
  autocorrelated within events (Moran's I significant in 99.7%), so part of the error is label or
  scale error rather than model error. Against independent Sen1Floods11 hand labels, GFD missed
  about half of the flooded cells but rarely marked dry land as flooded. GFD "non-flooded" samples
  therefore contain flooded land, and this label noise affects every score we report. The Sen1Floods11
  labels are themselves a single-date snapshot rather than a maximum extent, so part of the
  disagreement reflects timing, not error.
- **Sampling.** Balanced 50:50 sampling fixes prevalence. AUC is unaffected, but F1, MCC, Brier and
  conformal set sizes refer to this balanced setting and would differ at real flood prevalence.
  The quality filter (clear_perc ≥ 0.5) is nearly inactive in GFD footprints; a stricter threshold (0.8) left results unchanged.
- **Regions.** Multi-country events were assigned to their primary country, so country hold-out is
  approximate. Continents are coarse and unequal (Asia holds 44% of events). Spatial blocks give
  the geometric complement.
- **Predictors.** The Copernicus DEM is a surface model. ERA5-Land (~9 km) is coarse relative to the
  250 m labels. Land cover from the year before the event avoids temporal leakage but has its own
  classification error.
- **Models.** We used fixed hyperparameters and simple tabular models deliberately. Spatial deep
  learning might exploit the residual spatial structure, but it would need to be evaluated with the
  same geographic hold-outs before any gain is accepted.
- **Scope.** The models classify observed inundation within mapped event footprints. They are not
  susceptibility, hazard or forecast models, and transfer results should not be read as such.

# 5. Conclusions

1. Random-split evaluation overstated transfer to unseen continents by 0.034 ROC-AUC with 879
   training events, and by 0.100 with 10. The size of the optimism gap is itself a finding to
   report, and it depends on how many diverse events the model was trained on.
2. Holding out events is not a substitute for holding out regions; both should be reported.
3. Transfer failed systematically where a different flood process dominates (European and snowmelt
   floods). There, more training events from elsewhere did not help, and the area of applicability
   flagged the affected samples without needing labels.
4. Conformal coverage was not maintained under geographic shift, but about 50 local labels restored it.
5. Drainage-position predictors (HAND, upstream area, distance to river) carried the most
   transferable information. Event meteorology improved fit but increased optimism.

Practical guidance for transferring flood-extent models: train on many events from many regions,
validate on held-out regions, report the area of applicability, and recalibrate uncertainty with a
small set of local labels before use.
