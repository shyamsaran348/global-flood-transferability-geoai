# 1. Introduction (draft)

> Only references confirmed in `references_verified.md` are cited by name. [cite] marks a claim that
> still needs a source; do not fill these from memory.

Floods are among the most widespread natural hazards [cite UNDRR/CRED report]. Satellite observations
of 913 large flood events show 255–290 million people directly affected between 2000 and 2018. The
population living in observed flood areas grew by 58–86 million from 2000 to 2015, a 20–24%
increase in the share of the global population exposed (Tellman et al., 2021). Machine-learning (ML) models trained on mapped flood extents and
terrain, hydrological and climatic predictors are now widely used to map where floods occur, and
they routinely report very high accuracy. A systematic review of 200 flood
susceptibility studies found mean reported ROC-AUC of 0.92 for ensemble ML and 0.93 for deep
learning (Sen & Das, 2026). Most such studies train and test within a single catchment, city or
country (e.g. Tehrany et al., 2014; Khosravi et al., 2018; Bui et al., 2019; Abedi et al., 2022;
Shrestha et al., 2025). In the same review, 73% evaluated on random train–test splits or random
k-fold cross-validation, and only 6% held out whole regions (Sen & Das, 2026).

Random splits are optimistic for spatial data. Neighbouring pixels share terrain, rainfall and
mapping errors, so a random test set is close to a copy of the training set (Roberts et al., 2017).
Flood studies that compared the two have found that random splits inflate AUC by 0.06–0.09 within one
event (Diptho et al., 2026), and that a model with test AUC 0.970 fell to as low as 0.737 beyond its
training region (Kurugama et al., 2024). Event-level hold-outs reduce deep-learning flood maps on
Sen1Floods11 by 24–26 IoU points (Ubaida et al., 2026). In ecology, spatial validation reduced the apparent skill of large-scale biomass models from
explaining more than half the variance to almost none (Ploton et al., 2020). Flood mapping has the
same structure, and more: pixels of one flood event also share a single storm, a single satellite
acquisition and a single mapping procedure. A model can therefore appear accurate because it has
learned the event, not the flood process. The practical question for anyone who wants to use a
model where floods have not yet been mapped is different: **how well does a model trained on
floods elsewhere predict in a region it has never seen, can its uncertainty be trusted there, and
why does it fail where it fails?**

Three gaps stand in the way of answering this. First, the necessary data, a large set of
mapped flood events spanning many climates and continents, has only recently become available.
The Global Flood Database (GFD; Tellman et al., 2021) maps 913 large flood events between 2000 and
2018 from MODIS imagery, making it possible to hold out events, countries and whole continents. Existing
transfer tests stay within one country or a few basins (Kurugama et al., 2024; Yükseler et al., 2026).
Second, uncertainty is rarely reported. Nearly half of reviewed flood susceptibility studies give no
uncertainty-quantified output, and only 6% report calibration metrics (Sen & Das, 2026). Recent
studies that calibrate (Hussain et al., 2026) or add conformal prediction (Diptho et al., 2026) do so
within a single region. Conformal prediction offers finite-sample coverage guarantees, but only when
calibration and test data are exchangeable (Angelopoulos & Bates, 2023), an assumption that a new
region violates by construction. Whether coverage survives geographic shift is an empirical
question. Third, explanations are usually reported for a single model fitted to one study area. SHAP
has become the dominant explanation method in this literature (Sen & Das, 2026) [verify the 42%
figure in the review's Section 9 before quoting it]. Such explanations do not
show whether a model fails in a new region because the flood process is different there or because
the region's conditions lie outside the training data. The area-of-applicability concept (Meyer &
Pebesma, 2021) offers a way to tell these two causes apart.

This study addresses these gaps with the GFD and simple, widely used models (logistic regression,
random forest and XGBoost). The contribution is not a new classifier; it is a measured account of
geographic transferability for observed flood extent. Specifically, we:

1. compare validation schemes of increasing geographic strictness, from random pixel splits through
   spatial blocks and event and country hold-outs to leave-one-continent-out and continent swaps;
2. quantify how the gap between internal and transfer performance depends on the number and
   diversity of training events;
3. test whether calibration and split-conformal coverage hold on unseen continents, and how many
   local labels restore them;
4. explain regional success and failure with feature-group ablations, regional SHAP and the area of
   applicability.

We treat GFD labels as observed flood extent. Our models are cross-event inundation classifiers, not
susceptibility, hazard or forecasting models, and our conclusions are limited to the large,
satellite-observed events that the GFD represents.
