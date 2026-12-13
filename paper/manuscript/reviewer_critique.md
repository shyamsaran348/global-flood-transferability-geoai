# Internal peer review (mock referee report)

**Manuscript:** How Well Do Machine-Learning Flood Extent Models Transfer to Unseen Regions? A Global Assessment with 879 Flood Events
**Journal:** *Geographies* (MDPI), Article
**Reviewer stance:** a critical but fair referee in flood remote sensing and spatial ML
**Date:** 2026-12-13

The review checks the claims against the code and the saved results. Where I could test a criticism, the evidence is given. Each comment is followed by a **Response plan** with its status.

---

## Summary of the submission

The authors use 879 Global Flood Database events (2000–2018) and 17 predictors to train LR, RF and XGBoost classifiers of observed flood extent. Their main claims are:
- ROC-AUC declines from 0.940 (random split) to 0.906 (unseen continent).
- The internal-versus-transfer gap shrinks with more training events, except for Europe.
- Split-conformal coverage drops on unseen continents and is restored with about 50 local labels.
- Hydrography transfers best.
- A Sen1Floods11 check gives a ROC-AUC of 0.85.

## Overall assessment

The paper asks a useful question at a scale that single-region studies cannot reach. It is honest about scope (extent, not susceptibility), and the validation ladder and continent-swap design are clear. The training-diversity experiment and the Sen1Floods11 label comparison are its most original parts. Reproducibility is good.

However, several methodological points could change the size of the headline numbers or how they should be read:
- the GFD labelling algorithm;
- negative sampling within the event footprints;
- how the local recalibration samples are drawn;
- missing uncertainty estimates on the key differences.

The novelty statement also needs sharper positioning against 2025–2026 work.

**Recommendation: Major revision.** None of the issues is fatal. Most can be answered with analyses the existing pipeline can run.

---

## Major comments

**M1. The labels may encode a predictor (circularity).** The GFD algorithm applies a slope threshold. Every event in the inventory has `slope_threshold = 5`, which suggests flooded pixels on slopes above 5° were removed during mapping. Slope is the most important predictor (Figure 7a), so part of the skill may come from relearning the label rule rather than the flood process. The authors should state the GFD masking rules, quantify their effect, and report performance on terrain where the rule cannot act.
- *Evidence (checked):* 23.2% of dry samples and 4.9% of flooded samples have GLO-30 slope > 5°. Restricting evaluation to slope ≤ 5° (86% of samples) lowers pooled ROC-AUC by only 0.003–0.004 under every scheme: random 0.940 → 0.937; unseen events 0.931 → 0.927; unseen countries 0.921 → 0.917; unseen continents 0.913 → 0.909. The effect is small, but it must be in the paper.
- **Response plan:**
  - Add the slope ≤ 5° results as a robustness check (Section 3.6 and Table S4).
  - Describe the GFD masking in Section 2.1, citing Tellman et al. after reading its Methods. Quick to do.

**M2. Easy negatives from the footprint.** Non-flooded samples are drawn from anywhere in the GFD event image. Many lie far from any river or high above the floodplain, and these are trivially "dry". This inflates every ROC-AUC, under random and geographic validation alike. The paper's main quantities are *differences* between schemes, which are less affected, but the absolute values (0.90–0.94) will be compared with other studies.
- **Response plan:**
  - Add a "hard-negative" evaluation: dry samples within a buffer of the flooded area, or with HAND below a threshold such as 20 m.
  - Report whether the gaps between schemes stay the same.
  - State clearly that absolute AUCs depend on the negative-sampling domain.
  - Effort: moderate; it can use existing samples (HAND is already a predictor).

**M3. The few-shot recalibration result is probably optimistic.** In `src/evaluation/shift_experiment.py`, the k calibration pixels are drawn from the pooled target-continent samples, and coverage is evaluated on the remaining pixels *of the same events*. Calibration and test pixels therefore share events and are spatially autocorrelated, which is exactly the leakage the paper warns about. The claim that "50 local labels restore coverage" (abstract, Section 4.4) may not hold when the labels come from different events or places than the predictions.
- **Response plan:**
  - Redo the few-shot experiment with event-disjoint splits: calibrate on k pixels from a subset of target events and evaluate on the other target events.
  - Report both versions and adjust the abstract to whichever survives.
  - Effort: moderate (one function change and a rerun of notebook 06).

**M4. No uncertainty on the key differences.** Most of the paper's conclusions rest on differences of 0.01–0.03 ROC-AUC between schemes, for example unseen events 0.931 vs. 1° blocks 0.932, or countries 0.918. No confidence intervals or tests are given. Fold-to-fold variation and the varying fold composition could be of similar size.
- **Response plan:**
  - Report fold s.d. or block-bootstrap 95% CIs (resampling events) for Table 2, the continent ROC-AUCs and the coverage values.
  - Use a paired comparison over events for the scheme ladder.
  - Effort: small to moderate (fold metrics are saved).

**M5. Training diversity confounds number and diversity.** As the authors acknowledge, the number of source continents rises with N up to N = 80, so "how many events" and "how diverse" are not separated. The title of Section 3.3 implies a diversity effect. The Europe result is shown, but there is no design that holds N fixed while varying diversity.
- **Response plan:**
  - Add a fixed-N contrast, e.g. N = 40 events drawn from one continent vs. spread over all source continents.
  - Or rename the section to "How many training events are needed?" and soften the wording.
  - Effort: moderate (reuses `diversity_curve`).

**M6. The Europe explanation is correlational.** The paper says Europe fails because of a different flood process (snowmelt), and supports this with SHAP, latitude correlations and the AOA. But several of the worst events are rain-driven floods in the UK and Spain, and the authors also suggest small, fragmented extents and 250 m mixed pixels. Label quality alone (MODIS omission for small European rivers) could explain much of the result. SHAP describes the model, not the process.
- **Response plan:**
  - Add a simple decomposition: Europe performance for snowmelt vs. non-snowmelt events, and for events by flooded-area size.
  - Use the Sen1Floods11 Spain event as a label-quality check for Europe.
  - Soften "domain limit" to "consistent with" unless the decomposition supports it.
  - Effort: small.

**M7. The AOA weights use the held-out continent.** The importance weights come from a global XGBoost model trained on all continents, *including* the one later held out (notebook 07). This leaks target information into the dissimilarity index. The effect is probably minor, but the AOA is presented as a label-free diagnostic.
- **Response plan:** recompute the weights per held-out continent from a model trained without it. Effort: small.

**M8. Novelty needs sharper positioning.** Five related 2026 papers address leakage, calibration or conformal prediction in flood mapping (refs. 13, 15, 17 and 18 in the current numbering; ref. 14 is from 2024). The Introduction says these are single-region, which is true, but the paper should state precisely what is new:
- a global, multi-continent test;
- the dependence of the gap on training-set size;
- coverage under *geographic* shift;
- an independent label check.

It should also tone down claims such as "first", which are not currently made and should stay that way.
- **Response plan:** add a short "Contributions relative to prior work" paragraph at the end of Section 1. Effort: small.

---

## Minor comments

1. **Error found and corrected:** Section 3.3 said transfer AUC varies "between draws" with s.d. ≈ 0.04. That s.d. is across continents. The true between-draw s.d. is ≤ 0.013 (N = 10) and 0.002 (N = 320), similar for internal and transfer AUC. The text now says that the choice of target region matters more than the choice of training events. *Fixed in manuscript_src.md and results_draft.md.*
2. "Pooled" vs. "fold-mean" ROC-AUC: Table 2 gives fold means (unseen continents 0.906), while pooled predictions give 0.913. State which is used everywhere and keep it consistent.
3. "DFO" and "IGBP" are used without being defined. Define them at first use (MDPI rule).
4. The abstract's "50 local labels restored it" should say "re-estimating the calibration from 50 labelled pixels". Make it conditional on M3.
5. The first sentence of the Introduction has no citation. Add a UNDRR/CRED source.
6. Meteorological predictors include rainfall *during* the event. This is appropriate for extent mapping but would be leakage for forecasting. Say so explicitly in Section 2.2, so readers don't mistake the models for forecasting tools.
7. Section 2.5: say how continents with very unequal sizes were weighted in the leave-one-continent-out mean (unweighted mean of folds).
8. Figure 4b: n = 571 for heavy rain includes one event with an unclassified cause; it is mentioned in the Figure 1 caption but should also be in Figure 4.
9. Figure 6b: state in the caption that each point is the mean of 10 repeats, and show the spread.
10. Table 2: add the number of folds or groups per scheme, and fold s.d. (see M4).
11. Conformal method: marginal LAC sets under-cover the flooded class (0.84–0.85). Mention class-conditional (Mondrian) conformal prediction as a direct remedy; it is a one-line change, so consider reporting it.
12. Reference list (34 entries): adequate, but thin on flood remote sensing (MODIS flood mapping, label error) and on transfer learning or domain adaptation. Add 5–10 relevant references.
13. The AI-use statement is thorough. Some editors scrutinise such statements, so make sure the authors' own contributions (design, decisions, interpretation) are equally explicit in the Author Contributions.
14. Data availability: give a fixed release or DOI (e.g. Zenodo) rather than only a GitHub URL.

---

## Response plan by priority

| Priority | Item | Type | Effort |
|---|---|---|---|
| 1 | M3 event-disjoint few-shot recalibration | new run | ~1 h compute |
| 2 | M1 slope ≤ 5° robustness (result already computed) + GFD masking text | text + table | small |
| 3 | M4 confidence intervals (event bootstrap) | new analysis | small–moderate |
| 4 | M2 hard-negative evaluation | new analysis | moderate |
| 5 | M7 AOA weights without the target continent | rerun | small |
| 6 | M6 Europe decomposition | new analysis | small |
| 7 | M5 fixed-N diversity contrast, or rename the section | run or text | moderate |
| 8 | M8 contributions paragraph + minor comments 2–14 | text | small |

Doing items 1–7 before submission would pre-empt the most likely referee objections.

---

## Status after revision (2026-12-13)

| Item | Outcome |
|---|---|
| M1 slope rule | Done. Slope ≤ 5° lowers ROC-AUC by 0.003–0.004 under every scheme (Table S6). The source of the 5° rule is still **[AUTHOR TO VERIFY]** in Tellman et al.'s Methods. |
| M2 easy negatives | Done. With negatives restricted to HAND ≤ 10 m, ROC-AUC drops by ~0.02 and the scheme order is unchanged; the random-vs-continent gap is 0.027 → 0.034 (Table S6). |
| M3 few-shot leakage | **Confirmed and changed the claim.** With event-disjoint labels, 5 events restore mean coverage (0.902 at k = 50) but 1 event makes it worse (0.867). The pixel design overstated recovery (0.918). Abstract, 3.4, 4.4, Conclusions and Figure 6 rewritten. |
| M4 uncertainty | Done. Event-bootstrap CIs and paired differences (Table S4). All ladder steps are clear except unseen events vs 1° blocks (−0.001, CI −0.003–0.000). |
| M5 number vs diversity | Done. At fixed N = 40, spreading events over continents beats single sources for every target (+0.011 mean; Table S7). |
| M6 Europe | Done. Failures concentrate in UK events (0.636), large lowland floods (0.726) and snowmelt (0.792). "Domain limit" softened to "consistent with" (Table S5). |
| M7 AOA leakage | Done. Weights come from a model without the target; Europe outside the AOA is 16.5% (was 19.8%) and the conclusions are unchanged. |
| M8 novelty | Done. A contributions paragraph was added to the Introduction. |
| Minor 1 (variability) | Fixed earlier. |
| Minor 2 (pooled vs fold mean) | Stated in 2.5; pooled values are used for the CIs. |
| Minor 3 (DFO, IGBP) | Defined. |
| Minor 4 (abstract) | Rewritten. |
| Minor 6 (event rainfall) | Stated in 2.2. |
| Minor 7 (unweighted mean) | Stated. |
| Minor 8 (Figure 4 caption) | Fixed. |
| Minor 9 (Figure 6) | Redrawn with ranges. |
| Minor 11 (Mondrian) | Added (Table S8). It balances the classes (flooded 0.854 → 0.874) but not overall coverage. |
| Minor 5, 12 (references) | Open. Needs the author's reading. |
| Minor 14 (Zenodo DOI) | Open. Do at submission. |

### Additional flaws found in the second technical audit
1. **Moran's I on pooled residuals is inflated by design.** Residual sign follows the class, and flooded samples cluster in space. Recomputed within each class: median I is 0.30 (flooded) and 0.24 (dry), significant in 98.5% and 97.6% of events. The conclusion holds, and the text and Methods are updated.
2. **Land cover is not before the event for 2000–2001 events.** MCD12Q1 starts in 2001, so 19 events (2.2%) use land cover from the event year or later. Disclosed in Limitations.
3. **Unverified citation.** The 5° slope rule had been attributed to Tellman et al. without reading the paper. It is now attributed to the GFD metadata and flagged for verification.
4. **Notebook 07 could silently overwrite the leak-free AOA table.** Its cell now calls `scripts/aoa_threshold_sensitivity.py`.
5. Checked and found correct: ECE, the conformal quantile (finite-sample "higher"), Moran's I formula (row-standardised kNN), seeded group folds, and event-disjoint calibration/test splits in M04.
