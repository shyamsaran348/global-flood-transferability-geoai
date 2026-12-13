"""Robustness checks requested by the internal review (paper/manuscript/reviewer_critique.md).

Uses the out-of-fold XGBoost predictions of the main M03 run (no refitting):
  M1  slope <= 5 deg: GFD removes flooded pixels on slopes > 5 deg, so slope may encode the label rule.
  M2  hard negatives: dry samples restricted to low terrain (HAND <= 10 m), i.e. plausible floodplain.
  M4  event-bootstrap 95% CIs of pooled ROC-AUC per scheme and of paired differences between schemes.
  M6  Europe under leave-one-continent-out: by flood mechanism, event size and country.
Writes outputs/tables/r_*.csv.
"""

import glob
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data.extraction import load_samples
from src.preprocessing.feature_engineering import ALL_FEATURES

SEED, B, T = 42, 300, REPO / "outputs/tables"
SCHEMES = ["random", "block_1deg", "block_2.5deg", "block_5deg", "block_10deg", "event_5fold", "country_5fold",
           "leave_one_continent_out"]

events = pd.read_csv(REPO / "configs/study_events.csv")
df = (load_samples(REPO / "data/processed/global_v1").merge(events, left_on="event_id", right_on="id")
      .dropna(subset=ALL_FEATURES).reset_index(drop=True))
run = Path(sorted(glob.glob(str(REPO / "experiments/*_m03_geographic")))[-1])
assert json.load(open(run / "config.json")).get("n_samples", len(df)) == len(df), "row order mismatch"
oof = pd.read_parquet(run / "oof_predictions.parquet")
oof = oof[oof.model == "xgb"]
prob = {s: oof[oof.scheme == s].set_index("row").prob.reindex(range(len(df))).to_numpy() for s in SCHEMES}
y = df.label.to_numpy()


def auc(mask, s, w=None):
    return roc_auc_score(y[mask], prob[s][mask], sample_weight=None if w is None else w[mask])


# M1 + M2: restricted evaluation sets
everything = np.ones(len(df), bool)
subsets = {
    "all samples": everything,
    "slope <= 5 deg (both classes)": df.slope.to_numpy() <= 5,
    "hard negatives: dry only where HAND <= 10 m": (y == 1) | (df.hand.to_numpy() <= 10),
    "hard negatives + slope <= 5 deg": ((y == 1) | (df.hand.to_numpy() <= 10)) & (df.slope.to_numpy() <= 5),
}
rows = []
for name, m in subsets.items():
    r = {"evaluation set": name, "share of dry kept": round(((y == 0) & m).sum() / (y == 0).sum(), 3),
         "share of flooded kept": round(((y == 1) & m).sum() / (y == 1).sum(), 3)}
    r.update({s: round(auc(m, s), 3) for s in SCHEMES})
    r["gap random - continents"] = round(r["random"] - r["leave_one_continent_out"], 3)
    rows.append(r)
pd.DataFrame(rows).to_csv(T / "r_restricted_evaluation.csv", index=False)
print(pd.DataFrame(rows).set_index("evaluation set").T.to_string(), "\n")

# M4: event bootstrap (resample events with replacement; weights = number of times an event is drawn)
rng = np.random.default_rng(SEED)
ev_codes, ev_idx = np.unique(df.event_id.to_numpy(), return_inverse=True)
boot = {s: [] for s in SCHEMES}
for b in range(B):
    w = np.bincount(rng.integers(0, len(ev_codes), len(ev_codes)), minlength=len(ev_codes))[ev_idx].astype(float)
    m = w > 0
    for s in SCHEMES:
        boot[s].append(auc(m, s, w))
boot = pd.DataFrame(boot)
point = {s: auc(everything, s) for s in SCHEMES}
folds = pd.read_csv(run / "fold_metrics.csv")
folds = folds[folds.model == "xgb"].groupby("scheme").roc_auc.agg(["mean", "std", "count"])
ci = pd.DataFrame({"pooled ROC-AUC": point, "CI low": boot.quantile(0.025), "CI high": boot.quantile(0.975),
                   "fold mean": folds["mean"], "fold s.d.": folds["std"], "folds": folds["count"]}).loc[SCHEMES]
ci.round(3).to_csv(T / "r_bootstrap_ci.csv")
print(ci.round(3).to_string(), "\n")
pairs = [("random", "event_5fold"), ("random", "leave_one_continent_out"), ("event_5fold", "block_1deg"),
         ("event_5fold", "country_5fold"), ("country_5fold", "leave_one_continent_out"),
         ("block_1deg", "block_10deg")]
diff = pd.DataFrame([{"comparison": f"{a} - {b}", "difference": point[a] - point[b],
                      "CI low": (boot[a] - boot[b]).quantile(0.025), "CI high": (boot[a] - boot[b]).quantile(0.975),
                      "share of resamples > 0": ((boot[a] - boot[b]) > 0).mean()} for a, b in pairs]).round(4)
diff.to_csv(T / "r_bootstrap_differences.csv", index=False)
print(diff.to_string(), "\n")

# M6: Europe decomposition under leave-one-continent-out
eu = df.continent.to_numpy() == "Europe"
size = events.set_index("id").eval("n_flooded / (n_flooded + n_dry)")
df["flood_fraction"] = df.event_id.map(size)
terc = pd.qcut(df.loc[eu, "flood_fraction"], 3, labels=["small", "medium", "large"]).astype(str)
groups = {
    **{f"cause: {c}": eu & (df.cause_group.to_numpy() == c) for c in ["snowmelt/ice", "heavy/torrential rain"]},
    **{f"flooded fraction: {t}": eu & (df.index.isin(terc[terc == t].index)) for t in ["small", "medium", "large"]},
    "country: United Kingdom": eu & (df.primary_iso3.to_numpy() == "GBR"),
    "Europe without UK": eu & (df.primary_iso3.to_numpy() != "GBR"),
    "Europe, all": eu,
}
per_event = pd.read_csv(T / "m03_per_event_xgb.csv").set_index("event_id").roc_auc
er = []
for name, m in groups.items():
    evs = df.loc[m, "event_id"].unique()
    er.append({"group": name, "events": len(evs), "samples": int(m.sum()),
               "pooled ROC-AUC (unseen continent)": round(auc(m, "leave_one_continent_out"), 3),
               "median per-event ROC-AUC (unseen event)": round(per_event.reindex(evs).median(), 3)})
er = pd.DataFrame(er)
er.to_csv(T / "r_europe_decomposition.csv", index=False)
print(er.to_string())
