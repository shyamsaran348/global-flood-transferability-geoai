"""Strict geographic hold-outs (external review, Critical 2): many GFD events span several countries, and the
main design assigns each event to its DFO primary country. Here every training event whose GFD country list
(`cc`) touches a test country (country 5-fold) or a country of the test continent (leave-one-continent-out)
is removed from training. Test sets are unchanged, so the results compare directly with the main run.
Writes outputs/tables/r_strict_holdout.csv.
"""

import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import country_converter as coco
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data.extraction import load_samples
from src.evaluation import validation_schemes as vs
from src.models.baselines import make_model
from src.preprocessing.feature_engineering import ALL_FEATURES

logging.disable(logging.WARNING)
SEED = 42

events = pd.read_csv(REPO / "configs/study_events.csv")
inv = pd.read_csv(REPO / "data/raw/gfd_inventory.csv")[["id", "cc"]]
ev_cc = {i: {c.strip() for c in str(s).replace(";", ",").split(",") if c.strip()} for i, s in zip(inv.id, inv.cc)}
all_cc = sorted(set().union(*ev_cc.values()))
cont_of = dict(zip(all_cc, coco.CountryConverter().convert(all_cc, to="continent_7", not_found=None)))

df = (load_samples(REPO / "data/processed/global_v1").merge(events, left_on="event_id", right_on="id")
      .dropna(subset=ALL_FEATURES).reset_index(drop=True))
y = df.label.to_numpy()


def folds():
    for _, i, tr, te in vs.group_kfold(df, "primary_iso3", 5, SEED, name="country_5fold"):
        test_cc = set(df.primary_iso3.iloc[te])
        yield "country_5fold", f"fold {i}", tr, te, lambda e, t=test_cc: bool(ev_cc.get(e, set()) & t)
    for _, k, tr, te in vs.leave_one_group_out(df, "continent", name="leave_one_continent_out"):
        yield "leave_one_continent_out", k, tr, te, lambda e, k=k: any(cont_of.get(c) == k for c in ev_cc.get(e, ()))


rows, oof = [], {}
for scheme, fold, tr, te, touches in folds():
    tr_events = pd.unique(df.event_id.iloc[tr])
    drop = {e for e in tr_events if touches(e)}
    tr_strict = tr[~df.event_id.iloc[tr].isin(drop).to_numpy()]
    for design, idx in [("primary country", tr), ("strict", tr_strict)]:
        p = make_model("xgb", SEED).fit(df[ALL_FEATURES].iloc[idx], y[idx]).predict_proba(df[ALL_FEATURES].iloc[te])[:, 1]
        oof.setdefault((scheme, design), np.full(len(df), np.nan))[te] = p
        rows.append({"scheme": scheme, "fold": fold, "design": design, "train_events": len(tr_events) - (len(drop) if design == "strict" else 0),
                     "events_removed": len(drop) if design == "strict" else 0, "roc_auc": roc_auc_score(y[te], p)})
    print(scheme, fold, "removed", len(drop), "events", flush=True)

res = pd.DataFrame(rows)
pooled = pd.DataFrame([{"scheme": s, "fold": "pooled", "design": d, "roc_auc": roc_auc_score(y[~np.isnan(p)], p[~np.isnan(p)])}
                       for (s, d), p in oof.items()])
out = pd.concat([res, pooled], ignore_index=True)
out["roc_auc"] = out.roc_auc.round(3)
out.to_csv(REPO / "outputs/tables/r_strict_holdout.csv", index=False)
print(out.pivot_table(index=["scheme", "fold"], columns="design", values="roc_auc"))
