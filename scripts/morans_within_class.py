"""Moran's I of event-held-out residuals computed WITHIN each class (review: the pooled-residual version is
inflated because flooded samples cluster in space and residual sign follows the class)."""

import glob
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd

from src.data.extraction import load_samples
from src.evaluation.spatial_stats import morans_i
from src.preprocessing.feature_engineering import ALL_FEATURES

events = pd.read_csv(REPO / "configs/study_events.csv")
df = (load_samples(REPO / "data/processed/global_v1").merge(events, left_on="event_id", right_on="id")
      .dropna(subset=ALL_FEATURES).reset_index(drop=True))
run = sorted(glob.glob(str(REPO / "experiments/*_m03_geographic")))[-1]
p = pd.read_parquet(Path(run) / "oof_predictions.parquet")
p = p[(p.model == "xgb") & (p.scheme == "event_5fold")].set_index("row").prob
df["resid"] = df.label - p.reindex(range(len(df))).to_numpy()
rows = []
for eid, g in df.groupby("event_id"):
    r = {"event_id": eid}
    for name, part in [("pooled", g), ("flooded", g[g.label == 1]), ("dry", g[g.label == 0])]:
        m = morans_i(part.lon.to_numpy(), part.lat.to_numpy(), part.resid.to_numpy(), k=8, n_perm=99)
        r[f"I_{name}"], r[f"p_{name}"] = m["morans_i"], m["p_value"]
    rows.append(r)
out = pd.DataFrame(rows)
out.to_csv(REPO / "outputs/tables/r_morans_within_class.csv", index=False)
summary = pd.DataFrame({k: {"median I": out[f"I_{k}"].median(), "share p<0.05": (out[f"p_{k}"] < 0.05).mean()}
                        for k in ["pooled", "flooded", "dry"]}).T.round(3)
summary.to_csv(REPO / "outputs/tables/r_morans_summary.csv")
print(summary)
