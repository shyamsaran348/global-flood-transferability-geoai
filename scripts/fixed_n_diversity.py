"""Fixed-N diversity contrast (review comment M5): 40 training events from one continent vs spread over all."""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import pandas as pd

from src.data.extraction import load_samples
from src.evaluation.run_cv import save_run
from src.evaluation.training_diversity import fixed_n_contrast
from src.preprocessing.feature_engineering import ALL_FEATURES

SEED, N = 42, 40
events = pd.read_csv(REPO / "configs/study_events.csv")
df = (load_samples(REPO / "data/processed/global_v1").merge(events, left_on="event_id", right_on="id")
      .dropna(subset=ALL_FEATURES).reset_index(drop=True))
res = fixed_n_contrast(df, ALL_FEATURES, n=N, reps=5, seed=SEED)
save_run("m03_fixed_n_diversity", {"seed": SEED, "n": N, "reps": 5, "model": "xgb"}, res)
res["kind"] = res.design.where(res.design == "spread over all sources", "single source continent")
summary = res.groupby(["target", "kind"]).transfer_auc.mean().unstack().round(3)
summary["spread - single"] = (summary["spread over all sources"] - summary["single source continent"]).round(3)
summary.loc["mean"] = summary.mean().round(3)
summary.to_csv(REPO / "outputs/tables/m03_fixed_n_diversity.csv")
print(summary.to_string())
print(res.groupby(["target", "design"]).transfer_auc.mean().unstack().round(3).to_string())
