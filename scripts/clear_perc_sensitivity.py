"""Quality-filter sensitivity: re-extract a random subset of events with clear_perc >= 0.8
(main analysis: >= 0.5) and compare event-held-out performance on the same events.

Usage: python scripts/clear_perc_sensitivity.py extract   # Earth Engine, resumable
       python scripts/clear_perc_sensitivity.py compare
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd

from src.data.extraction import extract_events, load_samples
from src.evaluation import validation_schemes as vs
from src.evaluation.run_cv import run, save_run
from src.preprocessing.feature_engineering import ALL_FEATURES, all_features

SEED, N_EVENTS, STRICT = 42, 150, 0.8
OUT = REPO / "data/processed/clear08_subset"
events = pd.read_csv(REPO / "configs/study_events.csv")
subset = np.random.default_rng(SEED).choice(events["id"].to_numpy(), N_EVENTS, replace=False)

if sys.argv[1] == "extract":
    from src.data.earth_engine import init_ee
    init_ee()
    extract_events(subset, all_features, OUT, n_per_class=300, seed=SEED, min_clear_frac=STRICT, workers=6)
    print(len(list(OUT.glob("event_*.parquet"))), "events extracted")
else:
    results = []
    for name, path in [("clear>=0.5", REPO / "data/processed/global_v1"), (f"clear>={STRICT}", OUT)]:
        d = load_samples(path)
        d = d[d.event_id.isin(load_samples(OUT).event_id.unique())]  # events present in both
        d = d.merge(events, left_on="event_id", right_on="id").dropna(subset=ALL_FEATURES).reset_index(drop=True)
        schemes = list(vs.random_kfold(d, 5, SEED)) + list(vs.group_kfold(d, "event_id", 5, SEED))
        res, _ = run(d, ALL_FEATURES, ["xgb"], schemes, SEED)
        results.append(res.assign(filter=name, n_events=d.event_id.nunique(), n_samples=len(d)))
    res = pd.concat(results)
    save_run("clear_perc_sensitivity", {"seed": SEED, "n_events": N_EVENTS, "strict": STRICT}, res)
    out = res.groupby(["filter", "scheme"])[["roc_auc", "pr_auc", "mcc", "ece", "n_events", "n_samples"]].mean().round(3)
    out.to_csv(REPO / "outputs/tables/s_clear_perc_sensitivity.csv")
    print(out)
