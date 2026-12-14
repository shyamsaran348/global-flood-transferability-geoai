"""SHAP from models that never saw the target continent (external review, Critical 4). For each continent K,
XGBoost is fitted on the other five continents and explained on 4000 samples of K (and on 4000 source
samples for reference). Compared with the descriptive all-events model of notebook 07
(outputs/tables/m05_shap_by_continent.csv). Writes outputs/tables/r_shap_source_only.csv.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import pandas as pd
from scipy.stats import spearmanr

from src.data.extraction import load_samples
from src.explainability.shap_analysis import shap_values
from src.models.baselines import make_model
from src.preprocessing.feature_engineering import ALL_FEATURES

SEED, N, T = 42, 4000, REPO / "outputs/tables"
events = pd.read_csv(REPO / "configs/study_events.csv")
df = (load_samples(REPO / "data/processed/global_v1").merge(events, left_on="event_id", right_on="id")
      .dropna(subset=ALL_FEATURES).reset_index(drop=True))
desc = pd.read_csv(T / "m05_shap_by_continent.csv", index_col=0)

cols = {}
for k in sorted(df.continent.unique()):
    src, tgt = df[df.continent != k], df[df.continent == k]
    m = make_model("xgb", SEED).fit(src[ALL_FEATURES], src["label"])
    cols[(k, "target")] = shap_values(m, tgt.sample(N, random_state=SEED)[ALL_FEATURES]).abs().mean()
    cols[(k, "source")] = shap_values(m, src.sample(N, random_state=SEED)[ALL_FEATURES]).abs().mean()
    print(k, "done", flush=True)

imp = pd.DataFrame(cols).round(4)
imp.columns = [f"{k} ({w})" for k, w in imp.columns]
imp.to_csv(T / "r_shap_source_only.csv")
for k in sorted(df.continent.unique()):
    rho = spearmanr(imp[f"{k} (target)"], desc.loc[imp.index, k]).statistic
    top = imp[f"{k} (target)"].sort_values(ascending=False).index[:5].tolist()
    snow = imp.loc["snowmelt_30d", f"{k} (target)"] / imp.loc["snowmelt_30d", f"{k} (source)"] if "snowmelt_30d" in imp.index else float("nan")
    print(f"{k:14s} rank agreement with all-events model rho={rho:.2f}; top5 {top}; snowmelt target/source {snow:.2f}")
