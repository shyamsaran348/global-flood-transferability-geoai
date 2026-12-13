"""AOA threshold sensitivity: Q3 + 1.5 IQR (main) vs the 0.95 quantile of training DI."""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd

from src.data.extraction import load_samples
from src.evaluation import validation_schemes as vs
from src.evaluation.metrics import score
from src.explainability.regional_analysis import AreaOfApplicability
from src.models.baselines import make_model
from src.preprocessing.feature_engineering import ALL_FEATURES

SEED = 42
events = pd.read_csv(REPO / "configs/study_events.csv")
df = (load_samples(REPO / "data/processed/global_v1").merge(events, left_on="event_id", right_on="id")
      .dropna(subset=ALL_FEATURES).reset_index(drop=True))
imp = pd.read_csv(REPO / "outputs/tables/m05_shap_by_continent.csv", index_col=0)
weights = imp["global"].reindex(ALL_FEATURES) / imp["global"].sum()

rows = []
for cont in sorted(df.continent.unique()):
    tr, te = df[df.continent != cont], df[df.continent == cont]
    fold_id = np.empty(len(tr), int)
    for _, f, _, idx in vs.group_kfold(tr, "event_id", 5, SEED):
        fold_id[idx] = f
    aoa = AreaOfApplicability(weights, seed=SEED).fit(tr[ALL_FEATURES], fold_id)
    prob = make_model("xgb", SEED).fit(tr[ALL_FEATURES], tr["label"]).predict_proba(te[ALL_FEATURES])[:, 1]
    di = aoa.dissimilarity(te[ALL_FEATURES])
    for name, thr in [("iqr", aoa.threshold), ("q95", np.quantile(aoa.train_di, 0.95))]:
        inside = di <= thr
        for flag in (True, False):
            m = inside == flag
            rows.append({"continent": cont, "threshold": name, "di_threshold": thr, "inside_aoa": flag,
                         "share": m.mean(), **score(te["label"].to_numpy()[m], prob[m])})
out = pd.DataFrame(rows).round(3)
out.to_csv(REPO / "outputs/tables/m05_aoa_threshold_sensitivity.csv", index=False)
print(out[["continent", "threshold", "di_threshold", "inside_aoa", "share", "roc_auc", "n"]].to_string())
