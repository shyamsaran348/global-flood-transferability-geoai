"""How many (and how diverse) training events does a model need before it transfers?

For each held-out continent and training-set size N, draw N events at random from the other
continents (several repeats). Report:
  internal_auc  - random pixel 80/20 split inside the N training events (what a typical study reports)
  transfer_auc  - the same model on the held-out continent
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.models.baselines import make_model


def diversity_curve(df: pd.DataFrame, features, sizes=(10, 20, 40, 80, 160, 320), reps=5,
                    region_col: str = "continent", model: str = "xgb", seed: int = 42) -> pd.DataFrame:
    rows = []
    for region in sorted(df[region_col].unique()):
        src, tgt = df[df[region_col] != region], df[df[region_col] == region]
        src_events = src["event_id"].unique()
        X_tgt, y_tgt = tgt[features].to_numpy(), tgt["label"].to_numpy()
        for n in sizes:
            if n > len(src_events):
                continue
            for rep in range(reps):
                rng = np.random.default_rng(seed + 1000 * rep + n)
                chosen = rng.choice(src_events, n, replace=False)
                tr = src[src["event_id"].isin(chosen)]
                Xa, Xb, ya, yb = train_test_split(tr[features].to_numpy(), tr["label"].to_numpy(), test_size=0.2,
                                                  stratify=tr["label"], random_state=seed + rep)
                internal = roc_auc_score(yb, make_model(model, seed).fit(Xa, ya).predict_proba(Xb)[:, 1])
                m = make_model(model, seed).fit(tr[features].to_numpy(), tr["label"].to_numpy())
                rows.append({"region": region, "n_events": n, "rep": rep,
                             "n_continents_in_train": tr[region_col].nunique(),
                             "internal_auc": internal,
                             "transfer_auc": roc_auc_score(y_tgt, m.predict_proba(X_tgt)[:, 1])})
    out = pd.DataFrame(rows)
    out["gap"] = out["internal_auc"] - out["transfer_auc"]
    return out
