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


def fixed_n_contrast(df: pd.DataFrame, features, n: int = 40, reps: int = 5, region_col: str = "continent",
                     model: str = "xgb", seed: int = 42) -> pd.DataFrame:
    """Hold the number of training events fixed and vary their geographic spread.

    For each held-out region: N events drawn (a) from a single source region (each source in turn) or
    (b) evenly from all source regions. Separates "how many events" from "how diverse".
    """
    rows = []
    for target in sorted(df[region_col].unique()):
        src, tgt = df[df[region_col] != target], df[df[region_col] == target]
        X_tgt, y_tgt = tgt[features].to_numpy(), tgt["label"].to_numpy()
        by_region = {r: g["event_id"].unique() for r, g in src.groupby(region_col)}
        designs = {f"single: {r}": [(r, n)] for r, ev in by_region.items() if len(ev) >= n}
        per = n // len(by_region)
        designs["spread over all sources"] = [(r, per + (i < n - per * len(by_region))) for i, r in enumerate(by_region)]
        for design, draws in designs.items():
            for rep in range(reps):
                rng = np.random.default_rng(seed + 1000 * rep + n)
                chosen = np.concatenate([rng.choice(by_region[r], k, replace=False) for r, k in draws])
                tr = src[src["event_id"].isin(chosen)]
                m = make_model(model, seed).fit(tr[features].to_numpy(), tr["label"].to_numpy())
                rows.append({"target": target, "design": design, "rep": rep, "n_events": len(chosen),
                             "transfer_auc": roc_auc_score(y_tgt, m.predict_proba(X_tgt)[:, 1])})
    return pd.DataFrame(rows)
