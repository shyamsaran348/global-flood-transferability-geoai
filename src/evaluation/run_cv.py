"""Run models over validation schemes and log results to experiments/<run_name>/."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.evaluation.metrics import score
from src.models.baselines import make_model

REPO_ROOT = Path(__file__).resolve().parents[2]


def run(df: pd.DataFrame, features: list[str], models: list[str], schemes, seed: int = 42):
    """`schemes` is an iterable of (scheme, fold, train_idx, test_idx). Returns fold metrics and OOF predictions."""
    rows, preds = [], []
    X, y = df[features].to_numpy(), df["label"].to_numpy()
    for scheme, fold, tr, te in schemes:
        for m in models:
            model = make_model(m, seed).fit(X[tr], y[tr])
            p = model.predict_proba(X[te])[:, 1]
            rows.append({"scheme": scheme, "fold": fold, "model": m, **score(y[te], p)})
            preds.append(pd.DataFrame({"row": te, "scheme": scheme, "fold": fold, "model": m, "prob": p}))
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def save_run(name: str, config: dict, results: pd.DataFrame, preds: pd.DataFrame | None = None) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = REPO_ROOT / "experiments" / f"{stamp}_{name}"
    out.mkdir(parents=True)
    json.dump(config, open(out / "config.json", "w"), indent=2, default=str)
    results.to_csv(out / "fold_metrics.csv", index=False)  # fold is an int or a group name
    if preds is not None:
        preds.astype({"fold": str}).to_parquet(out / "oof_predictions.parquet", index=False)
    return out


def summarise(results: pd.DataFrame, metrics=("roc_auc", "pr_auc", "f1", "mcc", "brier", "ece")) -> pd.DataFrame:
    g = results.groupby(["scheme", "model"])[list(metrics)]
    return g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)


def load_latest(name: str, n_samples: int | None = None):
    """Most recent saved run called `name` (optionally with matching n_samples), or None."""
    for d in sorted((REPO_ROOT / "experiments").glob(f"*_{name}"), reverse=True):
        cfg = json.load(open(d / "config.json"))
        if n_samples is None or cfg.get("n_samples") == n_samples:
            preds = pd.read_parquet(d / "oof_predictions.parquet") if (d / "oof_predictions.parquet").exists() else None
            return pd.read_csv(d / "fold_metrics.csv"), preds, d
    return None
