"""Baseline classifiers. Kept deliberately simple (see CLAUDE.md: no 'new model beats old')."""

from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def make_model(name: str, seed: int = 42):
    if name == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_samples=0.5,
                                      n_jobs=-1, random_state=seed)
    if name == "xgb":
        return XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=seed,
                             eval_metric="logloss")
    if name == "catboost":
        return CatBoostClassifier(iterations=600, depth=6, learning_rate=0.05, random_seed=seed, verbose=0)
    raise ValueError(f"unknown model {name!r}")
