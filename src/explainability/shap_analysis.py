"""Global vs regional SHAP attributions for tree models."""

import numpy as np
import pandas as pd
import shap


def shap_values(model, X: pd.DataFrame) -> pd.DataFrame:
    sv = shap.TreeExplainer(model).shap_values(X)
    sv = sv[1] if isinstance(sv, list) else sv
    return pd.DataFrame(sv, columns=X.columns, index=X.index)


def importance_by_group(sv: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Mean |SHAP| per feature (rows) for each group (columns), plus the global column."""
    imp = sv.abs().groupby(groups.to_numpy()).mean().T
    imp.insert(0, "global", sv.abs().mean())
    return imp


def rank_agreement(imp: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation of feature-importance rankings between groups."""
    return imp.rank(ascending=False).corr(method="spearman")


def group_importance(imp: pd.Series, feature_groups: dict) -> pd.Series:
    return pd.Series({g: imp[[f for f in fs if f in imp.index]].sum() for g, fs in feature_groups.items()})
