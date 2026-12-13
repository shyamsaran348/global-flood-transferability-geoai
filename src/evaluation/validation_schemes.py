"""Cross-validation schemes, from optimistic (random) to strict (region held out).

Every scheme yields (name, fold, train_idx, test_idx) so experiments can loop over them uniformly.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedKFold


def random_kfold(df: pd.DataFrame, k: int = 5, seed: int = 42):
    for i, (tr, te) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(df, df["label"])):
        yield "random", i, tr, te


def group_kfold(df: pd.DataFrame, group_col: str, k: int = 5, seed: int = 42, name: str | None = None):
    """GroupKFold with groups shuffled by seed (sklearn's GroupKFold is deterministic by size)."""
    groups = df[group_col].to_numpy()
    rng = np.random.default_rng(seed)
    uniq = rng.permutation(pd.unique(groups))
    fold_of = {g: i % k for i, g in enumerate(uniq)}
    folds = np.array([fold_of[g] for g in groups])
    for i in range(k):
        yield name or f"group_{group_col}", i, np.where(folds != i)[0], np.where(folds == i)[0]


def leave_one_group_out(df: pd.DataFrame, group_col: str, name: str | None = None):
    for tr, te in LeaveOneGroupOut().split(df, groups=df[group_col]):
        yield name or f"logo_{group_col}", df[group_col].iloc[te[0]], tr, te


def spatial_blocks(df: pd.DataFrame, block_deg: float = 5.0) -> pd.Series:
    """Assign each sample to a lon/lat grid block of `block_deg` degrees."""
    bx = np.floor(df["lon"] / block_deg).astype(int)
    by = np.floor(df["lat"] / block_deg).astype(int)
    return bx.astype(str) + "_" + by.astype(str)


def train_on_one_group(df: pd.DataFrame, group_col: str, name: str | None = None):
    """Train on a single group, test on every other group separately (transfer matrix)."""
    groups = pd.unique(df[group_col])
    for g_train in groups:
        tr = np.where(df[group_col] == g_train)[0]
        for g_test in groups:
            if g_test != g_train:
                yield name or f"swap_{group_col}", f"{g_train}->{g_test}", tr, np.where(df[group_col] == g_test)[0]
