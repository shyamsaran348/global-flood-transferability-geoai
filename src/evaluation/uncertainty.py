"""Calibration and split-conformal prediction under geographic shift (Milestone 04).

Split conformal is implemented directly (LAC score = 1 - p(true class)) so the procedure is
transparent in the methods section. Its marginal coverage guarantee assumes the calibration and
test data are exchangeable; held-out continents break that assumption, so coverage there is an
empirical question, not a guarantee.
"""

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class Calibrator:
    """Post-hoc probability calibration: 'platt' (logistic on logit) or 'isotonic'."""

    def __init__(self, method: str = "platt"):
        self.method = method

    def fit(self, p, y):
        p = np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
        if self.method == "platt":
            self.model = LogisticRegression().fit(np.log(p / (1 - p))[:, None], y)
        else:
            self.model = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y)
        return self

    def transform(self, p):
        p = np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
        if self.method == "platt":
            return self.model.predict_proba(np.log(p / (1 - p))[:, None])[:, 1]
        return self.model.predict(p)


def conformal_threshold(p_cal, y_cal, alpha: float = 0.1) -> float:
    """Quantile of LAC nonconformity scores giving 1-alpha marginal coverage (finite-sample corrected)."""
    p_cal, y_cal = np.asarray(p_cal), np.asarray(y_cal)
    scores = 1 - np.where(y_cal == 1, p_cal, 1 - p_cal)
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def prediction_sets(p, qhat: float) -> np.ndarray:
    """Boolean array (n, 2): whether class 0 / class 1 is in each prediction set."""
    p = np.asarray(p)
    return np.column_stack([1 - (1 - p) <= qhat, 1 - p <= qhat])


def set_metrics(sets: np.ndarray, y) -> dict:
    y = np.asarray(y)
    size = sets.sum(axis=1)
    return {
        "coverage": float(sets[np.arange(len(y)), y].mean()),
        "mean_set_size": float(size.mean()),
        "frac_empty": float((size == 0).mean()),
        "frac_ambiguous": float((size == 2).mean()),
        "coverage_flooded": float(sets[y == 1, 1].mean()) if (y == 1).any() else np.nan,
        "coverage_dry": float(sets[y == 0, 0].mean()) if (y == 0).any() else np.nan,
    }
