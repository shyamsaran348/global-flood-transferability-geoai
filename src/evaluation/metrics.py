"""Classification metrics used throughout the study."""

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             matthews_corrcoef, roc_auc_score)


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """Equal-width-bin ECE: weighted mean |observed frequency - mean predicted probability|."""
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    bins = np.minimum((y_prob * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.any():
            ece += in_bin.mean() * abs(y_true[in_bin].mean() - y_prob[in_bin].mean())
    return float(ece)


def score(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    single_class = len(np.unique(y_true)) < 2
    return {
        "roc_auc": np.nan if single_class else roc_auc_score(y_true, y_prob),
        "pr_auc": np.nan if single_class else average_precision_score(y_true, y_prob),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred) if not single_class else np.nan,
        "brier": brier_score_loss(y_true, y_prob),
        "ece": expected_calibration_error(y_true, y_prob),
        "n": len(y_true),
    }
