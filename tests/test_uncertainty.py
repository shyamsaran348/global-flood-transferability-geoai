import numpy as np

from src.evaluation.uncertainty import Calibrator, conformal_threshold, prediction_sets, set_metrics


def test_conformal_covers_exchangeable_data():
    rng = np.random.default_rng(0)
    n = 20000
    y = rng.integers(0, 2, n)
    p = np.clip(0.5 + (y - 0.5) * rng.uniform(0, 0.8, n) + rng.normal(0, 0.15, n), 0.01, 0.99)
    q = conformal_threshold(p[:10000], y[:10000], alpha=0.1)
    m = set_metrics(prediction_sets(p[10000:], q), y[10000:])
    assert 0.88 <= m["coverage"] <= 0.92


def test_platt_fixes_overconfidence():
    rng = np.random.default_rng(1)
    true_p = rng.uniform(0.2, 0.8, 50000)
    y = (rng.uniform(size=50000) < true_p).astype(int)
    overconfident = 1 / (1 + np.exp(-3 * np.log(true_p / (1 - true_p))))
    fixed = Calibrator("platt").fit(overconfident, y).transform(overconfident)
    assert np.abs(fixed - true_p).mean() < 0.02 < np.abs(overconfident - true_p).mean()


def test_mondrian_covers_each_class():
    import numpy as np
    from src.evaluation.uncertainty import conformal_threshold_mondrian, prediction_sets, set_metrics
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 4000)
    p = np.clip(0.35 * y + rng.uniform(0, 0.65, 4000), 0, 1)  # flooded class is harder
    q = conformal_threshold_mondrian(p[:2000], y[:2000], 0.1)
    m = set_metrics(prediction_sets(p[2000:], q), y[2000:])
    assert m["coverage_flooded"] >= 0.87 and m["coverage_dry"] >= 0.87
