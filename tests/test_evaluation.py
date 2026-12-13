import numpy as np
import pandas as pd

from src.evaluation.metrics import expected_calibration_error, score
from src.evaluation.validation_schemes import group_kfold, leave_one_group_out, spatial_blocks


def _toy(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"label": rng.integers(0, 2, n), "event_id": rng.integers(0, 10, n),
                         "lon": rng.uniform(-180, 180, n), "lat": rng.uniform(-60, 60, n)})


def test_group_kfold_never_splits_a_group():
    df = _toy()
    seen = []
    for _, _, tr, te in group_kfold(df, "event_id", k=5):
        assert not set(df.event_id.iloc[tr]) & set(df.event_id.iloc[te])
        seen.extend(te)
    assert sorted(seen) == list(range(len(df)))


def test_leave_one_group_out_holds_out_exactly_one_group():
    df = _toy()
    for _, g, tr, te in leave_one_group_out(df, "event_id"):
        assert set(df.event_id.iloc[te]) == {g} and g not in set(df.event_id.iloc[tr])


def test_spatial_blocks_are_grid_cells():
    df = pd.DataFrame({"lon": [0.1, 4.9, 5.1, -0.1], "lat": [0.1, 0.1, 0.1, 0.1]})
    assert spatial_blocks(df, 5).tolist() == ["0_0", "0_0", "1_0", "-1_0"]


def test_metrics_perfect_and_calibration():
    y = np.array([0, 0, 1, 1])
    s = score(y, np.array([0.0, 0.0, 1.0, 1.0]))
    assert s["roc_auc"] == 1 and s["mcc"] == 1 and s["brier"] == 0 and s["ece"] == 0
    assert np.isclose(expected_calibration_error(y, np.full(4, 0.9)), 0.4)


def test_train_on_one_group_is_disjoint():
    from src.evaluation.validation_schemes import train_on_one_group
    df = _toy()
    folds = list(train_on_one_group(df, "event_id"))
    assert len(folds) == 10 * 9
    for _, _, tr, te in folds:
        assert df.event_id.iloc[tr].nunique() == 1 and not set(df.event_id.iloc[tr]) & set(df.event_id.iloc[te])


def test_morans_i_detects_spatial_structure():
    from src.evaluation.spatial_stats import morans_i
    rng = np.random.default_rng(0)
    lon, lat = rng.uniform(0, 10, 400), rng.uniform(0, 10, 400)
    smooth = morans_i(lon, lat, lon + rng.normal(0, 0.5, 400))
    noise = morans_i(lon, lat, rng.normal(size=400))
    assert smooth["morans_i"] > 0.5 and smooth["p_value"] < 0.01
    assert abs(noise["morans_i"]) < 0.1
