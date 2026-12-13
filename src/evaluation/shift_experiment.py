"""M04: does calibration / conformal coverage learned in training regions survive in a new region?

For each held-out region R (e.g. a continent):
  training-region events -> split BY EVENT into fit (70%) / calibration (15%) / in-distribution test (15%)
  model fitted on fit; Platt/isotonic + conformal threshold fitted on calibration
  evaluated on: in-distribution test (new events, same regions) and R (new region)
Few-shot variant: recalibrate with k labelled samples from R, evaluate on the rest of R.
"""

import numpy as np
import pandas as pd

from src.evaluation.metrics import score
from src.evaluation.uncertainty import Calibrator, conformal_threshold, prediction_sets, set_metrics
from src.models.baselines import make_model


def _event_split(events: np.ndarray, rng, fracs=(0.7, 0.15)):
    e = rng.permutation(events)
    a, b = int(len(e) * fracs[0]), int(len(e) * (fracs[0] + fracs[1]))
    return set(e[:a]), set(e[a:b]), set(e[b:])


def _evaluate(y, p_raw, calibrators, qhats, alpha):
    rows = []
    for cal_name, cal in calibrators.items():
        p = p_raw if cal is None else cal.transform(p_raw)
        sets = prediction_sets(p, qhats[cal_name])
        rows.append({"calibration": cal_name, **score(y, p), **set_metrics(sets, y), "alpha": alpha})
    return rows


def run_shift(df: pd.DataFrame, features, region_col: str = "continent", model: str = "xgb",
              alpha: float = 0.1, seed: int = 42, few_shot_k=(0, 25, 50, 100, 200), few_shot_reps: int = 10,
              sample_weight_col: str | None = None) -> pd.DataFrame:
    rows = []
    for region in sorted(df[region_col].unique()):
        rng = np.random.default_rng(seed)
        src, tgt = df[df[region_col] != region], df[df[region_col] == region]
        fit_ev, cal_ev, id_ev = _event_split(src["event_id"].unique(), rng)
        fit, cal, idt = (src[src.event_id.isin(s)] for s in (fit_ev, cal_ev, id_ev))

        m = make_model(model, seed)
        w = fit[sample_weight_col].to_numpy() if sample_weight_col else None
        m.fit(fit[features].to_numpy(), fit["label"].to_numpy(), sample_weight=w) if model != "lr" else \
            m.fit(fit[features].to_numpy(), fit["label"].to_numpy(), logisticregression__sample_weight=w)
        p_cal = m.predict_proba(cal[features].to_numpy())[:, 1]
        calibrators = {"none": None,
                       "platt": Calibrator("platt").fit(p_cal, cal["label"]),
                       "isotonic": Calibrator("isotonic").fit(p_cal, cal["label"])}
        qhats = {k: conformal_threshold(p_cal if c is None else c.transform(p_cal), cal["label"], alpha)
                 for k, c in calibrators.items()}

        base = {"region": region, "model": model, "weights": sample_weight_col or "none"}
        for split_name, part in (("in_distribution", idt), ("held_out_region", tgt)):
            p = m.predict_proba(part[features].to_numpy())[:, 1]
            for r in _evaluate(part["label"].to_numpy(), p, calibrators, qhats, alpha):
                rows.append({**base, "split": split_name, "k_target": 0, "rep": 0, **r})

        # few-shot: recalibrate with k labelled target samples, evaluate on the remaining target samples
        p_tgt, y_tgt = m.predict_proba(tgt[features].to_numpy())[:, 1], tgt["label"].to_numpy()
        for k in few_shot_k:
            if k == 0:
                continue
            for rep in range(few_shot_reps):
                idx = np.random.default_rng(seed + rep).permutation(len(tgt))
                c_idx, e_idx = idx[:k], idx[k:]
                if len(np.unique(y_tgt[c_idx])) < 2:
                    continue
                cal_k = Calibrator("platt").fit(p_tgt[c_idx], y_tgt[c_idx])
                q_k = conformal_threshold(cal_k.transform(p_tgt[c_idx]), y_tgt[c_idx], alpha)
                p_e = cal_k.transform(p_tgt[e_idx])
                rows.append({**base, "split": "held_out_region_fewshot", "k_target": k, "rep": rep,
                             "calibration": "platt_local", **score(y_tgt[e_idx], p_e),
                             **set_metrics(prediction_sets(p_e, q_k), y_tgt[e_idx]), "alpha": alpha})
    return pd.DataFrame(rows)
