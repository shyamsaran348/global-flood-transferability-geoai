"""Spatial autocorrelation of residuals (Moran's I with k-nearest-neighbour weights)."""

import numpy as np
from sklearn.neighbors import BallTree


def morans_i(lon, lat, values, k: int = 8, n_perm: int = 199, seed: int = 42) -> dict:
    """Global Moran's I, row-standardised kNN weights on great-circle distance, permutation p-value."""
    coords = np.radians(np.column_stack([lat, lon]))
    z = np.asarray(values, float) - np.mean(values)
    n = len(z)
    if n <= k or np.allclose(z, 0):
        return {"morans_i": np.nan, "p_value": np.nan, "n": n}
    _, nbrs = BallTree(coords, metric="haversine").query(coords, k=k + 1)
    nbrs = nbrs[:, 1:]  # drop self

    def stat(v):
        return (v * v[nbrs].mean(axis=1)).sum() / (v ** 2).sum()

    i_obs = stat(z)
    rng = np.random.default_rng(seed)
    perm = np.array([stat(rng.permutation(z)) for _ in range(n_perm)])
    p = (np.sum(np.abs(perm - perm.mean()) >= abs(i_obs - perm.mean())) + 1) / (n_perm + 1)
    return {"morans_i": float(i_obs), "p_value": float(p), "expected_i": -1 / (n - 1), "n": n}
