"""Why does transfer fail? Dissimilarity index / area of applicability (Meyer & Pebesma 2021).

DI = distance (importance-weighted, standardised feature space) from a point to its nearest
training point, divided by the mean nearest-neighbour distance within the training data.
The AOA threshold is the outlier-robust maximum (Q3 + 1.5 IQR) of training DIs computed across
cross-validation folds, so a training point is never compared with its own fold. `threshold="q95"`
uses the 0.95 quantile instead (the best performer in Meyer & Pebesma's simulations).
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


class AreaOfApplicability:
    def __init__(self, weights: pd.Series, max_train: int = 50000, seed: int = 42, threshold: str = "iqr"):
        self.weights, self.max_train, self.seed, self.threshold_method = weights, max_train, seed, threshold

    def _scale(self, X: pd.DataFrame) -> np.ndarray:
        return ((X[self.weights.index] - self.mu) / self.sd).to_numpy() * self.weights.to_numpy()

    def fit(self, X: pd.DataFrame, folds: np.ndarray):
        rng = np.random.default_rng(self.seed)
        keep = rng.permutation(len(X))[: self.max_train]
        X, folds = X.iloc[keep], np.asarray(folds)[keep]
        self.mu, self.sd = X[self.weights.index].mean(), X[self.weights.index].std().replace(0, 1)
        Z = self._scale(X)
        self.nn = NearestNeighbors(n_neighbors=2).fit(Z)
        self.mean_nn_dist = self.nn.kneighbors(Z)[0][:, 1].mean()
        cv_d = np.empty(len(Z))
        for f in np.unique(folds):
            inside = folds == f
            cv_d[inside] = NearestNeighbors(n_neighbors=1).fit(Z[~inside]).kneighbors(Z[inside])[0][:, 0]
        self.train_di = cv_d / self.mean_nn_dist
        q1, q3 = np.percentile(self.train_di, [25, 75])
        self.threshold = (np.quantile(self.train_di, 0.95) if self.threshold_method == "q95"
                          else q3 + 1.5 * (q3 - q1))
        return self

    def dissimilarity(self, X: pd.DataFrame) -> np.ndarray:
        return self.nn.kneighbors(self._scale(X), n_neighbors=1)[0][:, 0] / self.mean_nn_dist

    def inside(self, X: pd.DataFrame) -> np.ndarray:
        return self.dissimilarity(X) <= self.threshold
