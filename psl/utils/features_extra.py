"""Extra features (25): 10 fingertip distances, 5 tip-to-wrist distances, 10 joint angles."""
from itertools import combinations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

TIPS = [4, 8, 12, 16, 20]
TRIPLETS = [(5, 6, 7), (6, 7, 8), (9, 10, 11), (10, 11, 12), (13, 14, 15), (14, 15, 16),
            (17, 18, 19), (18, 19, 20), (1, 2, 3), (2, 3, 4)]


def extra_features(X):
    """Vectorised: N x 63 -> N x 25."""
    P = np.asarray(X, dtype=float).reshape(len(X), 21, 3)
    cols = [np.linalg.norm(P[:, a] - P[:, b], axis=1) for a, b in combinations(TIPS, 2)]
    cols += [np.linalg.norm(P[:, t] - P[:, 0], axis=1) for t in TIPS]
    for a, b, c in TRIPLETS:
        v1, v2 = P[:, a] - P[:, b], P[:, c] - P[:, b]
        cos = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
        cols.append(np.arccos(np.clip(cos, -1.0, 1.0)))
    return np.column_stack(cols)


class ExtraFeatures(BaseEstimator, TransformerMixin):
    """sklearn transformer. only_extra=False -> 63 base + 25 extra; True -> 25 extra only."""

    def __init__(self, only_extra=False):
        self.only_extra = only_extra

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        extra = extra_features(X)
        return extra if self.only_extra else np.hstack([X, extra])
