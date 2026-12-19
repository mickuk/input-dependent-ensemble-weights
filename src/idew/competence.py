"""Competence space z = (D, a, nu) as percentiles in [0, 1]^3 (plan 3.4).

Three descriptors of a point that do not need its label:
  D(x)  spread of the base-model predictions (Corollary 1 bounds the gain by it),
  a(x)  prediction level of global stacking,
  nu(x) atypicality: mean distance to the 10 nearest training points.
Each is replaced by its percentile among the training points, so z has the same
scale on every dataset.
"""
import numpy as np
from sklearn.neighbors import NearestNeighbors

from idew.combine import model_range
from idew.config import NU_NEIGHBORS


def atypicality(X_ref, X, k, exclude_self):
    """nu(x): mean distance to the k nearest points of X_ref.

    For the training points themselves (exclude_self=True) the point is skipped.
    """
    n_neighbors = k + 1 if exclude_self else k
    distances, _ = NearestNeighbors(n_neighbors=n_neighbors).fit(X_ref).kneighbors(X)
    if exclude_self:
        distances = distances[:, 1:]
    return distances.mean(axis=1)


def to_percentiles(values_train, values):
    """Share of the training values that are <= each value (a number in [0, 1])."""
    return np.searchsorted(np.sort(values_train), values, side="right") / len(values_train)


def competence_space(X_train, F_train, a_train, X_test, F_test, a_test, k=NU_NEIGHBORS):
    """z for the training points (OOF predictions) and for the test points; both (n, 3)."""
    _, _, D_train = model_range(F_train)
    _, _, D_test = model_range(F_test)
    raw_train = np.column_stack([D_train, a_train, atypicality(X_train, X_train, k, True)])
    raw_test = np.column_stack([D_test, a_test, atypicality(X_train, X_test, k, False)])
    Z_train = np.column_stack([to_percentiles(raw_train[:, j], raw_train[:, j])
                               for j in range(3)])
    Z_test = np.column_stack([to_percentiles(raw_train[:, j], raw_test[:, j])
                              for j in range(3)])
    return Z_train, Z_test
