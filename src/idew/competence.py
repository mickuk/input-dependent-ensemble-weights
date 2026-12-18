"""Competence space z = (D, a, nu) as percentiles in [0, 1]^3 (plan 3.4)."""


def atypicality(X_ref, X, k, exclude_self):
    """nu(x): mean distance to the k nearest training points (excluding x itself on train)."""
    raise NotImplementedError


def to_percentiles(values_train, values):
    """Percentile of each value within the training values."""
    raise NotImplementedError


def competence_features(X_train, F_train, a_train, X, F, a, k):
    """z(x) = percentiles of (spread D(x), prediction level a(x), atypicality nu(x))."""
    raise NotImplementedError
