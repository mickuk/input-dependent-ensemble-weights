"""k-NN-QP (plan 3.5) and the competence space z (plan 3.4)."""
import numpy as np

from idew.combine import fit_global_stacking
from idew.competence import atypicality, competence_space, to_percentiles
from idew.local_weights import (
    error_vectors,
    fit_predict_knn_qp,
    knn_neighbours,
    knn_qp_weights,
    lambda_scale,
    local_Q,
)


def two_regions(n=600, seed=0):
    """Model 0 is exact for x < 0, model 1 for x > 0; model 2 is a compromise."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, size=(n, 1))
    y = np.sin(3 * x[:, 0]) + rng.normal(0, 0.1, size=n)
    bias = np.where(x[:, 0] < 0, 1.0, -1.0)
    F = np.column_stack([y + (x[:, 0] > 0) * bias, y + (x[:, 0] < 0) * bias, y + 0.5 * bias])
    return x, F, y


def test_local_Q_with_equal_weights_is_the_mean():
    E = np.random.default_rng(1).normal(size=(50, 4))
    alpha = np.full(50, 1 / 50)
    np.testing.assert_allclose(local_Q(E, alpha), E.T @ E / 50)
    assert np.isclose(lambda_scale(E), np.mean(np.diag(E.T @ E / 50)))


def test_whole_training_set_as_neighbourhood_gives_global_stacking():
    """With k = n and lambda = 0, Q_hat(x) is the global Q, so the weights equal w0."""
    x, F, y = two_regions()
    E = error_vectors(F, y)
    w0 = fit_global_stacking(F, y)
    neighbours = knn_neighbours(x, x[:5], k=len(x))
    W = knn_qp_weights(E, neighbours, w0, lam=0.0)
    np.testing.assert_allclose(W, np.tile(w0, (5, 1)), atol=1e-8)


def test_infinite_lambda_gives_global_stacking():
    x, F, y = two_regions()
    w0 = fit_global_stacking(F, y)
    W = knn_qp_weights(error_vectors(F, y), knn_neighbours(x, x[:5], 20), w0, np.inf)
    np.testing.assert_array_equal(W, np.tile(w0, (5, 1)))


def test_knn_qp_finds_the_locally_exact_model():
    """Planted structure: local weights pick model 0 left of zero and model 1 right of it."""
    x, F, y = two_regions()
    x_test = np.array([[-0.7], [-0.4], [0.4], [0.7]])
    x_all, F_all, y_all = two_regions(n=1000, seed=1)
    nearest = np.abs(x_all - x_test.T).argmin(axis=0)  # test points with known predictions
    prediction, W, (_, lam) = fit_predict_knn_qp(x, F, y, x_test, F_all[nearest], seed=0)
    assert np.isfinite(lam)                            # tuning keeps locality switched on
    assert np.all(W[:2, 0] > 0.9) and np.all(W[2:, 1] > 0.9)
    assert np.mean((prediction - y_all[nearest]) ** 2) < 0.05


def test_competence_space_is_in_unit_cube():
    rng = np.random.default_rng(2)
    X_train, X_test = rng.normal(size=(300, 3)), rng.normal(size=(50, 3))
    F_train, F_test = rng.normal(size=(300, 5)), rng.normal(size=(50, 5))
    Z_train, Z_test = competence_space(X_train, F_train, F_train.mean(axis=1),
                                       X_test, F_test, F_test.mean(axis=1))
    assert Z_train.shape == (300, 3) and Z_test.shape == (50, 3)
    assert Z_train.min() > 0 and Z_train.max() == 1 and 0 <= Z_test.min() and Z_test.max() <= 1


def test_percentiles_and_atypicality():
    np.testing.assert_allclose(to_percentiles(np.arange(10.0), [-1, 0, 4.5, 9, 20]),
                               [0, 0.1, 0.5, 1, 1])
    X = np.array([[0.0], [1.0], [3.0]])
    np.testing.assert_allclose(atypicality(X, X, k=1, exclude_self=True), [1, 1, 2])
