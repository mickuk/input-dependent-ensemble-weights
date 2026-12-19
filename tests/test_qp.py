"""simplex_qp vs cvxpy on random problems (plan 3.7)."""
import cvxpy as cp
import numpy as np
import pytest

from idew.combine import fit_global_stacking
from idew.qp import kkt_holds, objective, penalized_terms, simplex_qp, solve_on_support


def random_problem(seed, n=60, M=5, collinear=False):
    """Q = E^T E / n from random error vectors; optionally two identical models."""
    rng = np.random.default_rng(seed)
    E = rng.normal(size=(n, M)) + rng.normal(size=M)  # shifted: models have biases
    if collinear:
        E[:, 1] = E[:, 0]
    w0 = rng.dirichlet(np.ones(M))
    return E, E.T @ E / n, w0


def cvxpy_solution(E, w0, lam):
    n, M = E.shape
    w = cp.Variable(M)
    loss = cp.sum_squares(E @ w) / n + lam * cp.sum_squares(w - w0)
    problem = cp.Problem(cp.Minimize(loss), [w >= 0, cp.sum(w) == 1])
    problem.solve()
    return w.value, problem.value


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("lam", [0.0, 0.01, 0.1, 1.0])
def test_qp_matches_cvxpy(seed, lam):
    """Same optimal value as cvxpy; weights equal when the optimum is unique."""
    E, Q, w0 = random_problem(seed)
    w = simplex_qp(Q, w0, lam)
    w_ref, value_ref = cvxpy_solution(E, w0, lam)
    assert np.all(w >= 0) and np.isclose(w.sum(), 1.0)
    assert objective(Q, w0, lam, w) <= value_ref + 1e-7
    np.testing.assert_allclose(w, w_ref, atol=1e-4)


@pytest.mark.parametrize("seed", range(10))
def test_qp_collinear_models(seed):
    """Two identical models make Q singular; the optimal value must still match cvxpy."""
    E, Q, w0 = random_problem(seed, collinear=True)
    w = simplex_qp(Q, w0, 0.0)
    _, value_ref = cvxpy_solution(E, w0, 0.0)
    assert np.all(w >= 0) and np.isclose(w.sum(), 1.0)
    assert objective(Q, w0, 0.0, w) <= value_ref + 1e-7


def test_lambda_inf_gives_w0():
    _, Q, w0 = random_problem(0)
    np.testing.assert_array_equal(simplex_qp(Q, w0, np.inf), w0)


def test_large_lambda_approaches_w0():
    _, Q, w0 = random_problem(1)
    np.testing.assert_allclose(simplex_qp(Q, w0, 1e8), w0, atol=1e-6)


def test_kkt_on_returned_solution():
    _, Q, w0 = random_problem(2)
    w = simplex_qp(Q, w0, 0.1)
    H, b = penalized_terms(Q, w0, 0.1)
    support = np.flatnonzero(w > 1e-12)
    w_s, mu = solve_on_support(H, b, support)
    np.testing.assert_allclose(w, w_s, atol=1e-12)
    assert kkt_holds(H, b, w, mu)


@pytest.mark.parametrize("seed", range(10))
def test_sparse_optimum(seed):
    """Models with a large common bias get zero weight; the QP must still match cvxpy."""
    E, _, w0 = random_problem(seed)
    E[:, 2:] += 3.0  # models 2-4 are much worse
    Q = E.T @ E / len(E)
    w = simplex_qp(Q, w0, 0.01)
    w_ref, value_ref = cvxpy_solution(E, w0, 0.01)
    assert objective(Q, w0, 0.01, w) <= value_ref + 1e-7
    np.testing.assert_allclose(w, w_ref, atol=1e-4)


def test_global_stacking_recovers_true_weights():
    """If y is exactly a convex combination of the models, stacking finds those weights."""
    rng = np.random.default_rng(3)
    F = rng.normal(size=(500, 4))
    w_true = np.array([0.5, 0.3, 0.2, 0.0])
    w0 = fit_global_stacking(F, F @ w_true)
    np.testing.assert_allclose(w0, w_true, atol=1e-8)
