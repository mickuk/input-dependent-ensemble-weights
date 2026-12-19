"""Exact QP on the simplex (plan 3.5).

    w_hat = argmin_{w in simplex} w^T Q w + lam ||w - w0||^2

Expanding the penalty, the objective is w^T H w - 2 b^T w + const with
H = Q + lam I and b = lam w0. With M <= 5 we go through all 2^M - 1 non-empty
supports S, solve the KKT equality system on S and keep the support where all
KKT conditions hold. The problem is convex, so any KKT point is optimal.

KKT conditions (mu: multiplier of sum(w) = 1):
    H_SS w_S - b_S = mu 1,   sum(w_S) = 1        (equalities on the support)
    w_S >= 0                                     (feasibility)
    (H w - b)_j >= mu  for j outside S           (no gain from adding model j)
"""
from itertools import combinations

import numpy as np


def penalized_terms(Q, w0, lam):
    """H = Q + lam I and b = lam w0, so that the objective is w^T H w - 2 b^T w + const."""
    M = Q.shape[0]
    if lam == 0:
        return Q, np.zeros(M)
    return Q + lam * np.eye(M), lam * w0


def solve_on_support(H, b, support):
    """Solve the KKT linear system restricted to `support` (weights sum to one).

    Returns (w, mu), with w of length M (zeros outside the support),
    or None if the system is singular.
    """
    S = list(support)
    k = len(S)
    # [ H_SS  -1 ] [w_S]   [b_S]
    # [ 1^T    0 ] [mu ] = [ 1 ]
    system = np.zeros((k + 1, k + 1))
    system[:k, :k] = H[np.ix_(S, S)]
    system[:k, k] = -1.0
    system[k, :k] = 1.0
    rhs = np.append(b[S], 1.0)
    try:
        solution = np.linalg.solve(system, rhs)
    except np.linalg.LinAlgError:
        return None
    w = np.zeros(H.shape[0])
    w[S] = solution[:k]
    return w, solution[k]


def kkt_holds(H, b, w, mu, tol=1e-9):
    """Check w >= 0 and the gradient condition for coordinates outside the support."""
    scale = max(1.0, float(np.abs(H).max()))
    if np.any(w < -tol):
        return False
    gradient = H @ w - b  # half of the true gradient
    outside = w <= tol
    return bool(np.all(gradient[outside] >= mu - tol * scale))


def objective(Q, w0, lam, w):
    """w^T Q w + lam ||w - w0||^2."""
    value = w @ Q @ w
    if lam > 0:
        value += lam * np.sum((w - w0) ** 2)
    return float(value)


def simplex_qp(Q, w0=None, lam=0.0):
    """Minimize w^T Q w + lam ||w - w0||^2 over the simplex by support enumeration.

    lam = inf returns w0 (global stacking, plan 4.1). Supports are tried from the
    largest to the smallest, because optimal weights usually use most of the models;
    the order changes only the speed, not the result.
    """
    Q = np.asarray(Q, dtype=float)
    M = Q.shape[0]
    if w0 is None:
        w0 = np.full(M, 1.0 / M)
    w0 = np.asarray(w0, dtype=float)
    if np.isinf(lam):
        return w0.copy()

    H, b = penalized_terms(Q, w0, lam)
    supports = [support for size in range(M, 0, -1) for support in combinations(range(M), size)]
    for support in supports:
        result = solve_on_support(H, b, support)
        if result is not None and kkt_holds(H, b, *result):
            return _clean(result[0])

    # rounding broke every KKT check: take the best feasible candidate instead
    candidates = []
    for support in supports:
        result = solve_on_support(H, b, support)
        if result is not None and np.all(result[0] >= -1e-9):
            candidates.append(result[0])
    return _clean(min(candidates, key=lambda w: objective(Q, w0, lam, w)))


def _clean(w):
    """Remove tiny negative rounding errors and renormalize to sum one."""
    w = np.clip(w, 0.0, None)
    return w / w.sum()
