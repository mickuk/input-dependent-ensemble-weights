"""Exact QP on the simplex (plan 3.5).

    w_hat = argmin_{w in simplex} w^T Q w + lam ||w - w0||^2

With M <= 5 we enumerate all 2^M - 1 non-empty supports, solve the KKT
equality system on each support and keep the one where all KKT conditions hold.
"""


def solve_on_support(Q, w0, lam, support):
    """Solve the KKT linear system restricted to `support` (weights sum to one).

    Returns (w, mu) or None if the system is singular.
    """
    raise NotImplementedError


def kkt_holds(Q, w0, lam, w, mu, tol=1e-10):
    """Check w >= 0 and the gradient condition for coordinates outside the support."""
    raise NotImplementedError


def simplex_qp(Q, w0=None, lam=0.0):
    """Minimize w^T Q w + lam ||w - w0||^2 over the simplex by support enumeration."""
    raise NotImplementedError
