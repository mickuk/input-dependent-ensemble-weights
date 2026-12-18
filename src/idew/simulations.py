"""Simulation generators G1 and G2 with true gains (plan 4.2, Appendix A)."""


def g1_true_m(X):
    """m(x) = sin(pi x1) + x2."""
    raise NotImplementedError


def g1_experts(X, h, tau, delta):
    """Three experts with prescribed errors: f_j = m + (1-u) b_j + tau u.

    s = sign(x1), u = 1{x2 > 0}, b1 = delta(1 + h s), b2 = -delta(1 - h s), b3 = 1.5 delta.
    Returns F of shape (n, 3).
    """
    raise NotImplementedError


def generate_g1(n, d_noise, h, tau, seed):
    """x ~ U[-1,1]^(2+d_noise), y = m(x) + N(0, 0.5^2). Returns X, y, F, m."""
    raise NotImplementedError


def g2_true_m(X, h):
    """m(x) = x1 + x2 + h 1{x1 > 0} 3 sin(2 x1) x2."""
    raise NotImplementedError


def generate_g2(n, d_noise, h, seed):
    """x ~ N(0, I_(2+d_noise)), y = m(x) + N(0, 0.5^2). Returns X, y, m.

    Base models are fitted on these data as on real data (base_models.py).
    """
    raise NotImplementedError


def true_gains(y_var, m, F, a):
    """True Delta_rew = R(a) - R(c) and Delta_ext = R(c) - R(m) on test points.

    Uses c = clip(m; f_min, f_max) (plan 1.2) and the fitted a; also returns the
    pointwise gain gamma(x) = (m - a)^2 - (m - c)^2.
    """
    raise NotImplementedError


def g1_delta_rew_closed_form(h, delta):
    """Closed form of Delta_rew for the best fixed weights, in R^2 points (Appendix A)."""
    raise NotImplementedError
