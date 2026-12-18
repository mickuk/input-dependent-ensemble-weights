"""Numerical checks of the lemma, the corollary and the gain identity (plan 1.2, 3.2)."""
import pytest


@pytest.mark.skip(reason="TODO")
def test_clip_is_best_convex_combination():
    """For random f and m, no simplex weights beat clip(m; f_min, f_max)."""


@pytest.mark.skip(reason="TODO")
def test_spread_bound():
    """0 <= gamma(x) <= D (D + 2 dist(m, range)) (Corollary 1)."""


@pytest.mark.skip(reason="TODO")
def test_gain_identity():
    """G_rew + G_ext = L(a) - L(g_hat)."""
