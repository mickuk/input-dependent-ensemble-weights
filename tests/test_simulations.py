"""Simulations reproduce the true gains computed in Appendix A of the plan."""
import numpy as np
import pytest

from idew.combine import fit_global_stacking, model_range
from idew.simulations import (
    G1_VAR_Y,
    g1_delta_ext_closed_form,
    g1_delta_rew_closed_form,
    generate_g1,
    generate_g2,
    true_gains,
)

N_LARGE = 400_000


def test_closed_form_values_from_plan():
    """Plan 4.2: Delta_rew is 1.0 and 3.6 R^2 points for h = 0.5 and 1; Delta_ext about 46."""
    assert g1_delta_rew_closed_form(0.0) == 0.0
    assert round(100 * g1_delta_rew_closed_form(0.5), 1) == 1.0
    assert round(100 * g1_delta_rew_closed_form(1.0), 1) == 3.6
    assert round(100 * g1_delta_ext_closed_form(1.0)) == 46


def test_g1_variance_of_y():
    _, y, _, _ = generate_g1(N_LARGE, 0, h=1.0, tau=0.0, seed=0)
    assert np.isclose(np.var(y), G1_VAR_Y, rtol=0.01)


@pytest.mark.parametrize("h", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("tau", [0.0, 1.0])
def test_g1_gains_match_closed_form(h, tau):
    """Best fixed weights (stacking on m) give the Delta_rew and Delta_ext of Appendix A."""
    _, _, F, m = generate_g1(N_LARGE, 0, h=h, tau=tau, seed=1)
    w_best = fit_global_stacking(F, m)  # minimizes mean (m - F w)^2: best fixed weights
    gains = true_gains(m, F, F @ w_best)
    assert np.isclose(gains["Delta_rew"] / G1_VAR_Y, g1_delta_rew_closed_form(h), atol=5e-4)
    assert np.isclose(gains["Delta_ext"] / G1_VAR_Y, g1_delta_ext_closed_form(tau), atol=5e-3)


def test_g1_experts_agree_where_u_is_one():
    """Where x2 > 0 the spread is zero, so local weights cannot gain anything there."""
    X, _, F, _ = generate_g1(1000, 0, h=1.0, tau=1.0, seed=2)
    _, _, D = model_range(F)
    assert np.allclose(D[X[:, 1] > 0], 0.0)
    assert np.all(D[X[:, 1] <= 0] > 0)


def test_true_gains_nonnegative_pointwise():
    _, _, F, m = generate_g1(5000, 0, h=1.0, tau=1.0, seed=3)
    gains = true_gains(m, F, F @ np.array([0.2, 0.3, 0.5]))
    assert np.all(gains["gamma"] >= -1e-12)


def test_g2_shapes_and_noise():
    X, y, m = generate_g2(N_LARGE, 20, h=1.0, seed=4)
    assert X.shape == (N_LARGE, 22)
    assert np.isclose(np.var(y - m), 0.25, rtol=0.02)
