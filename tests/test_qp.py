"""simplex_qp vs cvxpy on random problems (plan 3.7)."""
import pytest


@pytest.mark.skip(reason="TODO")
def test_qp_matches_cvxpy():
    """Random PSD Q, random w0 and lambda: same weights and objective as cvxpy."""


@pytest.mark.skip(reason="TODO")
def test_lambda_inf_gives_w0():
    """Very large lambda returns the global weights w0."""
