"""Permuting the outer test labels changes no fitted object (plan 3.7)."""
import pytest


@pytest.mark.skip(reason="TODO")
def test_test_labels_do_not_affect_fit():
    """Same w0, g_hat, gate decision and local weights after permuting y_test."""
