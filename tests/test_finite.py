import numpy as np
import pytest

from infimum.derivatives.finite import grad_central, grad_forward, hess_from_f, hess_from_grad
from infimum.problems.analytic import Rosenbrock

rb = Rosenbrock()

POINTS = [[-0.9, 2.0], [-1.2, 1.0], [0.0, 0.0], [1.0, 1.0], [3.0, -3.0]]


@pytest.mark.parametrize("x", POINTS)
def test_grad_central_matches_analytic(x):
    x = np.array(x)
    np.testing.assert_allclose(grad_central(rb.value, x), rb.grad(x), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("x", POINTS)
def test_grad_forward_matches_analytic(x):
    x = np.array(x)
    np.testing.assert_allclose(grad_forward(rb.value, x), rb.grad(x), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("x", POINTS)
def test_hess_from_f_matches_analytic(x):
    x = np.array(x)
    np.testing.assert_allclose(hess_from_f(rb.value, x), rb.hess(x), rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("x", POINTS)
def test_hess_from_grad_matches_analytic(x):
    x = np.array(x)
    np.testing.assert_allclose(hess_from_grad(rb.grad, x), rb.hess(x), rtol=1e-6, atol=1e-6)


def test_hess_from_grad_is_symmetric():
    H = hess_from_grad(rb.grad, np.array([-0.9, 2.0]))
    np.testing.assert_array_equal(H, H.T)
