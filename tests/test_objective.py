import numpy as np
import pytest

from infimum.core.objective import Objective
from infimum.functions.rosenbrock import rosenbrock

X = np.array([-0.9, 2.0])

# analytic reference; its bound methods serve as plain f / grad / hess callables
rb = rosenbrock()


def test_counters_increment_per_call():
    obj = rosenbrock()
    obj.f(X)
    obj.f(X)
    obj.grad(X)
    obj.hess(X)
    assert (obj.nfev, obj.ngev, obj.nhev) == (2, 1, 1)


def test_reset_counts():
    obj = rosenbrock()
    obj.f(X)
    obj.grad(X)
    obj.hess(X)
    obj.reset_counts()
    assert (obj.nfev, obj.ngev, obj.nhev) == (0, 0, 0)


def test_f_returns_python_float():
    obj = Objective(lambda x: np.array(x @ x))
    assert type(obj.f(X)) is float


def test_grad_falls_back_to_finite_differences():
    obj = Objective(rb.f)
    np.testing.assert_allclose(obj.grad(X), rb.grad(X), rtol=1e-6)


def test_hess_falls_back_to_finite_differences():
    obj = Objective(rb.f)
    np.testing.assert_allclose(obj.hess(X), rb.hess(X), rtol=1e-4)


def test_grad_wrong_shape_raises():
    obj = Objective(rb.f, grad=lambda x: np.zeros(3))
    with pytest.raises(ValueError):
        obj.grad(X)


def test_grad_nan_raises():
    obj = Objective(rb.f, grad=lambda x: np.array([np.nan, 0.0]))
    with pytest.raises(ValueError):
        obj.grad(X)


def test_hess_wrong_shape_raises():
    obj = Objective(rb.f, rb.grad, hess=lambda x: np.zeros((2, 3)))
    with pytest.raises(ValueError):
        obj.hess(X)


def test_hess_inf_raises():
    obj = Objective(rb.f, rb.grad, hess=lambda x: np.array([[np.inf, 0.0], [0.0, 1.0]]))
    with pytest.raises(ValueError):
        obj.hess(X)
