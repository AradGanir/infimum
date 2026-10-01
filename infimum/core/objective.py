import numpy as np

from infimum.derivatives.finite import central_difference_approximation, central_diff_approximation_2nd_derivative


class Objective:
    def __init__(self, f, grad=None, hess=None):
        # Sets the internal function gradient and hessian formulations to the given,
        # with optional values for hess and grad in case analytical formulas are added
        self._f, self._grad, self._hess = f, grad, hess
        self.nfev, self.ngev, self.nhev = 0 ,0 ,0

    def f(self, x):
        self.nfev += 1
        return self._f(x)

    def grad(self, x):
        self.ngev += 1

        if self._grad is None:
            # TODO: implement a autograd engine
            return central_difference_approximation(self._f, x)

        g = np.asarray(self._grad(x), dtype=np.float64)
        if g.shape != x.shape:
            raise ValueError(f"grad returned shape {g.shape} != x.shape {x.shape}")
        if not all(np.isfinite(g)):
            raise ValueError(f"grad returned nan or infinity at x={x}")
        return self._grad(x)

    def hess(self, x):
        self.nhev += 1
        if self._hess is None:
            return central_diff_approximation_2nd_derivative(self._f, x)

        H = np.asarray(self._hess(x), dtype=np.float64)
        n = x.size
        if H.shape != (n, n):
            raise ValueError(f"hess returned shape {H.shape} != (n, n)")
        if not all(np.isfinite(H)):
            raise ValueError(f"hess returned nan or infinity at x={x}")
        return H



