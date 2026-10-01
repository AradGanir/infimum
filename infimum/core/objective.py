import numpy as np

from infimum.derivatives.finite import grad_central, hess_from_f


class Objective:
    def __init__(self, f, grad=None, hess=None):
        # Sets the internal function gradient and hessian formulations to the given,
        # with optional values for hess and grad in case analytical formulas are added
        self._f, self._grad, self._hess = f, grad, hess
        self.nfev, self.ngev, self.nhev = 0 ,0 ,0

    def f(self, x):
        self.nfev += 1
        return float(self._f(x))

    def grad(self, x):
        self.ngev += 1

        if self._grad is None:
            # TODO: implement a autograd engine
            g = grad_central(self._f, x)
        else:
            g = np.asarray(self._grad(x), dtype=np.float64)

        if g.shape != x.shape:
            raise ValueError(f"grad returned shape {g.shape} != x.shape {x.shape}")
        if not all(np.isfinite(g)):
            raise ValueError(f"grad returned nan or infinity at x={x}")
        return g

    def hess(self, x):
        self.nhev += 1
        if self._hess is None:
            H = hess_from_f(self._f, x)
        else:
            H = np.asarray(self._hess(x), dtype=np.float64)

        n = x.size
        if H.shape != (n, n):
            raise ValueError(f"hess returned shape {H.shape} != (n, n)")
        if not np.all(np.isfinite(H)):
            raise ValueError(f"hess returned nan or infinity at x={x}")
        return H

    def reset_counts(self):
        self.nfev = 0
        self.ngev = 0
        self.nhev = 0