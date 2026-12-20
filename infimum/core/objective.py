import numpy as np

from infimum.derivatives.finite import grad_central, hess_from_f, hess_from_grad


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

    def check_derivatives(self, x, tol=1e-5):
        x = np.asarray(x, dtype=np.float64)
        grad_err = hess_err = None

        if self._grad is not None:
            g = np.asarray(self._grad(x), dtype=np.float64)
            g_fd = grad_central(self._f, x)
            grad_err = float(np.linalg.norm(g - g_fd) / max(1.0, np.linalg.norm(g)))
            if not grad_err <= tol:
                raise ValueError(
                    f"gradient check failed at x={x}: relative error {grad_err:.2e} > {tol:.0e}"
                )

        if self._hess is not None and self._grad is not None:
            H = np.asarray(self._hess(x), dtype=np.float64)
            H_fd = hess_from_grad(self._grad, x)
            hess_err = float(np.linalg.norm(H - H_fd) / max(1.0, np.linalg.norm(H)))
            if not hess_err <= tol:
                raise ValueError(
                    f"Hessian check failed at x={x}: relative error {hess_err:.2e} > {tol:.0e}"
                )

        return grad_err, hess_err

def check_derivatives_random(obj, n, L=2.0, n_points=5, seed=0, tol=1e-5):
    rng = np.random.default_rng(seed)
    return [obj.check_derivatives(rng.uniform(-L, L, size=n), tol) for _ in range(n_points)]
