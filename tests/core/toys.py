"""Small problems and methods for testing the core contracts."""

from __future__ import annotations

import numpy as np

from infimum.core import Capability, Problem


class Sphere(Problem):
    """f(x) = ½‖x‖², with costs that are easy to check by hand."""

    def __init__(self, n=3, *, hessian=True, x0=None):
        caps = Capability.VALUE | Capability.GRADIENT
        if hessian:
            caps |= Capability.HESSIAN
        super().__init__(
            id=f"toy/sphere-{n}",
            n=n,
            x0=np.arange(1.0, n + 1) if x0 is None else x0,
            capabilities=caps,
            x_star=np.zeros(n),
            f_star=0.0,
            tags=("convex",),
        )
        self.seen = []

    def value(self, x):
        self.seen.append(x)
        return 0.5 * float(x @ x)

    def grad(self, x):
        self.seen.append(x)
        return x.copy()

    def hess(self, x):
        return np.eye(self.n)

    def value_cost(self):
        return self.n + 1

    def grad_cost(self):
        return 0

    def hess_cost(self):
        return 0


class Broken(Sphere):
    """Returns whatever ``out`` is set to from every oracle."""

    def __init__(self, out, n=3):
        super().__init__(n)
        self.out = out

    def value(self, x):
        return self.out

    def grad(self, x):
        return self.out
