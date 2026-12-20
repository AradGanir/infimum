"""Extended Rosenbrock function, MGH problem 1 (n = 2).

References: [more1981] Moré, Garbow & Hillstrom, "Testing unconstrained
optimization software", ACM TOMS 7(1), 1981, problem (1); [rosenbrock1960].
"""

from __future__ import annotations

import numpy as np

from infimum.core import Capability, Problem

__all__ = ["Rosenbrock"]


class Rosenbrock(Problem):
    """``f(x) = 100 (x₂ − x₁²)² + (1 − x₁)²``.

    As in [more1981] (1): residuals ``r₁ = 10 (x₂ − x₁²)``, ``r₂ = 1 − x₁`` and
    ``f = r₁² + r₂²``; standard start ``x0 = (−1.2, 1)``, minimizer
    ``x* = (1, 1)`` with ``f* = 0``. A curved, narrow valley: nonconvex,
    with Hessian condition number ≈ 2.5e3 at ``x*``.

    Declared costs (long operations, counted from the code below):
    value 4, gradient 5, Hessian 4, Hessian–vector product 8 (the product
    is formed from the four Hessian entries without building the matrix).
    """

    def __init__(self) -> None:
        super().__init__(
            id="mgh/rosenbrock",
            n=2,
            x0=[-1.2, 1.0],
            x_star=[1.0, 1.0],
            f_star=0.0,
            capabilities=Capability.VALUE | Capability.GRADIENT | Capability.HESSIAN,
            tags=("mgh", "nonconvex"),
            reference="more1981",
        )

    def value(self, x: np.ndarray) -> float:
        x1, x2 = x
        t = x2 - x1 * x1  # 1
        u = 1.0 - x1
        return float(100.0 * t * t + u * u)  # 2 + 1

    def grad(self, x: np.ndarray) -> np.ndarray:
        x1, x2 = x
        t = x2 - x1 * x1  # 1
        return np.array([-400.0 * x1 * t - 2.0 * (1.0 - x1), 200.0 * t])  # 3 + 1

    def hess(self, x: np.ndarray) -> np.ndarray:
        x1, x2 = x
        h12 = -400.0 * x1  # 1
        return np.array([[1200.0 * (x1 * x1) - 400.0 * x2 + 2.0, h12], [h12, 200.0]])  # 3

    def hvp(self, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        x1, x2 = x
        v1, v2 = v
        h11 = 1200.0 * (x1 * x1) - 400.0 * x2 + 2.0  # 3
        h12 = -400.0 * x1  # 1
        return np.array([h11 * v1 + h12 * v2, h12 * v1 + 200.0 * v2])  # 4

    def value_cost(self) -> int:
        return 4

    def grad_cost(self) -> int:
        return 5

    def hess_cost(self) -> int:
        return 4

    def hvp_cost(self) -> int:
        return 8
