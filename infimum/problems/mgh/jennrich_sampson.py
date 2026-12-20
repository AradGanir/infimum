"""Jennrich and Sampson function, MGH problem 6 (n = 2, m = 10).

References: [more1981] problem (6). Starting point checked
against the authors' Fortran (TOMS Algorithm 566).
"""

from __future__ import annotations

import numpy as np

from infimum.problems.mgh._base import MGHProblem, _zeros

__all__ = ["JennrichSampson"]


class JennrichSampson(MGHProblem):
    """``rᵢ = 2 + 2i − (exp(i x₁) + exp(i x₂))``, ``i = 1, …, m``.

    ``m = 10``, the value for which [more1981] gives the minimum. Standard
    start ``x₀ = (0.3, 0.4)``. Published: ``f = 124.362…`` at
    ``x₁ = x₂ = 0.2578…``. ``f_star`` and ``x_star`` are computed here and
    agree with the printed digits.
    """

    NUMBER = 6
    SLUG = "jennrich-sampson"
    M = 10
    X0 = (0.3, 0.4)
    X_STAR = (0.2578252136703641, 0.2578252136703641)
    F_STAR = 124.36218235561485
    TAGS = ("nonconvex", "large-residual")

    def __init__(self, factor: float = 1.0) -> None:
        super().__init__(factor)
        i = np.arange(1, self.M + 1, dtype=np.float64)
        self._i, self._i2, self._c = i, i * i, 2.0 + 2.0 * i

    def _exps(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x1, x2 = x
        return np.exp(self._i * x1), np.exp(self._i * x2)  # 2m

    def residual(self, x: np.ndarray) -> np.ndarray:
        e1, e2 = self._exps(x)  # 2m
        return self._c - (e1 + e2)

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        e1, e2 = self._exps(x)  # 2m
        return -np.stack([self._i * e1, self._i * e2], axis=1)  # 2m

    def curvature(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        # ∇²rᵢ = −i² diag(exp(i x₁), exp(i x₂)).
        e1, e2 = self._exps(x)  # 2m
        out = _zeros((2, 2), r)
        out[0, 0] = -(r @ (self._i2 * e1))  # 2m
        out[1, 1] = -(r @ (self._i2 * e2))  # 2m
        return out

    def residual_cost(self) -> int:
        return 2 * self.M

    def jacobian_cost(self) -> int:
        return 4 * self.M

    def curvature_cost(self) -> int:
        return 6 * self.M
