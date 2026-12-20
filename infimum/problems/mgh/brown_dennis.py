"""Brown and Dennis function, MGH problem 16 (n = 4, m = 20).

References: [more1981] problem (16). Starting point checked
against the authors' Fortran (TOMS Algorithm 566), which fixes ``m = 20``.
"""

from __future__ import annotations

import numpy as np

from infimum.problems.mgh._base import MGHProblem, _zeros

__all__ = ["BrownDennis"]


class BrownDennis(MGHProblem):
    """``rᵢ = (x₁ + tᵢx₂ − exp tᵢ)² + (x₃ + x₄ sin tᵢ − cos tᵢ)²``, ``tᵢ = i/5``.

    ``m = 20``, the value for which [more1981] gives the minimum. Standard
    start ``x₀ = (25, 5, −5, −1)``. Published: ``f = 85822.2…`` for
    ``m = 20``. ``f_star`` and ``x_star`` are computed here (see the
    package docstring) and agree with the printed digits. Residuals are
    squares, so the residual vector is never zero: a large-residual problem.
    """

    NUMBER = 16
    SLUG = "brown-dennis"
    M = 20
    X0 = (25.0, 5.0, -5.0, -1.0)
    X_STAR = (-11.594439904762165, 13.203630051207202, -0.4034394881768595, 0.23677877445573625)
    F_STAR = 85822.20162635631
    TAGS = ("nonconvex", "large-residual")

    def __init__(self, factor: float = 1.0) -> None:
        super().__init__(factor)
        t = np.arange(1, self.M + 1) / 5.0
        self._t, self._t2 = t, t * t
        self._s, self._s2 = np.sin(t), np.sin(t) ** 2
        self._c, self._e = np.cos(t), np.exp(t)

    def _ab(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x1, x2, x3, x4 = x
        a = x1 + self._t * x2 - self._e  # m
        b = x3 + self._s * x4 - self._c  # m
        return a, b

    def residual(self, x: np.ndarray) -> np.ndarray:
        a, b = self._ab(x)  # 2m
        return a * a + b * b  # 2m

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        a, b = self._ab(x)  # 2m
        a2, b2 = a + a, b + b
        return np.stack([a2, self._t * a2, b2, self._s * b2], axis=1)  # 2m

    def curvature(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        # ∇²rᵢ = 2 [[1, tᵢ], [tᵢ, tᵢ²]] ⊕ 2 [[1, sᵢ], [sᵢ, sᵢ²]], sᵢ = sin tᵢ.
        out = _zeros((4, 4), r)
        sr = r.sum()
        out[0, 0] = out[2, 2] = sr + sr
        rt, rs = r @ self._t, r @ self._s  # 2m
        out[0, 1] = out[1, 0] = rt + rt
        out[2, 3] = out[3, 2] = rs + rs
        rt2, rs2 = r @ self._t2, r @ self._s2  # 2m
        out[1, 1] = rt2 + rt2
        out[3, 3] = rs2 + rs2
        return out

    def residual_cost(self) -> int:
        return 4 * self.M

    def jacobian_cost(self) -> int:
        return 4 * self.M

    def curvature_cost(self) -> int:
        return 4 * self.M
