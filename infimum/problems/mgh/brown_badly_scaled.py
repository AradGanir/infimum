"""Brown badly scaled function, MGH problem 4 (n = 2, m = 3).

References: [more1981] problem (4) (unpublished function of K. M. Brown).
Starting point checked against the authors' Fortran (TOMS Algorithm 566).
"""

from __future__ import annotations

import numpy as np

from infimum.problems.mgh._base import MGHProblem, _zeros

__all__ = ["BrownBadlyScaled"]


class BrownBadlyScaled(MGHProblem):
    """``r₁ = x₁ − 10⁶``, ``r₂ = x₂ − 2·10⁻⁶``, ``r₃ = x₁x₂ − 2``.

    Standard start ``x₀ = (1, 1)``. Published: ``f = 0`` at
    ``(10⁶, 2·10⁻⁶)``.
    """

    NUMBER = 4
    SLUG = "brown-badly-scaled"
    M = 3
    X0 = (1.0, 1.0)
    X_STAR = (1e6, 2e-6)
    F_STAR = 0.0
    TAGS = ("nonconvex", "zero-residual", "badly-scaled")

    def residual(self, x: np.ndarray) -> np.ndarray:
        x1, x2 = x
        return np.array([x1 - 1e6, x2 - 2e-6, x1 * x2 - 2.0])  # 1

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        x1, x2 = x
        return np.array([[1.0, 0.0], [0.0, 1.0], [x2, x1]])

    def curvature(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        out = _zeros((2, 2), r)
        out[0, 1] = out[1, 0] = r[2]
        return out

    def residual_cost(self) -> int:
        return 1

    def jacobian_cost(self) -> int:
        return 0

    def curvature_cost(self) -> int:
        return 0
