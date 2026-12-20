"""Beale function, MGH problem 5 (n = 2, m = 3).

References: [more1981] problem (5). Data and starting point
checked against the authors' Fortran (TOMS Algorithm 566).
"""

from __future__ import annotations

import numpy as np

from infimum.problems.mgh._base import MGHProblem, _zeros

__all__ = ["Beale"]

_Y = (1.5, 2.25, 2.625)


class Beale(MGHProblem):
    """``rᵢ = yᵢ − x₁(1 − x₂ⁱ)``, ``i = 1, 2, 3``, ``y = (1.5, 2.25, 2.625)``.

    Standard start ``x₀ = (1, 1)``. Published: ``f = 0`` at ``(3, 0.5)``.
    """

    NUMBER = 5
    SLUG = "beale"
    M = 3
    X0 = (1.0, 1.0)
    X_STAR = (3.0, 0.5)
    F_STAR = 0.0
    TAGS = ("nonconvex", "zero-residual")

    def residual(self, x: np.ndarray) -> np.ndarray:
        x1, x2 = x
        p2 = x2 * x2  # 1
        p3 = p2 * x2  # 1
        return np.array(
            [
                _Y[0] - x1 * (1.0 - x2),  # 1
                _Y[1] - x1 * (1.0 - p2),  # 1
                _Y[2] - x1 * (1.0 - p3),  # 1
            ]
        )

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        x1, x2 = x
        p2 = x2 * x2  # 1
        p3 = p2 * x2  # 1
        return np.array(
            [
                [x2 - 1.0, x1],
                [p2 - 1.0, (x1 + x1) * x2],  # 1
                [p3 - 1.0, 3.0 * x1 * p2],  # 2
            ]
        )

    def curvature(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        # ∇²rᵢ = [[0, i x₂ⁱ⁻¹], [i x₂ⁱ⁻¹, i(i−1) x₁ x₂ⁱ⁻²]].
        x1, x2 = x
        r1, r2, r3 = r
        out = _zeros((2, 2), r)
        out[0, 1] = out[1, 0] = r1 + (r2 + r2) * x2 + 3.0 * r3 * (x2 * x2)  # 4
        out[1, 1] = x1 * ((r2 + r2) + 6.0 * r3 * x2)  # 3
        return out

    def residual_cost(self) -> int:
        return 5

    def jacobian_cost(self) -> int:
        return 5

    def curvature_cost(self) -> int:
        return 7
