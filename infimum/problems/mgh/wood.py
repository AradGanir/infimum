"""Wood function, MGH problem 14 (n = 4, m = 6).

References: [more1981] problem (14). Starting point checked against the
authors' Fortran (TOMS Algorithm 566).
"""

from __future__ import annotations

import math

import numpy as np

from infimum.problems.mgh._base import MGHProblem, _zeros

__all__ = ["Wood"]

_S90 = math.sqrt(90.0)
_S10 = math.sqrt(10.0)
_IS10 = 1.0 / math.sqrt(10.0)


class Wood(MGHProblem):
    """``r = (10(x₂ − x₁²), 1 − x₁, √90(x₄ − x₃²), 1 − x₃, √10(x₂ + x₄ − 2), (x₂ − x₄)/√10)``.

    Standard start ``x₀ = (−3, −1, −3, −1)``. Published: ``f = 0`` at
    ``(1, 1, 1, 1)``.
    """

    NUMBER = 14
    SLUG = "wood"
    M = 6
    X0 = (-3.0, -1.0, -3.0, -1.0)
    X_STAR = (1.0, 1.0, 1.0, 1.0)
    F_STAR = 0.0
    TAGS = ("nonconvex", "zero-residual")

    def residual(self, x: np.ndarray) -> np.ndarray:
        x1, x2, x3, x4 = x
        return np.array(
            [
                10.0 * (x2 - x1 * x1),  # 2
                1.0 - x1,
                _S90 * (x4 - x3 * x3),  # 2
                1.0 - x3,
                _S10 * (x2 + x4 - 2.0),  # 1
                _IS10 * (x2 - x4),  # 1
            ]
        )

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        x1, _, x3, _ = x
        return np.array(
            [
                [-20.0 * x1, 10.0, 0.0, 0.0],  # 1
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, (-2.0 * _S90) * x3, _S90],  # 1
                [0.0, 0.0, -1.0, 0.0],
                [0.0, _S10, 0.0, _S10],
                [0.0, _IS10, 0.0, -_IS10],
            ]
        )

    def curvature(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        out = _zeros((4, 4), r)
        out[0, 0] = -20.0 * r[0]  # 1
        out[2, 2] = (-2.0 * _S90) * r[2]  # 1
        return out

    def residual_cost(self) -> int:
        return 6

    def jacobian_cost(self) -> int:
        return 2

    def curvature_cost(self) -> int:
        return 2
