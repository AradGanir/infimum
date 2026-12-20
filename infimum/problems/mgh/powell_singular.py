"""Powell singular function, MGH problem 13 (n = 4, m = 4).

References: [more1981] problem (13). Starting point checked against the
authors' Fortran (TOMS Algorithm 566).
"""

from __future__ import annotations

import math

import numpy as np

from infimum.problems.mgh._base import MGHProblem, _zeros

__all__ = ["PowellSingular"]

_S5 = math.sqrt(5.0)
_S10 = math.sqrt(10.0)


class PowellSingular(MGHProblem):
    """``r = (x₁ + 10x₂, √5(x₃ − x₄), (x₂ − 2x₃)², √10(x₁ − x₄)²)``.

    Standard start ``x₀ = (3, −1, 0, 1)``. Published: ``f = 0`` at the
    origin, where the Hessian is singular (rank 2), so Newton-type methods
    converge only linearly.
    """

    NUMBER = 13
    SLUG = "powell-singular"
    M = 4
    X0 = (3.0, -1.0, 0.0, 1.0)
    X_STAR = (0.0, 0.0, 0.0, 0.0)
    F_STAR = 0.0
    TAGS = ("nonconvex", "zero-residual", "singular-hessian")

    def residual(self, x: np.ndarray) -> np.ndarray:
        x1, x2, x3, x4 = x
        a = x2 - 2.0 * x3  # 1
        b = x1 - x4
        return np.array([x1 + 10.0 * x2, _S5 * (x3 - x4), a * a, _S10 * b * b])  # 5

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        x1, x2, x3, x4 = x
        a2 = 2.0 * (x2 - 2.0 * x3)  # 2
        b2 = (2.0 * _S10) * (x1 - x4)  # 1
        return np.array(
            [
                [1.0, 10.0, 0.0, 0.0],
                [0.0, 0.0, _S5, -_S5],
                [0.0, a2, -(a2 + a2), 0.0],
                [b2, 0.0, 0.0, -b2],
            ]
        )

    def curvature(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        # ∇²r₃ = 2vvᵀ, v = (0, 1, −2, 0); ∇²r₄ = 2√10 wwᵀ, w = (1, 0, 0, −1).
        c3 = r[2] + r[2]
        c4 = (2.0 * _S10) * r[3]  # 1
        out = _zeros((4, 4), r)
        out[1, 1] = c3
        out[1, 2] = out[2, 1] = -(c3 + c3)
        out[2, 2] = (c3 + c3) + (c3 + c3)
        out[0, 0] = out[3, 3] = c4
        out[0, 3] = out[3, 0] = -c4
        return out

    def residual_cost(self) -> int:
        return 6

    def jacobian_cost(self) -> int:
        return 3

    def curvature_cost(self) -> int:
        return 1
