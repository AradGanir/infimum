"""Freudenstein and Roth function, MGH problem 2 (n = 2, m = 2).

References: [more1981] problem (2); data and starting point checked against
the authors' Fortran (TOMS Algorithm 566, ``SSQFCN``/``INITPT``).
"""

from __future__ import annotations

import numpy as np

from infimum.problems.mgh._base import MGHProblem, _zeros

__all__ = ["FreudensteinRoth"]


class FreudensteinRoth(MGHProblem):
    """``r₁ = −13 + x₁ + ((5 − x₂)x₂ − 2)x₂``, ``r₂ = −29 + x₁ + ((x₂ + 1)x₂ − 14)x₂``.

    Standard start ``x₀ = (0.5, −2)``. Published minima: ``f = 0`` at
    ``(5, 4)`` (the global minimizer, stored as ``x_star``) and the local
    minimum ``f = 48.9842…`` at ``(11.41…, −0.8968…)``, where gradient
    methods started from ``x₀`` often stop.
    """

    NUMBER = 2
    SLUG = "freudenstein-roth"
    M = 2
    X0 = (0.5, -2.0)
    X_STAR = (5.0, 4.0)
    F_STAR = 0.0
    TAGS = ("nonconvex", "zero-residual", "local-minima")

    def residual(self, x: np.ndarray) -> np.ndarray:
        x1, x2 = x
        return np.array(
            [
                -13.0 + x1 + ((5.0 - x2) * x2 - 2.0) * x2,  # 2
                -29.0 + x1 + ((x2 + 1.0) * x2 - 14.0) * x2,  # 2
            ]
        )

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        x2 = x[1]
        d1 = (10.0 - 3.0 * x2) * x2 - 2.0  # 2
        d2 = (3.0 * x2 + 2.0) * x2 - 14.0  # 2
        return np.array([[1.0, d1], [1.0, d2]])

    def curvature(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        s = 6.0 * x[1]  # 1
        out = _zeros((2, 2), r)
        out[1, 1] = r[0] * (10.0 - s) + r[1] * (s + 2.0)  # 2
        return out

    def residual_cost(self) -> int:
        return 4

    def jacobian_cost(self) -> int:
        return 4

    def curvature_cost(self) -> int:
        return 3
