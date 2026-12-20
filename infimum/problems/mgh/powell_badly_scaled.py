"""Powell badly scaled function, MGH problem 3 (n = 2, m = 2).

References: [more1981] problem (3). Starting point checked
against the authors' Fortran (TOMS Algorithm 566).
"""

from __future__ import annotations

import numpy as np

from infimum.problems.mgh._base import MGHProblem, _zeros

__all__ = ["PowellBadlyScaled"]


class PowellBadlyScaled(MGHProblem):
    """``r₁ = 10⁴ x₁x₂ − 1``, ``r₂ = exp(−x₁) + exp(−x₂) − 1.0001``.

    Standard start ``x₀ = (0, 1)``. Published: ``f = 0`` at
    ``(1.098…·10⁻⁵, 9.106…)``. The stored ``x_star`` is the root of
    ``r = 0``, computed here to full double precision (50-digit arithmetic,
    rounded); it agrees with every printed digit. The two coordinates differ
    by six orders of magnitude, hence "badly scaled".
    """

    NUMBER = 3
    SLUG = "powell-badly-scaled"
    M = 2
    X0 = (0.0, 1.0)
    X_STAR = (1.0981593296998175e-05, 9.106146739866524)
    F_STAR = 0.0
    TAGS = ("nonconvex", "zero-residual", "badly-scaled")

    def residual(self, x: np.ndarray) -> np.ndarray:
        x1, x2 = x
        return np.array(
            [
                1e4 * x1 * x2 - 1.0,  # 2
                np.exp(-x1) + np.exp(-x2) - 1.0001,
            ]
        )

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        x1, x2 = x
        return np.array([[1e4 * x2, 1e4 * x1], [-np.exp(-x1), -np.exp(-x2)]])  # 2

    def curvature(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        x1, x2 = x
        out = _zeros((2, 2), r)
        out[0, 1] = out[1, 0] = 1e4 * r[0]  # 1
        out[0, 0] = r[1] * np.exp(-x1)  # 1
        out[1, 1] = r[1] * np.exp(-x2)  # 1
        return out

    def residual_cost(self) -> int:
        return 2

    def jacobian_cost(self) -> int:
        return 2

    def curvature_cost(self) -> int:
        return 3
