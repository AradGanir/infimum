"""Helical valley function, MGH problem 7 (n = 3, m = 3).

References: [more1981] problem (7). The angle θ, including
its value on the line ``x₁ = 0``, follows the authors' Fortran (TOMS
Algorithm 566, ``SSQFCN``).
"""

from __future__ import annotations

import math

import numpy as np

from infimum.problems.mgh._base import MGHProblem, _zeros

__all__ = ["HelicalValley"]

_TWO_PI = 2.0 * math.pi
_K = 100.0 / _TWO_PI  # ∂r₁/∂θ = −100, ∂θ/∂x = (−x₂, x₁) / (2π ρ²)


class HelicalValley(MGHProblem):
    """``r₁ = 10(x₃ − 10θ(x₁, x₂))``, ``r₂ = 10(√(x₁² + x₂²) − 1)``, ``r₃ = x₃``.

    ``θ = arctan(x₂/x₁) / 2π`` if ``x₁ > 0`` and that plus ``0.5`` if
    ``x₁ < 0``; on ``x₁ = 0`` the Fortran sets ``θ = ±0.25`` with the sign of
    ``x₂``. θ jumps by 1 across the half-line ``x₁ = 0, x₂ < 0``, and the
    derivatives are undefined at ``x₁ = x₂ = 0`` (division by zero, which the
    oracle reports as non-finite). Standard start
    ``x₀ = (−1, 0, 0)``. Published: ``f = 0`` at ``(1, 0, 0)``.
    """

    NUMBER = 7
    SLUG = "helical-valley"
    M = 3
    X0 = (-1.0, 0.0, 0.0)
    X_STAR = (1.0, 0.0, 0.0)
    F_STAR = 0.0
    TAGS = ("nonconvex", "zero-residual")

    def residual(self, x: np.ndarray) -> np.ndarray:
        x1, x2, x3 = x
        if x1 > 0.0:
            theta = np.arctan(x2 / x1) / _TWO_PI  # 2
        elif x1 < 0.0:
            theta = np.arctan(x2 / x1) / _TWO_PI + 0.5  # 2
        else:
            theta = 0.25 if x2 >= 0.0 else -0.25
        rho = np.sqrt(x1 * x1 + x2 * x2)  # 2
        return np.array([10.0 * (x3 - 10.0 * theta), 10.0 * (rho - 1.0), x3])  # 3

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        x1, x2, _ = x
        q = x1 * x1 + x2 * x2  # 2
        w = _K / q  # 1
        v = 10.0 / np.sqrt(q)  # 1
        return np.array(
            [
                [w * x2, -w * x1, 10.0],  # 2
                [v * x1, v * x2, 0.0],  # 2
                [0.0, 0.0, 1.0],
            ]
        )

    def curvature(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        # ∇²r₁ = −(K/ρ⁴) [[2x₁x₂, x₂² − x₁²], [x₂² − x₁², −2x₁x₂]],
        # ∇²r₂ = (10/ρ³) [[x₂², −x₁x₂], [−x₁x₂, x₁²]], r₃ is linear.
        x1, x2, _ = x
        a, b, c = x1 * x1, x2 * x2, x1 * x2  # 3
        q = a + b
        alpha = r[0] * _K / (q * q)  # 3
        beta = 10.0 * r[1] / (q * np.sqrt(q))  # 3
        t = alpha * (c + c)  # 1
        out = _zeros((3, 3), r)
        out[0, 0] = beta * b - t  # 1
        out[1, 1] = beta * a + t  # 1
        out[0, 1] = out[1, 0] = -(alpha * (b - a) + beta * c)  # 2
        return out

    def residual_cost(self) -> int:
        return 7

    def jacobian_cost(self) -> int:
        return 8

    def curvature_cost(self) -> int:
        return 14
