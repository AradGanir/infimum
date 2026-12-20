"""Gaussian function, MGH problem 9 (n = 3, m = 15).

References: [more1981] problem (9). Data and starting point checked against
the authors' Fortran (TOMS Algorithm 566, ``OBJFCN``/``INITPT``).
"""

from __future__ import annotations

import numpy as np

from infimum.problems.mgh._base import MGHProblem, _zeros

__all__ = ["Gaussian"]

_Y_HALF = (0.0009, 0.0044, 0.0175, 0.0540, 0.1295, 0.2420, 0.3521, 0.3989)


class Gaussian(MGHProblem):
    """``rᵢ = x₁ exp(−x₂(tᵢ − x₃)²/2) − yᵢ``, ``tᵢ = (8 − i)/2``.

    ``y`` is symmetric (``yᵢ = y₁₆₋ᵢ``). Standard start ``x₀ = (0.4, 1, 0)``.
    Published: ``f = 1.12793…·10⁻⁸``. ``f_star`` and ``x_star`` are computed
    here and agree with the printed digits.
    """

    NUMBER = 9
    SLUG = "gaussian"
    M = 15
    X0 = (0.4, 1.0, 0.0)
    X_STAR = (0.39895613783875666, 1.0000190844878056, 0.0)
    F_STAR = 1.1279327696190113e-08
    TAGS = ("nonconvex", "small-residual")

    def __init__(self, factor: float = 1.0) -> None:
        super().__init__(factor)
        self._t = (8.0 - np.arange(1, self.M + 1)) / 2.0
        self._y = np.array(_Y_HALF + _Y_HALF[-2::-1])

    def _parts(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = self._t - x[2]
        s2 = s * s  # m
        e = np.exp((-0.5 * x[1]) * s2)  # m + 1
        return s, s2, e

    def residual(self, x: np.ndarray) -> np.ndarray:
        _, _, e = self._parts(x)  # 2m + 1
        return x[0] * e - self._y  # m

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        x1, x2, _ = x
        s, s2, e = self._parts(x)  # 2m + 1
        g = x1 * e  # m
        return np.stack([e, -0.5 * (g * s2), g * (x2 * s)], axis=1)  # 4m

    def curvature(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        # With eᵢ = exp(−x₂sᵢ²/2), sᵢ = tᵢ − x₃:
        # ∂²r/∂x₁∂x₂ = −e s²/2, ∂²r/∂x₁∂x₃ = x₂ e s, ∂²r/∂x₂² = x₁ e s⁴/4,
        # ∂²r/∂x₂∂x₃ = x₁ e s (1 − x₂s²/2), ∂²r/∂x₃² = x₁x₂ e (x₂s² − 1).
        x1, x2, _ = x
        s, s2, e = self._parts(x)  # 2m + 1
        p = r * e  # m
        ps, ps2 = p @ s, p @ s2  # 2m
        ps4 = (p * s2) @ s2  # 2m
        ps3 = (p * s) @ s2  # 2m
        out = _zeros((3, 3), r)
        out[0, 1] = out[1, 0] = -0.5 * ps2  # 1
        out[0, 2] = out[2, 0] = x2 * ps  # 1
        out[1, 1] = 0.25 * x1 * ps4  # 2
        out[1, 2] = out[2, 1] = x1 * (ps - 0.5 * x2 * ps3)  # 3
        out[2, 2] = x1 * x2 * (x2 * ps2 - p.sum())  # 3
        return out

    def residual_cost(self) -> int:
        return 3 * self.M + 1

    def jacobian_cost(self) -> int:
        return 7 * self.M + 1

    def curvature_cost(self) -> int:
        return 9 * self.M + 11
