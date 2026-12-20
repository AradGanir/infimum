"""Bard function, MGH problem 8 (n = 3, m = 15).

References: [more1981] problem (8). Data and starting point
checked against the authors' Fortran (TOMS Algorithm 566).
"""

from __future__ import annotations

import numpy as np

from infimum.problems.mgh._base import MGHProblem, _zeros

__all__ = ["Bard"]

_Y = (0.14, 0.18, 0.22, 0.25, 0.29, 0.32, 0.35, 0.39, 0.37, 0.58, 0.73, 0.96, 1.34, 2.10, 4.39)


class Bard(MGHProblem):
    """``rᵢ = yᵢ − (x₁ + uᵢ/(vᵢx₂ + wᵢx₃))``, ``uᵢ = i``, ``vᵢ = 16 − i``, ``wᵢ = min(uᵢ, vᵢ)``.

    Standard start ``x₀ = (1, 1, 1)``. Published: ``f = 8.21487…·10⁻³``, and
    ``f = 17.4286…`` at ``(0.8406…, −∞, −∞)``. ``f_star`` and ``x_star``
    (the finite minimizer) are computed here and agree with the printed
    digits.
    """

    NUMBER = 8
    SLUG = "bard"
    M = 15
    X0 = (1.0, 1.0, 1.0)
    X_STAR = (0.08241055974978899, 1.1330360920297224, 2.3436951786425366)
    F_STAR = 0.00821487730657898
    TAGS = ("nonconvex", "small-residual")

    def __init__(self, factor: float = 1.0) -> None:
        super().__init__(factor)
        u = np.arange(1, self.M + 1, dtype=np.float64)
        v = 16.0 - u
        w = np.minimum(u, v)
        self._y, self._u, self._v, self._w = np.array(_Y), u, v, w
        self._uv, self._uw = u * v, u * w
        self._u2, self._vv, self._vw, self._ww = u + u, v * v, v * w, w * w

    def _d(self, x: np.ndarray) -> np.ndarray:
        return self._v * x[1] + self._w * x[2]  # 2m

    def residual(self, x: np.ndarray) -> np.ndarray:
        return self._y - (x[0] + self._u / self._d(x))  # 3m

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        d = self._d(x)  # 2m
        d2 = d * d  # m
        col = np.full(self.M, -1.0).astype(d.dtype)
        return np.stack([col, self._uv / d2, self._uw / d2], axis=1)  # 2m

    def curvature(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        # ∇²rᵢ = −(2uᵢ/dᵢ³) [0 ⊕ [[vᵢ², vᵢwᵢ], [vᵢwᵢ, wᵢ²]]].
        d = self._d(x)  # 2m
        z = self._u2 * r / (d * d * d)  # 4m
        out = _zeros((3, 3), r)
        out[1, 1] = -(z @ self._vv)  # m
        out[1, 2] = out[2, 1] = -(z @ self._vw)  # m
        out[2, 2] = -(z @ self._ww)  # m
        return out

    def residual_cost(self) -> int:
        return 3 * self.M

    def jacobian_cost(self) -> int:
        return 5 * self.M

    def curvature_cost(self) -> int:
        return 9 * self.M
