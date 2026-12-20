"""Osborne 1 function, MGH problem 17 (n = 5, m = 33).

References: [more1981] problem (17). Data and starting point checked against
the authors' Fortran (TOMS Algorithm 566, ``SSQFCN``/``INITPT``).
"""

from __future__ import annotations

import numpy as np

from infimum.problems.mgh._base import MGHProblem, _zeros

__all__ = ["Osborne1"]

_Y = (
    0.844, 0.908, 0.932, 0.936, 0.925, 0.908, 0.881, 0.850, 0.818, 0.784, 0.751,
    0.718, 0.685, 0.658, 0.628, 0.603, 0.580, 0.558, 0.538, 0.522, 0.506, 0.490,
    0.478, 0.467, 0.457, 0.448, 0.438, 0.431, 0.424, 0.420, 0.414, 0.411, 0.406,
)  # fmt: skip


class Osborne1(MGHProblem):
    """``rᵢ = yᵢ − (x₁ + x₂ exp(−tᵢx₄) + x₃ exp(−tᵢx₅))``, ``tᵢ = 10(i − 1)``.

    Standard start ``x₀ = (0.5, 1.5, −1, 0.01, 0.02)``. Published:
    ``f = 5.46489…·10⁻⁵``. ``f_star`` and ``x_star`` are computed here and
    agree with the printed digits.
    """

    NUMBER = 17
    SLUG = "osborne1"
    M = 33
    X0 = (0.5, 1.5, -1.0, 0.01, 0.02)
    X_STAR = (
        0.37541005210695194,
        1.9358469127123559,
        -1.4646871366134115,
        0.012867534640057266,
        0.02212269966167266,
    )
    F_STAR = 5.464894697482912e-05
    TAGS = ("nonconvex", "small-residual")

    def __init__(self, factor: float = 1.0) -> None:
        super().__init__(factor)
        t = 10.0 * np.arange(self.M)
        self._t, self._t2, self._y = t, t * t, np.array(_Y)

    def _exps(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.exp(-self._t * x[3]), np.exp(-self._t * x[4])  # 2m

    def residual(self, x: np.ndarray) -> np.ndarray:
        e4, e5 = self._exps(x)  # 2m
        return self._y - (x[0] + x[1] * e4 + x[2] * e5)  # 2m

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        e4, e5 = self._exps(x)  # 2m
        col = np.full(self.M, -1.0).astype(e4.dtype)
        return np.stack(
            [col, -e4, -e5, (x[1] * self._t) * e4, (x[2] * self._t) * e5], axis=1
        )  # 4m: xₖtᵢ are vectors

    def curvature(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        # Nonzero second derivatives: ∂²r/∂x₂∂x₄ = tᵢe₄, ∂²r/∂x₄² = −x₂tᵢ²e₄,
        # and the same with (x₃, x₅, e₅).
        e4, e5 = self._exps(x)  # 2m
        p4, p5 = r * e4, r * e5  # 2m
        out = _zeros((5, 5), r)
        out[1, 3] = out[3, 1] = p4 @ self._t  # m
        out[2, 4] = out[4, 2] = p5 @ self._t  # m
        out[3, 3] = -(x[1] * (p4 @ self._t2))  # m + 1
        out[4, 4] = -(x[2] * (p5 @ self._t2))  # m + 1
        return out

    def residual_cost(self) -> int:
        return 4 * self.M

    def jacobian_cost(self) -> int:
        return 6 * self.M

    def curvature_cost(self) -> int:
        return 8 * self.M + 2
