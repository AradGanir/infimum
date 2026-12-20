"""Kowalik and Osborne function, MGH problem 15 (n = 4, m = 11).

References: [more1981] problem (15). Data and starting point checked against
the authors' Fortran (TOMS Algorithm 566, ``SSQFCN``/``INITPT``).
"""

from __future__ import annotations

import numpy as np

from infimum.problems.mgh._base import MGHProblem, _zeros

__all__ = ["KowalikOsborne"]

_Y = (0.1957, 0.1947, 0.1735, 0.1600, 0.0844, 0.0627, 0.0456, 0.0342, 0.0323, 0.0235, 0.0246)
_U = (4.0, 2.0, 1.0, 0.5, 0.25, 0.167, 0.125, 0.1, 0.0833, 0.0714, 0.0625)


class KowalikOsborne(MGHProblem):
    """``rᵢ = yᵢ − x₁(uᵢ² + uᵢx₂)/(uᵢ² + uᵢx₃ + x₄)``.

    Standard start ``x₀ = (0.25, 0.39, 0.415, 0.39)``. Published:
    ``f = 3.07505…·10⁻⁴``, and ``f = 1.02734…·10⁻³`` at
    ``(+∞, −14.07…, −∞, −∞)``. ``f_star`` and ``x_star`` (the finite
    minimizer) are computed here and agree with the printed digits.
    """

    NUMBER = 15
    SLUG = "kowalik-osborne"
    M = 11
    X0 = (0.25, 0.39, 0.415, 0.39)
    X_STAR = (0.1928069345790379, 0.19128232873436676, 0.12305650692632074, 0.13606233068379475)
    F_STAR = 0.0003075056038492378
    TAGS = ("nonconvex", "small-residual")

    def __init__(self, factor: float = 1.0) -> None:
        super().__init__(factor)
        self._y, self._u = np.array(_Y), np.array(_U)
        self._u2 = self._u * self._u

    def _nd(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = self._u
        return u * (u + x[1]), u * (u + x[2]) + x[3]  # 2m

    def residual(self, x: np.ndarray) -> np.ndarray:
        num, den = self._nd(x)  # 2m
        return self._y - x[0] * num / den  # 2m

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        x1 = x[0]
        num, den = self._nd(x)  # 2m
        q = num / den  # m
        g = x1 / den  # m
        gq = g * q  # m
        return np.stack([-q, -(g * self._u), gq * self._u, gq], axis=1)  # 2m

    def curvature(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        # With N = u² + ux₂, D = u² + ux₃ + x₄ (∂/∂x₁ … ∂/∂x₄):
        # ∂²r = [[0, −u/D, Nu/D², N/D²],
        #        [·, 0, x₁u²/D², x₁u/D²],
        #        [·, ·, −2x₁Nu²/D³, −2x₁Nu/D³],
        #        [·, ·, ·, −2x₁N/D³]].
        x1 = x[0]
        u = self._u
        num, den = self._nd(x)  # 2m
        a = r / den  # m
        b = a / den  # m
        nb = num * b  # m
        c = nb / den  # m
        bu, cu, nbu = b @ u, c @ u, nb @ u  # 3m
        x1x1 = x1 + x1
        out = _zeros((4, 4), r)
        out[0, 1] = out[1, 0] = -(a @ u)  # m
        out[0, 2] = out[2, 0] = nbu
        out[0, 3] = out[3, 0] = nb.sum()
        out[1, 2] = out[2, 1] = x1 * (b @ self._u2)  # m + 1
        out[1, 3] = out[3, 1] = x1 * bu  # 1
        out[2, 2] = -(x1x1 * (c @ self._u2))  # m + 1
        out[2, 3] = out[3, 2] = -(x1x1 * cu)  # 1
        out[3, 3] = -(x1x1 * c.sum())  # 1
        return out

    def residual_cost(self) -> int:
        return 4 * self.M

    def jacobian_cost(self) -> int:
        return 7 * self.M

    def curvature_cost(self) -> int:
        return 12 * self.M + 5
