"""Biggs EXP6 function, MGH problem 18 (n = 6, m = 13).

References: [more1981] problem (18). The starting point and ``m = 13``
follow the authors' Fortran (TOMS Algorithm 566, ``OBJFCN``/``INITPT``); the
paper allows any ``m ≥ n``.
"""

from __future__ import annotations

import numpy as np

from infimum.problems.mgh._base import MGHProblem, _zeros

__all__ = ["BiggsEXP6"]


class BiggsEXP6(MGHProblem):
    """``rᵢ = x₃e^{−tᵢx₁} − x₄e^{−tᵢx₂} + x₆e^{−tᵢx₅} − yᵢ``, ``tᵢ = 0.1 i``.

    ``yᵢ = e^{−tᵢ} − 5e^{−10tᵢ} + 3e^{−4tᵢ}``, so ``f = 0`` at
    ``(1, 10, 1, 5, 4, 3)`` (stored as ``x_star``) for every ``m``, and at
    ``(4, 10, 3, 5, 1, 1)`` (the same model with terms 1 and 3 swapped).
    Standard start ``x₀ = (1, 2, 1, 1, 1, 1)``. [more1981] reports only
    ``f = 5.65565…·10⁻³`` for ``m = 13``: the best two-exponential fit, a
    non-isolated critical point on the set ``x₁ = x₅``, ``x₃ + x₆ = 2.326…``,
    where methods started from ``x₀`` may stop.
    """

    NUMBER = 18
    SLUG = "biggs-exp6"
    M = 13
    X0 = (1.0, 2.0, 1.0, 1.0, 1.0, 1.0)
    X_STAR = (1.0, 10.0, 1.0, 5.0, 4.0, 3.0)
    F_STAR = 0.0
    TAGS = ("nonconvex", "zero-residual", "local-minima")

    def __init__(self, factor: float = 1.0) -> None:
        super().__init__(factor)
        t = 0.1 * np.arange(1, self.M + 1)
        self._t, self._t2 = t, t * t
        self._y = np.exp(-t) - 5.0 * np.exp(-10.0 * t) + 3.0 * np.exp(-4.0 * t)

    def _exps(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = self._t
        return np.exp(-t * x[0]), np.exp(-t * x[1]), np.exp(-t * x[4])  # 3m

    def residual(self, x: np.ndarray) -> np.ndarray:
        e1, e2, e5 = self._exps(x)  # 3m
        return x[2] * e1 - x[3] * e2 + x[5] * e5 - self._y  # 3m

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        e1, e2, e5 = self._exps(x)  # 3m
        t = self._t
        return np.stack(
            [-(x[2] * t) * e1, (x[3] * t) * e2, e1, -e2, -(x[5] * t) * e5, e5], axis=1
        )  # 6m (xₖtᵢ are vectors)

    def curvature(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        # Nonzero second derivatives: ∂²/∂x₁² = x₃t²e₁, ∂²/∂x₁∂x₃ = −te₁,
        # ∂²/∂x₂² = −x₄t²e₂, ∂²/∂x₂∂x₄ = te₂, ∂²/∂x₅² = x₆t²e₅, ∂²/∂x₅∂x₆ = −te₅.
        e1, e2, e5 = self._exps(x)  # 3m
        p1, p2, p5 = r * e1, r * e2, r * e5  # 3m
        t, t2 = self._t, self._t2
        out = _zeros((6, 6), r)
        out[0, 0] = x[2] * (p1 @ t2)  # m + 1
        out[0, 2] = out[2, 0] = -(p1 @ t)  # m
        out[1, 1] = -(x[3] * (p2 @ t2))  # m + 1
        out[1, 3] = out[3, 1] = p2 @ t  # m
        out[4, 4] = x[5] * (p5 @ t2)  # m + 1
        out[4, 5] = out[5, 4] = -(p5 @ t)  # m
        return out

    def residual_cost(self) -> int:
        return 6 * self.M

    def jacobian_cost(self) -> int:
        return 9 * self.M

    def curvature_cost(self) -> int:
        return 12 * self.M + 3
