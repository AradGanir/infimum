"""Box three-dimensional function, MGH problem 12 (n = 3, m = 10).

References: [more1981] problem (12). The starting point and ``m = 10`` follow
the authors' Fortran (TOMS Algorithm 566, ``OBJFCN``/``INITPT``); the paper
allows any ``m ≥ n``.
"""

from __future__ import annotations

import numpy as np

from infimum.problems.mgh._base import MGHProblem, _zeros

__all__ = ["Box3D"]


class Box3D(MGHProblem):
    """``rᵢ = exp(−tᵢx₁) − exp(−tᵢx₂) − x₃(exp(−tᵢ) − exp(−10tᵢ))``, ``tᵢ = 0.1 i``.

    Standard start ``x₀ = (0, 10, 20)``. Published: ``f = 0`` at
    ``(1, 10, 1)``, ``(10, 1, −1)`` and wherever ``x₁ = x₂, x₃ = 0``. The
    stored ``x_star`` is ``(1, 10, 1)``.
    """

    NUMBER = 12
    SLUG = "box3d"
    M = 10
    X0 = (0.0, 10.0, 20.0)
    X_STAR = (1.0, 10.0, 1.0)
    F_STAR = 0.0
    TAGS = ("nonconvex", "zero-residual", "non-isolated-minima")

    def __init__(self, factor: float = 1.0) -> None:
        super().__init__(factor)
        t = 0.1 * np.arange(1, self.M + 1)
        self._t, self._t2 = t, t * t
        self._c = np.exp(-t) - np.exp(-10.0 * t)

    def _exps(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.exp(-self._t * x[0]), np.exp(-self._t * x[1])  # 2m

    def residual(self, x: np.ndarray) -> np.ndarray:
        e1, e2 = self._exps(x)  # 2m
        return e1 - e2 - x[2] * self._c  # m

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        e1, e2 = self._exps(x)  # 2m
        col = (-self._c).astype(e1.dtype)
        return np.stack([-self._t * e1, self._t * e2, col], axis=1)  # 2m

    def curvature(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        # ∇²rᵢ = diag(tᵢ² e^{−tᵢx₁}, −tᵢ² e^{−tᵢx₂}, 0).
        e1, e2 = self._exps(x)  # 2m
        rt = r * self._t2  # m
        out = _zeros((3, 3), r)
        out[0, 0] = rt @ e1  # m
        out[1, 1] = -(rt @ e2)  # m
        return out

    def residual_cost(self) -> int:
        return 3 * self.M

    def jacobian_cost(self) -> int:
        return 4 * self.M

    def curvature_cost(self) -> int:
        return 5 * self.M
