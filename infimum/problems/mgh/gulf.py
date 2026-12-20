"""Gulf research and development function, MGH problem 11 (n = 3, m = 99).

References: [more1981] problem (11). The starting point and ``m = 99`` follow
the authors' Fortran (TOMS Algorithm 566, ``OBJFCN``/``INITPT``); the paper
allows ``n ≤ m ≤ 100``.
"""

from __future__ import annotations

import numpy as np

from infimum.problems.mgh._base import MGHProblem, _zeros

__all__ = ["GulfResearch"]


class GulfResearch(MGHProblem):
    """``rᵢ = exp(−|yᵢ − x₂|^x₃ / x₁) − tᵢ``, ``tᵢ = i/100``, ``yᵢ = 25 + (−50 ln tᵢ)^(2/3)``.

    Standard start ``x₀ = (5, 2.5, 0.15)``. Published: ``f = 0`` at
    ``(50, 25, 1.5)``. ``f`` is not differentiable where ``x₂ = yᵢ`` for
    some ``i`` (``yᵢ > 25`` for ``i ≤ 99``).
    """

    NUMBER = 11
    SLUG = "gulf"
    M = 99
    X0 = (5.0, 2.5, 0.15)
    X_STAR = (50.0, 25.0, 1.5)
    F_STAR = 0.0
    TAGS = ("nonconvex", "zero-residual")

    def __init__(self, factor: float = 1.0) -> None:
        super().__init__(factor)
        t = np.arange(1, self.M + 1) / 100.0
        self._t = t
        self._y = 25.0 + (-50.0 * np.log(t)) ** (2.0 / 3.0)

    def _parts(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        delta = self._y - x[1]
        a = np.abs(delta)
        z = a ** x[2] / x[0]  # m
        return delta, a, z

    def residual(self, x: np.ndarray) -> np.ndarray:
        _, _, z = self._parts(x)  # m
        return np.exp(-z) - self._t

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        # ∇z = (−z/x₁, −x₃z/δ, z ln|δ|) with δ = y − x₂, and ∇r = −e^{−z} ∇z.
        x1, _, x3 = x
        delta, a, z = self._parts(x)  # m
        ez = np.exp(-z) * z  # m
        return np.stack([ez / x1, x3 * ez / delta, -(ez * np.log(a))], axis=1)  # 4m

    def curvature(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        # ∇²r = e^{−z} (∇z∇zᵀ − ∇²z). With ∇z = z·g, g = (−1/x₁, −x₃/δ, L),
        # L = ln|δ|, one finds ∇²z = z·(g gᵀ + D), D = diag-like correction
        # D₁₁ = g₁², D₂₂ = −x₃/δ², D₂₃ = −1/δ, others 0. Hence
        # S = Σ w (z g gᵀ − g gᵀ − D), w = r e^{−z} z.
        x1, _, x3 = x
        delta, a, z = self._parts(x)  # m
        w = r * np.exp(-z) * z  # 2m
        u = w * z - w  # m
        g1 = -1.0 / x1  # 1
        g2 = -x3 / delta  # m
        g3 = np.log(a)
        inv_d = 1.0 / delta  # m
        wd = w * inv_d  # m
        ug2, ug3 = u * g2, u * g3  # 2m
        out = _zeros((3, 3), r)
        sw = w.sum()
        out[0, 0] = g1 * g1 * (u.sum() - sw)  # 2
        out[0, 1] = out[1, 0] = g1 * ug2.sum()  # 1
        out[0, 2] = out[2, 0] = g1 * ug3.sum()  # 1
        out[1, 1] = ug2 @ g2 + x3 * (wd @ inv_d)  # 2m + 1
        out[1, 2] = out[2, 1] = ug2 @ g3 + wd.sum()  # m
        out[2, 2] = ug3 @ g3  # m
        return out

    def residual_cost(self) -> int:
        return self.M

    def jacobian_cost(self) -> int:
        return 6 * self.M

    def curvature_cost(self) -> int:
        return 13 * self.M + 6
