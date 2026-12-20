"""Meyer function, MGH problem 10 (n = 3, m = 16).

References: [more1981] problem (10). Data and starting point checked against
the authors' Fortran (TOMS Algorithm 566, ``SSQFCN``/``INITPT``).
"""

from __future__ import annotations

import numpy as np

from infimum.problems.mgh._base import MGHProblem, _zeros

__all__ = ["Meyer"]

_Y = (
    34780.0, 28610.0, 23650.0, 19630.0, 16370.0, 13720.0, 11540.0, 9744.0,
    8261.0, 7030.0, 6005.0, 5147.0, 4427.0, 3820.0, 3307.0, 2872.0,
)  # fmt: skip


class Meyer(MGHProblem):
    """``rᵢ = x₁ exp(x₂/(tᵢ + x₃)) − yᵢ``, ``tᵢ = 45 + 5i``.

    Standard start ``x₀ = (0.02, 4000, 250)``. Published: ``f = 87.9458…``.
    ``f_star`` and ``x_star`` are computed here and agree with the printed
    digits. The minimizer's coordinates span six orders of magnitude and the
    Jacobian there is very ill-conditioned.
    """

    NUMBER = 10
    SLUG = "meyer"
    M = 16
    X0 = (0.02, 4000.0, 250.0)
    X_STAR = (0.005609636471028053, 6181.346346286372, 345.2236346241365)
    F_STAR = 87.94585517085112
    TAGS = ("nonconvex", "large-residual", "badly-scaled")

    def __init__(self, factor: float = 1.0) -> None:
        super().__init__(factor)
        self._t = 45.0 + 5.0 * np.arange(1, self.M + 1)
        self._y = np.array(_Y)

    def _parts(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = self._t + x[2]
        return q, np.exp(x[1] / q)  # m

    def residual(self, x: np.ndarray) -> np.ndarray:
        _, e = self._parts(x)  # m
        return x[0] * e - self._y  # m

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        x1, x2, _ = x
        q, e = self._parts(x)  # m
        g = x1 * e / q  # 2m
        return np.stack([e, g, -(x2 * g / q)], axis=1)  # 2m

    def curvature(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        # With qᵢ = tᵢ + x₃, eᵢ = exp(x₂/qᵢ):
        # ∂²r/∂x₁∂x₂ = e/q, ∂²r/∂x₁∂x₃ = −x₂e/q², ∂²r/∂x₂² = x₁e/q²,
        # ∂²r/∂x₂∂x₃ = −x₁e(x₂ + q)/q³, ∂²r/∂x₃² = x₁x₂e(x₂ + 2q)/q⁴.
        x1, x2, _ = x
        q, e = self._parts(x)  # m
        p1 = r * e / q  # 2m
        p2 = p1 / q  # m
        p3 = p2 / q  # m
        p4 = p3 / q  # m
        s1, s2, s3 = p1.sum(), p2.sum(), p3.sum()
        out = _zeros((3, 3), r)
        out[0, 1] = out[1, 0] = s1
        out[0, 2] = out[2, 0] = -(x2 * s2)  # 1
        out[1, 1] = x1 * s2  # 1
        out[1, 2] = out[2, 1] = -(x1 * (x2 * s3 + s2))  # 2
        out[2, 2] = x1 * x2 * (x2 * p4.sum() + 2.0 * s3)  # 4
        return out

    def residual_cost(self) -> int:
        return 2 * self.M

    def jacobian_cost(self) -> int:
        return 5 * self.M

    def curvature_cost(self) -> int:
        return 6 * self.M + 8
