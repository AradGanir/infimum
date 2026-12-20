"""Shared base for the Moré–Garbow–Hillstrom problems: sums of squares.

Every MGH problem is ``f(x) = Σᵢ rᵢ(x)²`` with ``m`` residuals ([more1981]
(3.1)). A subclass gives the residual vector ``r``, its Jacobian ``J`` and the
curvature term ``S = Σᵢ rᵢ ∇²rᵢ``; this base derives

    f = rᵀr,    ∇f = 2 Jᵀr,    ∇²f = 2 (JᵀJ + S).

Keeping ``r`` and ``J`` public lets a Gauss–Newton or Levenberg–Marquardt
method reuse them later without changing the problem.

Declared costs (D2) count every multiplication and division, by constants
included, done on ``x``-dependent values. Transcendental functions (exp, log,
sin, cos, arctan, sqrt, non-integer powers) are not long operations and are
not counted, following the convention :mod:`infimum.ops` uses for square
roots. Doubling is done by addition (``r + r``), which is free. Data that
does not depend on ``x`` (``tᵢ``, ``yᵢ``, ...) is computed once in
``__init__`` and is not charged per call. ``tests/problems/test_mgh.py``
checks every declared count by evaluating the oracles on numbers that count
their own multiplications and divisions.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from infimum.core import Capability, Problem

__all__ = ["MGHProblem"]


class MGHProblem(Problem):
    """A Moré–Garbow–Hillstrom test problem in residual form.

    Subclasses set the class constants below and implement :meth:`residual`,
    :meth:`jacobian`, :meth:`curvature` and their ``*_cost`` methods.

    Args:
        factor: Multiple of the standard starting point, as in [more1981]
            Section 4 (``x₀``, ``10x₀``, ``100x₀``). Any finite nonzero
            float; a factor other than 1 is appended to the id, e.g.
            ``"mgh/beale@10x0"``, so runs from different starts never share
            a problem id.

    Class constants:
        NUMBER: Problem number in [more1981] Section 3.
        SLUG: Id suffix, e.g. ``"beale"`` for ``"mgh/beale"``.
        M: Number of residuals.
        X0: Standard starting point.
        X_STAR: A minimizer, or ``None`` (see the subclass docstring for
            whether it is the published one or computed).
        F_STAR: The optimal value, or ``None``.
        TAGS: Extra tags besides ``"mgh"`` and ``"least-squares"``.
    """

    NUMBER: ClassVar[int]
    SLUG: ClassVar[str]
    M: ClassVar[int]
    X0: ClassVar[tuple[float, ...]]
    X_STAR: ClassVar[tuple[float, ...] | None] = None
    F_STAR: ClassVar[float | None] = None
    TAGS: ClassVar[tuple[str, ...]] = ()

    def __init__(self, factor: float = 1.0) -> None:
        if isinstance(factor, bool) or not isinstance(
            factor, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"factor must be a real number, got {factor!r}")
        factor = float(factor)
        if not np.isfinite(factor) or factor == 0.0:
            raise ValueError(f"factor must be finite and nonzero, got {factor}")
        id = f"mgh/{self.SLUG}" if factor == 1.0 else f"mgh/{self.SLUG}@{factor:g}x0"
        super().__init__(
            id=id,
            n=len(self.X0),
            x0=factor * np.array(self.X0, dtype=np.float64),
            capabilities=Capability.VALUE | Capability.GRADIENT | Capability.HESSIAN,
            x_star=self.X_STAR,
            f_star=self.F_STAR,
            tags=("mgh", "least-squares", *self.TAGS),
            reference="more1981",
        )
        self.factor = factor
        self.m = self.M

    # -- residual form ------------------------------------------------------------

    def residual(self, x: np.ndarray) -> np.ndarray:
        """Residuals ``r(x)``, shape ``(m,)``."""
        raise NotImplementedError

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        """Jacobian ``J(x) = ∂r/∂x``, shape ``(m, n)``."""
        raise NotImplementedError

    def curvature(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        """``S = Σᵢ rᵢ ∇²rᵢ`` at ``x`` given ``r = r(x)``, symmetric ``(n, n)``."""
        raise NotImplementedError

    def residual_cost(self) -> int:
        """Long operations of one :meth:`residual` call."""
        raise NotImplementedError

    def jacobian_cost(self) -> int:
        """Long operations of one :meth:`jacobian` call."""
        raise NotImplementedError

    def curvature_cost(self) -> int:
        """Long operations of one :meth:`curvature` call."""
        raise NotImplementedError

    # -- oracles ------------------------------------------------------------------

    def value(self, x: np.ndarray) -> float:
        r = self.residual(x)
        return float(r @ r)  # m

    def grad(self, x: np.ndarray) -> np.ndarray:
        r = self.residual(x)
        return self.jacobian(x).T @ (r + r)  # mn

    def hess(self, x: np.ndarray) -> np.ndarray:
        r = self.residual(x)
        jac = self.jacobian(x)
        h = jac.T @ jac + self.curvature(x, r)  # mn²
        # Adding the transpose doubles and makes the result exactly symmetric.
        return h + h.T

    def value_cost(self) -> int:
        return self.residual_cost() + self.m

    def grad_cost(self) -> int:
        return self.residual_cost() + self.jacobian_cost() + self.m * self.n

    def hess_cost(self) -> int:
        return (
            self.residual_cost()
            + self.jacobian_cost()
            + self.curvature_cost()
            + self.m * self.n * self.n
        )

    def __repr__(self) -> str:
        args = "" if self.factor == 1.0 else f"factor={self.factor:g}"
        return f"{type(self).__name__}({args})"


def _zeros(shape: tuple[int, ...], like: np.ndarray) -> np.ndarray:
    """Zeros with ``like``'s dtype, so the cost-counting tests can trace them."""
    return np.zeros(shape, dtype=like.dtype)
