"""Exact line search for quadratic objectives.

Reference: [nocedal2006] Nocedal & Wright, Numerical Optimization, 2nd ed., 2006,
§3.3, equation (3.25).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from infimum import ops
from infimum.core import Capability, Oracle
from infimum.methods.components.stepsize._base import Step, StepSize

__all__ = ["ExactQuadratic"]


@dataclass(frozen=True)
class ExactQuadratic(StepSize):
    """Minimizer of ``α ↦ f(x + α d)`` for quadratic ``f``: ``α = −gᵀd / dᵀHd``.

    Exact for ``f(x) = ½xᵀAx − bᵀx`` (then ``H = A``, [nocedal2006] (3.25)). For
    other objectives it minimizes the local quadratic model along ``d``, which
    need not decrease ``f``; it is meant for theory tests on quadratics.

    The search fails if ``d`` is not a descent direction or the curvature
    ``dᵀHd`` is not positive.

    Cost: one Hessian call, one ``matvec`` (n²) and two ``dot`` (2n), then, if
    the search succeeds, one scalar ``div`` for ``α`` and the ``axpy`` (n)
    forming the new point.
    """

    requires: ClassVar[Capability] = Capability.HESSIAN

    @property
    def label(self) -> str:
        return "exact"

    def __call__(
        self, oracle: Oracle, x: np.ndarray, f: float, g: np.ndarray, d: np.ndarray
    ) -> Step:
        slope = float(ops.dot(g, d))
        curvature = float(ops.dot(d, ops.matvec(oracle.hess(x), d)))
        if not (slope < 0 and curvature > 0):
            return Step(ok=False, alpha=0.0, x=x)
        alpha = float(ops.div(-slope, curvature))
        return Step(ok=True, alpha=alpha, x=ops.axpy(alpha, d, x))
