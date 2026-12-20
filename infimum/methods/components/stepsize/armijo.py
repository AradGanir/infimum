"""Backtracking line search with the Armijo sufficient-decrease condition.

Reference: [nocedal2006] Nocedal & Wright, Numerical Optimization, 2nd ed., 2006,
Algorithm 3.1 (backtracking line search) and condition (3.4); [armijo1966].
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from infimum import ops
from infimum.core import NonFiniteError, Oracle
from infimum.methods.components.stepsize._base import Step, StepSize

__all__ = ["Armijo"]


@dataclass(frozen=True)
class Armijo(StepSize):
    """Backtracking until ``f(x + α d) ≤ f(x) + c1 α ∇f(x)ᵀd`` ([nocedal2006] Alg. 3.1).

    Pseudocode::

        slope ← gᵀd                      # must be < 0 (descent direction)
        α ← alpha0
        for backtracks = 0, 1, ..., max_backtracks:
            x_trial ← x + α d
            if f(x_trial) ≤ f + c1 α slope: accept α
            α ← rho α
        fail                              # LINESEARCH_FAILED

    Hyperparameters:
        c1: Sufficient-decrease constant in (0, 1). Default 1e-4, the value
            suggested in [nocedal2006] §3.1 ("say c1 = 10⁻⁴").
        rho: Contraction factor in (0, 1). Default 0.5 (common practice;
            [nocedal2006] Alg. 3.1 leaves it free).
        alpha0: Initial trial step. Default 1, the natural step for Newton
            and quasi-Newton directions ([nocedal2006] §3.1).
        max_backtracks: Rejected trials allowed before failing. Default 50,
            so the smallest trial is ``rho⁵⁰ alpha0`` (≈ 9e-16 for the defaults).

    Deviations from [nocedal2006]: a trial point where the oracle reports a
    non-finite value is rejected like one with insufficient decrease (the
    call is still counted); the search fails after ``max_backtracks``
    rejections, and immediately if ``d`` is not a descent direction.

    Cost: one ``dot`` for the slope, then per trial one ``axpy``, one value
    call and two scalar ``mul`` (``c1·α·slope``), plus one ``mul`` per
    contraction ``α ← rho α``. A search accepting after ``b`` backtracks costs
    ``3b + 2`` ``mul``; a failure after ``max_backtracks = m`` costs
    ``3m + 2``; an ascent direction costs only the ``dot``.
    """

    c1: float = 1e-4
    rho: float = 0.5
    alpha0: float = 1.0
    max_backtracks: int = 50

    def __post_init__(self) -> None:
        if not 0 < self.c1 < 1:
            raise ValueError(f"c1 must be in (0, 1), got {self.c1!r}")
        if not 0 < self.rho < 1:
            raise ValueError(f"rho must be in (0, 1), got {self.rho!r}")
        if not (math.isfinite(self.alpha0) and self.alpha0 > 0):
            raise ValueError(f"alpha0 must be finite and positive, got {self.alpha0!r}")
        if (
            isinstance(self.max_backtracks, bool)
            or not isinstance(self.max_backtracks, (int, np.integer))
            or self.max_backtracks < 0
        ):
            raise ValueError(
                f"max_backtracks must be a non-negative int, got {self.max_backtracks!r}"
            )

    @property
    def label(self) -> str:
        return "Armijo"

    def __call__(
        self, oracle: Oracle, x: np.ndarray, f: float, g: np.ndarray, d: np.ndarray
    ) -> Step:
        slope = float(ops.dot(g, d))
        if not slope < 0:
            return Step(ok=False, alpha=0.0, x=x)
        alpha = float(self.alpha0)
        for backtracks in range(self.max_backtracks + 1):
            x_trial = ops.axpy(alpha, d, x)
            try:
                f_trial = oracle.value(x_trial)
            except NonFiniteError:
                f_trial = math.inf
            # Same association as c1·α·slope, so results match the uncounted form.
            if f_trial <= f + ops.mul(ops.mul(self.c1, alpha), slope):
                return Step(ok=True, alpha=alpha, x=x_trial, f=f_trial, backtracks=backtracks)
            if backtracks < self.max_backtracks:
                alpha = float(ops.mul(alpha, self.rho))
        return Step(ok=False, alpha=alpha, x=x, backtracks=self.max_backtracks + 1)
