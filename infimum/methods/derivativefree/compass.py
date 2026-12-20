"""Compass search (coordinate search), the simplest generating set search.

Name and summary:
    Compass search. Polls the 2n points ``x ± Δ eᵢ`` and moves to the first
    one with a lower value; when none is lower, contracts the step length
    ``Δ``. Stops when ``Δ`` falls below a tolerance. Uses objective values
    only.

Reference:
    [kolda2003] Kolda, Lewis & Torczon, Optimization by direct search: new
    perspectives on some classical and modern methods, SIAM Review 45(3),
    2003: §1.1 (compass search), §3 (generating set search, its
    convergence analysis and the step-length stopping test).

Problem class and required capabilities:
    Unconstrained ``f: ℝⁿ → ℝ``; the convergence theory assumes ``f``
    continuously differentiable. Requires ``VALUE`` only.

Algorithm (variable names as in the code)::

    x ← x0;  f ← f(x);  delta ← delta0
    D = (e₁, …, eₙ, −e₁, …, −eₙ)
    for k = 0, 1, 2, ...:
        if ctx.should_stop(k, f): return x
        if delta < delta_tol: return x                   # STEP_TOLERANCE
        for d in D:                                      # poll, in order
            ft ← f(x + delta·d)
            if ft < f: x ← x + delta·d; f ← ft; break     # success
        if success: delta ← phi·delta
        else:       delta ← theta·delta

Hyperparameters:
    delta0: Initial step length, absolute. Default 1.0, chosen here (the
        problem's natural scale is unknown to the method).
    theta: Contraction factor on unsuccessful polls, in (0, 1). Default ½,
        the halving of [kolda2003] §1.1.
    phi: Expansion factor on successful polls, ≥ 1. Default 1 (classic
        compass search keeps Δ on success, [kolda2003] §1.1; φ > 1 is
        allowed by the generating set search framework of §3).
    delta_tol: Stop when ``delta < delta_tol``. Default 1e-8, chosen here
        (≈ √ε; the gradient bound below makes ‖∇f‖ of order ``delta``).

Convergence claims:
    * ``f`` continuously differentiable with bounded level set
      ``{x : f(x) ≤ f(x0)}``: the step lengths of the unsuccessful
      iterations go to 0 and ``liminf ‖∇f(x_k)‖ = 0`` ([kolda2003] §3).
    * If moreover ``∇f`` is Lipschitz with constant M, at every
      unsuccessful iteration ``‖∇f(x_k)‖ ≤ √n · M · Δ_k / 2``: the
      ``±eᵢ`` have cosine measure ``1/√n`` ([kolda2003] §3). So stopping on
      ``Δ`` is a stopping test on ``‖∇f‖``, with constant ``√n·M/2``.
    * In floating point, with values computed to within ``e_f``, a failed
      poll only gives ``|∂ᵢf(x_k)| ≤ M·Δ_k/2 + 2·e_f/Δ_k``: below
      ``Δ ≈ 2√(e_f/M)`` the comparisons are decided by rounding, and further
      contractions buy no accuracy (the default ``delta_tol`` is at or below
      that level for ``|f| ≈ 1``, so the last few polls are of this kind).
    * Linear (or slower) local convergence; in the worst case Δ is halved
      for every ~log₂(Δ₀/Δ_tol) unsuccessful polls of 2n values each.

Deviations from the reference:
    * The poll order is fixed: ``+e₁, …, +eₙ, −e₁, …, −eₙ`` (the reference
      leaves it open), and polling is opportunistic (stops at the first
      decrease), with simple decrease ``ft < f``.
    * Stopping: the benchmark (``ctx.should_stop``) is asked first; the
      ``delta`` test only ends the run with ``STEP_TOLERANCE``.
      ``grad_norm`` and ``alpha`` are NaN in the trace; ``step_norm`` is
      the nominal step ``delta`` on success and 0 otherwise.
    * Cost: a trial point changes one coordinate by ``±delta``, an
      addition, so polling costs only value calls; updating ``delta``
      costs 1 ``ops.mul``, skipped when the factor is exactly 1 (nothing
      to compute).
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

import numpy as np

from infimum import ops
from infimum.core import Capability, Context, Oracle, Result, Status
from infimum.methods._base import Hyperparameter, Method, MethodInfo, register

__all__ = ["CompassSearch"]


def _real(value: object, name: str) -> float:
    if not (isinstance(value, numbers.Real) and not isinstance(value, bool)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


@register
@dataclass(frozen=True)
class CompassSearch(Method):
    """Compass search with step contraction and optional expansion.

    Trace columns: the standard ones (``grad_norm`` and ``alpha`` are NaN),
    plus ``delta`` (step length after the iteration's update; ``delta0`` at
    row 0) and ``success`` (whether the poll found a decrease; NaN at row 0).
    """

    delta0: float = 1.0
    theta: float = 0.5
    phi: float = 1.0
    delta_tol: float = 1e-8

    info = MethodInfo(
        name="Compass search",
        category="derivativefree",
        requires=Capability.VALUE,
        reference="kolda2003",
        hyperparameters=(
            Hyperparameter(
                name="delta0",
                meaning="initial step length (absolute)",
                source="chosen here",
                range=(1e-3, 1e2),
            ),
            Hyperparameter(
                name="theta",
                meaning="step contraction factor after an unsuccessful poll",
                source="kolda2003 §1.1 (halving)",
                range=(0.1, 0.9),
            ),
            Hyperparameter(
                name="phi",
                meaning="step expansion factor after a successful poll",
                source="kolda2003 §1.1 (no expansion)",
                range=(1.0, 3.0),
            ),
            Hyperparameter(
                name="delta_tol",
                meaning="stop when the step length falls below this",
                source="chosen here (≈ √ε)",
                range=(1e-12, 1e-3),
            ),
        ),
    )

    def __post_init__(self) -> None:
        if _real(self.delta0, "delta0") <= 0:
            raise ValueError(f"delta0 must be positive, got {self.delta0!r}")
        if not 0 < _real(self.theta, "theta") < 1:
            raise ValueError(f"theta must be in (0, 1), got {self.theta!r}")
        if _real(self.phi, "phi") < 1:
            raise ValueError(f"phi must be >= 1, got {self.phi!r}")
        if _real(self.delta_tol, "delta_tol") <= 0:
            raise ValueError(f"delta_tol must be positive, got {self.delta_tol!r}")

    def run(self, oracle: Oracle, x0: np.ndarray, ctx: Context) -> Result:
        n = oracle.n
        x = x0
        f = oracle.value(x)
        delta = float(self.delta0)
        ctx.log(k=0, f=f, x=x, delta=delta)
        k = 0
        while True:
            status = ctx.should_stop(k=k, f=f)
            if status is not None:
                return ctx.finish(x=x, f=f, status=status)
            if delta < self.delta_tol:
                return ctx.finish(x=x, f=f, status=Status.STEP_TOLERANCE)

            success = False
            for j in range(2 * n):
                trial = x.copy()
                trial[j % n] += delta if j < n else -delta
                ft = oracle.value(trial)
                if ft < f:
                    x, f, success = trial, ft, True
                    break

            step_norm = delta if success else 0.0
            factor = self.phi if success else self.theta
            if factor != 1.0:
                delta = float(ops.mul(factor, delta))
            k += 1
            ctx.log(k=k, f=f, x=x, step_norm=step_norm, delta=delta, success=success)
