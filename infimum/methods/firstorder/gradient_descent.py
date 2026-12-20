"""Gradient descent (steepest descent) with a pluggable step-size rule.

Name and summary:
    Gradient descent. Steps along the negative gradient, the direction of
    steepest descent in the Euclidean norm, with a step length chosen by a
    step-size component (constant, Armijo backtracking, or exact on
    quadratics).

Reference:
    [cauchy1847] for the method. [nocedal2006] Nocedal & Wright, Numerical
    Optimization, 2nd ed., 2006: §2.2 (steepest descent direction), §3.1 and
    Algorithm 3.1 (backtracking line search), §3.3 and Theorem 3.3 (rate of
    convergence).

Problem class and required capabilities:
    Unconstrained, continuously differentiable ``f: ℝⁿ → ℝ``. Requires
    ``VALUE | GRADIENT``, plus whatever the step-size rule requires
    (``ExactQuadratic`` needs ``HESSIAN``).

Algorithm (variable names as in the code)::

    x ← x0;  f ← f(x);  g ← ∇f(x)
    for k = 0, 1, 2, ...:
        if ctx.should_stop(k, f, ‖g‖): return x
        d ← −g
        step ← step_size(x, f, g, d)        # α and x + α d
        if step failed: return x            # LINESEARCH_FAILED
        x ← step.x
        f ← step.f, or f(x) if the rule did not evaluate it
        g ← ∇f(x)

Hyperparameters:
    step: Step-size rule. Default ``Armijo()`` with the [nocedal2006] constants
        (c1 = 1e-4, rho = 0.5, alpha0 = 1); see
        :class:`~infimum.methods.components.stepsize.Armijo`.

Convergence claims:
    * Strongly convex quadratic ``f(x) = ½xᵀAx − bᵀx`` with eigenvalues
      ``0 < λ₁ ≤ … ≤ λₙ`` and ``κ = λₙ/λ₁``, exact line search: linear
      convergence, ``f(x_{k+1}) − f* ≤ ((κ−1)/(κ+1))² (f(x_k) − f*)``
      ([nocedal2006] Theorem 3.3, eq. (3.29)).
    * With a step length satisfying the Wolfe (or, with backtracking, the
      Armijo) conditions and ``∇f`` Lipschitz on a level set bounded below,
      ``‖∇f(x_k)‖ → 0`` ([nocedal2006] Theorem 3.2 and §3.1); the rate can be
      linear with a constant close to 1 when κ is large.

Deviations from the reference:
    * When the step rule does not evaluate ``f`` at the new point
      (constant step, exact step), ``f`` is evaluated anyway, once per
      iteration, to fill the trace and the convergence test. That call is
      charged like any other.
    * Stopping is decided by the benchmark (``ctx.should_stop``), not by
      the method.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from infimum import ops
from infimum.core import Capability, Context, Oracle, Result, Status
from infimum.methods._base import Hyperparameter, Method, MethodInfo, register
from infimum.methods.components.stepsize import Armijo, StepSize

__all__ = ["GradientDescent"]


@register
@dataclass(frozen=True)
class GradientDescent(Method):
    """Gradient descent ``x_{k+1} = x_k − α_k ∇f(x_k)``.

    Trace columns: the standard ones plus ``backtracks`` (rejected trial
    steps per iteration, NaN at row 0). ``x`` is stored when ``n ≤ 10``.

    Args:
        step: Step-size rule (see module docstring).
    """

    step: StepSize = Armijo()

    info = MethodInfo(
        name="Gradient descent",
        category="firstorder",
        requires=Capability.VALUE | Capability.GRADIENT,
        reference="cauchy1847",
        hyperparameters=(
            Hyperparameter(
                name="step",
                meaning="step-size rule",
                source="Armijo backtracking with the nocedal2006 §3.1 constants",
            ),
        ),
    )

    def __post_init__(self) -> None:
        if not isinstance(self.step, StepSize):
            raise TypeError(f"step must be a StepSize, got {type(self.step).__name__}")

    @property
    def required_capabilities(self) -> Capability:
        return self.info.requires | self.step.requires

    @property
    def display_name(self) -> str:
        return f"GD ({self.step.label})"

    def run(self, oracle: Oracle, x0: np.ndarray, ctx: Context) -> Result:
        x = x0
        f = oracle.value(x)
        g = oracle.grad(x)
        grad_norm = float(ops.norm(g))
        ctx.log(k=0, f=f, grad_norm=grad_norm, x=x)
        k = 0
        while True:
            status = ctx.should_stop(k=k, f=f, grad_norm=grad_norm)
            if status is not None:
                return ctx.finish(x=x, f=f, status=status)
            d = -g
            step = self.step(oracle, x, f, g, d)
            if not step.ok:
                return ctx.finish(x=x, f=f, status=Status.LINESEARCH_FAILED)
            # ‖x_new − x‖ = α‖d‖ = α‖g‖: no extra norm needed.
            step_norm = step.alpha * grad_norm
            x = step.x
            f = oracle.value(x) if step.f is None else step.f
            g = oracle.grad(x)
            grad_norm = float(ops.norm(g))
            k += 1
            ctx.log(
                k=k,
                f=f,
                grad_norm=grad_norm,
                step_norm=step_norm,
                alpha=step.alpha,
                x=x,
                backtracks=step.backtracks,
            )
