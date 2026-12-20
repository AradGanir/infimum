"""Gradient descent (steepest descent) with a pluggable step-size rule.

A named preset of the shared line-search loop (D8):
``GradientDescent(step) = LineSearchDescent(SteepestDescent(), step)``.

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
    * The loop is :class:`~infimum.methods.linesearch.LineSearchDescent`;
      see its module for the shared deviations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

from infimum.core import Capability
from infimum.methods._base import Hyperparameter, MethodInfo, register
from infimum.methods.components.direction import Direction, SteepestDescent
from infimum.methods.components.stepsize import Armijo, StepSize
from infimum.methods.linesearch import LineSearchDescent

__all__ = ["GradientDescent"]


@register
@dataclass(frozen=True)
class GradientDescent(LineSearchDescent):
    """Gradient descent ``x_{k+1} = x_k − α_k ∇f(x_k)``.

    The direction is fixed to :class:`SteepestDescent`; only the step rule
    is a hyperparameter, so ``GradientDescent(Armijo())`` and
    ``GradientDescent(step=Constant(0.1))`` work as before the port.

    Trace columns: the standard ones plus ``backtracks`` (rejected trial
    steps per iteration, NaN at row 0). ``x`` is stored when ``n ≤ 10``.

    Args:
        step: Step-size rule (see module docstring).
    """

    direction: Direction = field(default=SteepestDescent(), init=False)
    step: StepSize = Armijo()

    abbreviation: ClassVar[str | None] = "GD"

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
