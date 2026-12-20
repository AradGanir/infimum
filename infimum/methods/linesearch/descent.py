"""Line-search descent: one loop for every direction × step-size combination.

Name and summary:
    Line-search descent. At every iteration a direction component chooses a
    search direction ``d`` and a step-size component chooses ``α``; the
    iterate moves to ``x + α d``. Gradient descent, Newton, modified Newton,
    Newton-CG and quasi-Newton methods are all this loop with a different
    direction (and their usual step rule), so they share iteration,
    stopping, trace logging and status reporting.

Reference:
    [nocedal2006] Nocedal & Wright, Numerical Optimization, 2nd ed., 2006,
    Chapter 3, iteration (3.1) ``x_{k+1} = x_k + α_k p_k``.

Problem class and required capabilities:
    Unconstrained, continuously differentiable ``f: ℝⁿ → ℝ``. Requires
    ``VALUE | GRADIENT``, plus whatever the direction and the step-size rule
    require.

Algorithm (variable names as in the code)::

    x ← x0;  f ← f(x);  g ← ∇f(x)
    state ← direction.start(it)
    for k = 0, 1, 2, ...:
        if ctx.should_stop(k, f, ‖g‖): return x
        search ← direction(state, it)
        if search failed: return x              # DIRECTION_FAILED
        step ← step_size(x, f, g, search.d)     # α and x + α d
        if step failed: return x                # LINESEARCH_FAILED
        x ← step.x
        f ← step.f, or f(x) if the rule did not evaluate it
        g ← step.g, or ∇f(x) if the rule did not evaluate it
        state ← direction.update(state, it_old, it_new, search, step)

Hyperparameters:
    direction: Direction component; see
        :mod:`infimum.methods.components.direction`.
    step: Step-size rule; see :mod:`infimum.methods.components.stepsize`.

Convergence claims:
    Global convergence (Zoutendijk) when every ``d`` is a descent direction
    bounded away from orthogonality to ``−∇f`` and the steps satisfy the
    Wolfe conditions, with ``∇f`` Lipschitz on a level set bounded below
    ([nocedal2006] Theorem 3.2). Rates depend on the direction; each preset
    states its own.

Deviations from the reference:
    * When the step rule does not evaluate ``f`` at the new point (constant
      step, exact step), ``f`` is evaluated anyway, once per iteration, to
      fill the trace and the convergence test. That call is charged. A rule
      that already evaluated ``∇f`` there (Wolfe searches) passes it in
      ``Step.g``, so it is not recomputed.
    * Stopping is decided by the benchmark (``ctx.should_stop``).
    * ``step_norm = α‖d‖`` is computed from ``‖d‖`` (one scalar ``mul``, plus a
      ``norm`` unless the direction already knows ``‖d‖``), not from
      ``‖x_{k+1} − x_k‖``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from infimum import ops
from infimum.core import Capability, Context, Oracle, Result, Status
from infimum.methods._base import Hyperparameter, Method, MethodInfo
from infimum.methods.components.direction import Direction, Iterate
from infimum.methods.components.stepsize import StepSize

__all__ = ["DIRECTION_FAILED", "LineSearchDescent"]

#: Status reported when the direction component fails. Provisional: ``Status``
#: has no dedicated member yet, so this is ``LINESEARCH_FAILED`` until the
#: architect decides on one (e.g. ``Status.DIRECTION_FAILED``). Every
#: direction failure goes through this one name, so switching is a one-line
#: change.
DIRECTION_FAILED = Status.LINESEARCH_FAILED


@dataclass(frozen=True)
class LineSearchDescent(Method):
    """``x_{k+1} = x_k + α_k d_k`` with ``d_k`` from ``direction``, ``α_k`` from ``step``.

    The generic loop is not registered: named presets (subclasses that fix
    the direction and the default step rule, such as
    :class:`~infimum.methods.firstorder.GradientDescent`) are, so that the
    registry, documentation and plots show the method's name.

    Trace columns: the standard ones, ``backtracks`` (rejected trial steps
    per iteration, NaN at row 0), then the direction's ``info`` columns.
    ``x`` is stored when ``n ≤ 10``.

    Subclasses (presets) set :attr:`abbreviation` for the display name
    ``"<abbreviation> (<step label>)"``; by default it is the direction's
    label.

    Args:
        direction: Direction component.
        step: Step-size rule.
    """

    direction: Direction
    step: StepSize

    abbreviation: ClassVar[str | None] = None

    info = MethodInfo(
        name="Line-search descent",
        category="linesearch",
        requires=Capability.VALUE | Capability.GRADIENT,
        reference="nocedal2006",
        hyperparameters=(
            Hyperparameter(name="direction", meaning="search-direction component"),
            Hyperparameter(name="step", meaning="step-size rule"),
        ),
    )

    def __post_init__(self) -> None:
        if not isinstance(self.direction, Direction):
            raise TypeError(f"direction must be a Direction, got {type(self.direction).__name__}")
        if not isinstance(self.step, StepSize):
            raise TypeError(f"step must be a StepSize, got {type(self.step).__name__}")

    @property
    def required_capabilities(self) -> Capability:
        return self.info.requires | self.direction.requires | self.step.requires

    @property
    def display_name(self) -> str:
        name = self.abbreviation if self.abbreviation is not None else self.direction.label
        return f"{name} ({self.step.label})"

    def run(self, oracle: Oracle, x0: np.ndarray, ctx: Context) -> Result:
        x = x0
        f = oracle.value(x)
        g = oracle.grad(x)
        grad_norm = float(ops.norm(g))
        ctx.log(k=0, f=f, grad_norm=grad_norm, x=x)
        it = Iterate(x=x, f=f, g=g, grad_norm=grad_norm)
        state = self.direction.start(oracle, ctx, it)
        k = 0
        while True:
            status = ctx.should_stop(k=k, f=it.f, grad_norm=it.grad_norm)
            if status is not None:
                return ctx.finish(x=it.x, f=it.f, status=status)
            search = self.direction(oracle, ctx, state, it)
            if not search.ok:
                return ctx.finish(x=it.x, f=it.f, status=DIRECTION_FAILED)
            d = search.d
            assert d is not None  # guaranteed by SearchDirection when ok
            step = self.step(oracle, it.x, it.f, it.g, d)
            if not step.ok:
                return ctx.finish(x=it.x, f=it.f, status=Status.LINESEARCH_FAILED)
            d_norm = search.d_norm if search.d_norm is not None else float(ops.norm(d))
            step_norm = float(ops.mul(step.alpha, d_norm))
            x = step.x
            f = oracle.value(x) if step.f is None else step.f
            g = oracle.grad(x) if step.g is None else step.g
            new = Iterate(x=x, f=f, g=g, grad_norm=float(ops.norm(g)))
            state = self.direction.update(oracle, ctx, state, it, new, search, step)
            it = new
            k += 1
            ctx.log(
                k=k,
                f=it.f,
                grad_norm=it.grad_norm,
                step_norm=step_norm,
                alpha=step.alpha,
                x=it.x,
                backtracks=step.backtracks,
                **search.info,
            )
