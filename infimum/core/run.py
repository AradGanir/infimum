"""The ``run`` entry point: wire a method, a problem and a protocol together."""

from __future__ import annotations

from typing import Any

import numpy as np

from infimum.core.capability import Capability
from infimum.core.context import Context, Tolerances
from infimum.core.oracle import Budget, BudgetExhausted, NonFiniteError
from infimum.core.problem import Problem
from infimum.core.result import Result, Status
from infimum.core.stopping import StoppingTest

__all__ = ["IncompatibleProblem", "run"]


class IncompatibleProblem(ValueError):
    """The problem lacks a capability the method requires."""


def run(
    method: Any,
    problem: Problem,
    x0: object | None = None,
    budget: Budget | None = None,
    tolerances: Tolerances | None = None,
    seed: int = 0,
    store_x: bool | None = None,
    stopping: StoppingTest | None = None,
) -> Result:
    """Run ``method`` on ``problem`` under one benchmark protocol.

    The method is any object with ``run(oracle, x0, ctx) -> Result``. If it
    has ``required_capabilities`` (a :class:`Capability`), a problem missing
    any of them is refused. Its display name is ``method.display_name`` if
    present, else its class name.

    Convergence is decided by the benchmark (D11): every ``ctx.should_stop``
    of the root context applies ``stopping`` at the current iterate,
    measured through an oracle that is not charged to the method, and
    ``Result.stop_test`` records which test fired.

    The method runs with the root context active, so all :mod:`infimum.ops`
    work is charged to the run's ledger. If an oracle call would exceed the
    budget (:class:`BudgetExhausted`) or meets a non-finite input or output
    (:class:`NonFiniteError`), the run ends with ``BUDGET_EXHAUSTED`` or
    ``NON_FINITE`` and the Result holds the last logged iterate and value
    (``x0`` and NaN if nothing was logged yet).

    Args:
        method: The method to run.
        problem: The problem to solve.
        x0: Starting point; defaults to ``problem.x0``. Never modified.
        budget: Work limits. Default: unlimited.
        tolerances: Method-level tolerances (``max_iter``, optional absolute
            ``gtol``). Default: :class:`Tolerances()`.
        seed: Seed of ``ctx.rng``.
        store_x: Store iterates in the trace. Default: ``n ≤ 10``.
        stopping: The benchmark's convergence test. Default:
            ``StoppingTest()`` (Moré–Wild if ``f*`` is known, else the
            relative gradient test, ``τ = 1e-6``). Pass
            ``StoppingTest("none")`` for tolerances only.

    Raises:
        IncompatibleProblem: If the problem lacks a required capability.
        ValueError: If ``x0`` does not have shape ``(n,)`` or is not finite,
            or ``stopping`` asks for a test the problem cannot support.
    """
    if not isinstance(problem, Problem):
        raise TypeError(f"problem must be a Problem, got {type(problem).__name__}")
    required = getattr(method, "required_capabilities", Capability.NONE)
    missing = required & ~problem.capabilities
    if missing:
        raise IncompatibleProblem(
            f"{_name(method)} requires {missing} but {problem.id} provides {problem.capabilities}"
        )

    start = problem.x0 if x0 is None else x0
    start = np.array(start, dtype=np.float64)
    if start.shape != (problem.n,):
        raise ValueError(f"x0 must have shape ({problem.n},), got {start.shape}")
    if not np.all(np.isfinite(start)):
        raise ValueError("x0 must be finite")

    ctx = Context.create(
        problem,
        budget=budget,
        tolerances=tolerances,
        seed=seed,
        method=_name(method),
        store_x=store_x,
        stopping=stopping,
        x0=start,
    )
    try:
        with ctx:
            result = method.run(ctx.oracle, start.copy(), ctx)
    except BudgetExhausted:
        return _interrupted(ctx, start, Status.BUDGET_EXHAUSTED)
    except NonFiniteError:
        return _interrupted(ctx, start, Status.NON_FINITE)
    if not isinstance(result, Result):
        raise TypeError(f"{_name(method)}.run returned {type(result).__name__}, not Result")
    return result


def _interrupted(ctx: Context, start: np.ndarray, status: Status) -> Result:
    x = ctx.last_x
    return ctx.finish(x=start if x is None else x, f=ctx.last_f, status=status)


def _name(method: Any) -> str:
    return str(getattr(method, "display_name", type(method).__name__))
