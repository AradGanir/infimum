"""Run outcome: :class:`Status` and :class:`Result` (provisional contract)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

__all__ = ["STANDARD_COLUMNS", "Result", "Status"]

#: Trace columns every method's trace has, in this order.
STANDARD_COLUMNS = (
    "k",
    "f",
    "grad_norm",
    "step_norm",
    "alpha",
    "cost_total",
    "n_value",
    "n_grad",
    "n_hess",
    "n_hvp",
    "time",
)


class Status(Enum):
    """Why a run ended.

    Members:
        CONVERGED: The benchmark's convergence test passed.
        MAX_ITER: The iteration limit was reached.
        BUDGET_EXHAUSTED: The cost or oracle-call budget ran out.
        LINESEARCH_FAILED: The line search found no acceptable step.
        NON_FINITE: An iterate, value or gradient was not finite.
    """

    CONVERGED = "converged"
    MAX_ITER = "max_iter"
    BUDGET_EXHAUSTED = "budget_exhausted"
    LINESEARCH_FAILED = "linesearch_failed"
    NON_FINITE = "non_finite"


@dataclass(frozen=True, eq=False)
class Result:
    """Outcome of one run of a method on a problem.

    Attributes:
        x: Final iterate, shape ``(n,)``.
        f: Objective value at ``x`` (NaN if it was never evaluated).
        status: Why the run ended.
        n_iter: Iterations performed (the last trace row's ``k``).
        trace: Equal-length columns, one row per iteration, row 0 = starting
            point. Always holds :data:`STANDARD_COLUMNS`; ``x`` (shape
            ``(K, n)``) when stored; method-specific columns otherwise.
        method: Display name of the method.
        problem_id: The problem's ``id``.
        f_star: Known optimal value, or ``None``.
        x_star: Known minimizer, or ``None``.
        stop_test: For a ``CONVERGED`` run, the test that decided it: the
            benchmark's ``"more_wild"`` or ``"relative_gradient"`` test
            (D11), the method-level ``"gtol"``, or ``"method"`` when the
            method decided by itself. ``None`` for every other status.
    """

    x: np.ndarray
    f: float
    status: Status
    n_iter: int
    trace: dict[str, np.ndarray] = field(repr=False)
    method: str
    problem_id: str
    f_star: float | None = None
    x_star: np.ndarray | None = None
    stop_test: str | None = None
