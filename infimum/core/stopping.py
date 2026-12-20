"""Benchmark stopping (decision D11): protocol convergence tests and the
measurement oracle they use.

The benchmark, not the method, decides when a run has converged. It measures
progress through a :class:`MeasurementOracle`: a second oracle on the same
problem with its own call counts and its own cost ledger, so measuring never
changes the method's cost, oracle counts or budget. In particular a
derivative-free method is never billed for the gradients the relative
gradient test evaluates.

Tests (:class:`StoppingTest`), with ``x0`` the run's starting point:

- ``"more_wild"``, when ``f*`` is known: ``f(x) − f* ≤ τ (f(x0) − f*)``,
  the convergence test of [more2009] §2 with the best value found by
  any solver replaced by the known optimal value ``f*``.
- ``"relative_gradient"``, when the problem has gradients:
  ``‖∇f(x)‖₂ ≤ τ ‖∇f(x0)‖₂``.
- ``"auto"`` (default) picks ``"more_wild"`` if ``f*`` is known, else
  ``"relative_gradient"`` if the problem has gradients, else no test.
- ``"none"``: no protocol test; only the method-level
  :class:`~infimum.core.context.Tolerances` apply.

Both tests are relative to the starting point, so they stay reachable when
``|f*|`` or ``‖∇f(x0)‖`` is large, where an absolute gradient tolerance can
sit below the rounding floor of ``f``.
"""

from __future__ import annotations

import math
import numbers
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from infimum import ops
from infimum.core.capability import Capability
from infimum.core.oracle import Oracle
from infimum.core.problem import Problem

__all__ = ["STOPPING_TESTS", "ConvergenceMonitor", "MeasurementOracle", "StoppingTest"]

#: Accepted values of :attr:`StoppingTest.test`.
STOPPING_TESTS = ("auto", "more_wild", "relative_gradient", "none")


@dataclass(frozen=True)
class StoppingTest:
    """The benchmark's convergence test, the same for every method.

    Attributes:
        test: One of :data:`STOPPING_TESTS` (see the module docstring).
        tau: Relative tolerance ``τ``, ``0 ≤ τ < 1``. [more2009] report
            data profiles for ``τ = 10⁻ᵏ``, ``k = 1, 3, 5, 7``.
    """

    test: str = "auto"
    tau: float = 1e-6

    def __post_init__(self) -> None:
        if self.test not in STOPPING_TESTS:
            raise ValueError(f"test must be one of {STOPPING_TESTS}, got {self.test!r}")
        tau = self.tau
        if isinstance(tau, bool) or not isinstance(tau, numbers.Real):
            raise ValueError(f"tau must be a real number, got {tau!r}")
        if not (math.isfinite(tau) and 0 <= tau < 1):
            raise ValueError(f"tau must satisfy 0 <= tau < 1, got {tau!r}")
        object.__setattr__(self, "tau", float(tau))

    def resolve(self, problem: Problem) -> str:
        """The test applied to ``problem``: ``"more_wild"``, ``"relative_gradient"`` or ``"none"``.

        Raises:
            ValueError: If an explicitly requested test cannot be applied
                (``"more_wild"`` without ``f*`` or without values,
                ``"relative_gradient"`` without gradients).
        """
        has_more_wild = problem.f_star is not None and bool(problem.capabilities & Capability.VALUE)
        has_gradient = bool(problem.capabilities & Capability.GRADIENT)
        if self.test == "auto":
            if has_more_wild:
                return "more_wild"
            return "relative_gradient" if has_gradient else "none"
        if self.test == "more_wild" and not has_more_wild:
            raise ValueError(f"{problem.id}: the more_wild test needs a known f* and values")
        if self.test == "relative_gradient" and not has_gradient:
            raise ValueError(f"{problem.id}: the relative_gradient test needs gradients")
        return self.test

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict form, inverse of :meth:`from_dict` (D9)."""
        return {"test": self.test, "tau": self.tau}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StoppingTest:
        """Build from :meth:`to_dict` output; unknown keys raise ``ValueError``."""
        unknown = sorted(set(data) - {"test", "tau"})
        if unknown:
            raise ValueError(f"unknown StoppingTest keys: {unknown}")
        return cls(**dict(data))


class MeasurementOracle(Oracle):
    """An oracle the benchmark uses to measure progress, never charged to the method.

    It validates and counts like :class:`Oracle`, but has no budget, keeps
    its own call counts, and records costs only in its own root ledger
    :attr:`ledger` (named ``"measure"``), whichever ledger is active. Its
    costs never roll up into the run's ledger.
    """

    def __init__(self, problem: Problem) -> None:
        super().__init__(problem, ops.Ledger("measure"), None)

    @property
    def ledger(self) -> ops.Ledger:
        """The measurement ledger (a root: nothing rolls up from or into the run)."""
        return self._ledger

    def _charge(self, op: str, cost: int) -> None:
        # Ledger.add records into this ledger only, bypassing the active one.
        self._ledger.add(op, cost)


class ConvergenceMonitor:
    """Applies a :class:`StoppingTest` to iterates of one run.

    The reference value at ``x0`` (``f(x0)`` or ``‖∇f(x0)‖``) is measured on
    the first :meth:`check`. Each check measures the iterate once; checking
    the same point again reuses the measurement. Measurement uses plain
    numpy, never :mod:`infimum.ops`, so nothing reaches the active ledger.

    Args:
        problem: The run's problem.
        x0: The run's starting point.
        stopping: The test to apply.

    Attributes:
        kind: The resolved test (``"more_wild"``, ``"relative_gradient"``
            or ``"none"``).
        oracle: The :class:`MeasurementOracle`.
        elapsed: Wall-clock seconds spent measuring (excluded from the
            run's ``time`` column).
        last: The last measured quantity (``f(x)`` or ``‖∇f(x)‖``), or NaN.
    """

    def __init__(self, problem: Problem, x0: np.ndarray, stopping: StoppingTest) -> None:
        self.stopping = stopping
        self.kind = stopping.resolve(problem)
        self.oracle = MeasurementOracle(problem)
        self._f_star = problem.f_star
        self._x0 = np.array(x0, dtype=np.float64)
        self._reference: float | None = None
        self._last_x: np.ndarray | None = None
        self.last = math.nan
        self.elapsed = 0.0

    @property
    def reference(self) -> float | None:
        """The measured quantity at ``x0``, or ``None`` before the first check."""
        return self._reference

    def check(self, x: object) -> bool:
        """Whether the test passes at ``x``. Always ``False`` for ``"none"``."""
        if self.kind == "none":
            return False
        xv = np.array(x, dtype=np.float64)
        start = time.perf_counter()
        try:
            if self._reference is None:
                self._reference = self._measure(self._x0)
            if self._last_x is None or not np.array_equal(xv, self._last_x):
                self.last = self._measure(xv)
                self._last_x = xv
        finally:
            self.elapsed += time.perf_counter() - start
        tau = self.stopping.tau
        if self.kind == "more_wild":
            f_star = self._f_star
            assert f_star is not None  # guaranteed by resolve()
            return self.last - f_star <= tau * (self._reference - f_star)
        return self.last <= tau * self._reference

    def _measure(self, x: np.ndarray) -> float:
        if self.kind == "more_wild":
            return self.oracle.value(x)
        return float(np.linalg.norm(self.oracle.grad(x)))
