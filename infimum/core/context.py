"""Context: the only channel between a running method and the outside world.

A context owns the run's cost ledger, clock, seeded random generator and
trace rows. Methods record iterations with :meth:`Context.log`, ask
:meth:`Context.should_stop` whether the benchmark's tolerances or budget
end the run, open nested contexts for inner solves with
:meth:`Context.child`, and build their :class:`Result` with
:meth:`Context.finish`.
"""

from __future__ import annotations

import math
import numbers
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from infimum import ops
from infimum.core.oracle import Budget, Oracle
from infimum.core.problem import Problem
from infimum.core.result import STANDARD_COLUMNS, Result, Status
from infimum.core.stopping import ConvergenceMonitor, StoppingTest

__all__ = ["AUTO_COLUMNS", "Context", "RowCallback", "Tolerances"]

#: Optional per-row callback (D9): receives a copy of every trace row the
#: root context logs, as ``{column: value}`` (``x`` included when stored).
RowCallback = Callable[[dict[str, object]], None]

#: Columns :meth:`Context.log` fills itself; methods must not pass them.
AUTO_COLUMNS = ("cost_total", "n_value", "n_grad", "n_hess", "n_hvp", "time")

_INT_COLUMNS = frozenset({"k", "cost_total", "n_value", "n_grad", "n_hess", "n_hvp"})

#: Default dimension up to which iterates are stored in the trace.
STORE_X_MAX_N = 10


@dataclass(frozen=True)
class Tolerances:
    """Method-level stopping tolerances, the same for every method.

    The benchmark's convergence test is the
    :class:`~infimum.core.stopping.StoppingTest` (D11); these tolerances
    apply in addition to it.

    Attributes:
        gtol: If set, also converged when ``‖∇f(x)‖₂ ≤ gtol`` (absolute,
            on the gradient norm the method reports). Default ``None``: no
            absolute test, since it can sit below the rounding floor of
            ``f`` (D11).
        max_iter: Stop after this many iterations.
    """

    gtol: float | None = None
    max_iter: int = 1000

    def __post_init__(self) -> None:
        if self.gtol is not None and not (
            isinstance(self.gtol, numbers.Real) and self.gtol >= 0 and math.isfinite(self.gtol)
        ):
            raise ValueError(f"gtol must be a finite non-negative number, got {self.gtol!r}")
        if (
            isinstance(self.max_iter, bool)
            or not isinstance(self.max_iter, (int, np.integer))
            or self.max_iter < 0
        ):
            raise ValueError(f"max_iter must be a non-negative int, got {self.max_iter!r}")


class _Run:
    """State shared by a root context and all its descendants."""

    def __init__(
        self,
        problem: Problem,
        oracle: Oracle,
        ledger: ops.Ledger,
        tolerances: Tolerances,
        method: str,
        store_x: bool,
        monitor: ConvergenceMonitor,
        on_row: RowCallback | None = None,
    ) -> None:
        self.problem = problem
        self.oracle = oracle
        self.ledger = ledger
        self.tolerances = tolerances
        self.method = method
        self.store_x = store_x
        self.monitor = monitor
        # Name of the benchmark test that last returned CONVERGED, if any.
        self.fired: str | None = None
        self.on_row = on_row
        self.start = time.perf_counter()

    def elapsed(self) -> float:
        """Seconds since the start, without the time spent measuring (D11)."""
        return time.perf_counter() - self.start - self.monitor.elapsed


class Context:
    """Ledger, clock, rng and trace of one run (or of one nested solve).

    Create the root context with :meth:`Context.create` (the runner does
    this); create nested ones with :meth:`child`. Activate a context with
    ``with ctx:`` so that :mod:`infimum.ops` work inside is charged to its
    ledger; the runner activates the root context around ``method.run``.

    Attributes:
        name: Label of this context (``"root"`` for the run itself).
        ledger: Cost ledger; a child's rolls up into its parent's.
        rng: Seeded ``numpy.random.Generator``. Children get independent
            streams spawned from the parent's seed, in creation order.
        oracle: The run's oracle (shared by all contexts of the run).
    """

    def __init__(self, _run: _Run, name: str, ledger: ops.Ledger, seed: np.random.SeedSequence):
        self._run = _run
        self.name = name
        self.ledger = ledger
        self._seed = seed
        self.rng = np.random.default_rng(seed)
        self._rows: list[dict[str, object]] = []
        self._columns: dict[str, None] = {}
        self._last_x: np.ndarray | None = None
        self._last_f = math.nan
        self._is_root = False
        self.children: list[Context] = []

    @classmethod
    def create(
        cls,
        problem: Problem,
        *,
        budget: Budget | None = None,
        tolerances: Tolerances | None = None,
        seed: int = 0,
        method: str = "",
        store_x: bool | None = None,
        stopping: StoppingTest | None = None,
        x0: object | None = None,
        on_row: RowCallback | None = None,
    ) -> Context:
        """Create the root context of a run, with a fresh ledger and oracle.

        Args:
            problem: The problem being solved.
            budget: Work limits, enforced by the oracle and :meth:`should_stop`.
            tolerances: Method-level tolerances for :meth:`should_stop`.
            seed: Seed of :attr:`rng`.
            method: Display name of the method, copied into the Result.
            store_x: Store iterates in the trace. Default: ``n ≤ 10``.
            stopping: The benchmark's convergence test (D11), applied by
                :meth:`should_stop` of the root context. Default:
                ``StoppingTest()``.
            x0: The run's starting point, the reference of the convergence
                test. Default: ``problem.x0``.
            on_row: Optional callback for live runs (D9), called with a copy
                of each row the root context logs, right after it is
                recorded. Rows of child contexts are not passed. Exceptions
                it raises propagate to the caller.

        Raises:
            ValueError: If ``stopping`` explicitly asks for a test the
                problem cannot support.
        """
        if on_row is not None and not callable(on_row):
            raise TypeError(f"on_row must be callable, got {type(on_row).__name__}")
        if stopping is None:
            stopping = StoppingTest()
        if not isinstance(stopping, StoppingTest):
            raise TypeError(f"stopping must be a StoppingTest, got {type(stopping).__name__}")
        monitor = ConvergenceMonitor(problem, problem.x0 if x0 is None else x0, stopping)
        ledger = ops.Ledger("root")
        oracle = Oracle(problem, ledger, budget)
        if store_x is None:
            store_x = problem.n <= STORE_X_MAX_N
        run = _Run(
            problem,
            oracle,
            ledger,
            Tolerances() if tolerances is None else tolerances,
            method,
            bool(store_x),
            monitor,
            on_row,
        )
        root = cls(run, "root", ledger, np.random.SeedSequence(seed))
        root._is_root = True
        return root

    # -- tree and activation -----------------------------------------------------

    @property
    def oracle(self) -> Oracle:
        return self._run.oracle

    @property
    def tolerances(self) -> Tolerances:
        return self._run.tolerances

    @property
    def stopping(self) -> StoppingTest:
        """The benchmark's convergence test (D11)."""
        return self._run.monitor.stopping

    @property
    def measurement(self) -> ConvergenceMonitor:
        """The run's convergence monitor; its ``oracle`` holds the measurement
        counts and ledger, which never mix with the method's."""
        return self._run.monitor

    @property
    def store_x(self) -> bool:
        """Whether :meth:`log` keeps iterates in the trace."""
        return self._run.store_x

    def child(self, name: str) -> Context:
        """Return a nested context whose ledger rolls up into this one's.

        Use it for an inner solve: ``with ctx.child("inner") as inner: ...``.
        The child has its own trace rows (kept in :attr:`children`) and its
        own random stream.
        """
        node = Context(self._run, name, self.ledger.child(name), self._seed.spawn(1)[0])
        self.children.append(node)
        return node

    def __enter__(self) -> Context:
        self.ledger.__enter__()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.ledger.__exit__(*exc_info)

    # -- logging -----------------------------------------------------------------

    def log(self, **fields: object) -> None:
        """Append one trace row.

        ``k`` (int) and ``f`` are required. Pass the other standard columns
        that apply (``grad_norm``, ``step_norm``, ``alpha``); missing ones
        become NaN. ``x`` is the current iterate: it is kept for the Result
        and stored in the trace only if :attr:`store_x`. Any other keyword is
        a method-specific scalar column. :data:`AUTO_COLUMNS` are filled
        here from the run's ledger, oracle counts and clock.
        """
        reserved = sorted(set(fields) & set(AUTO_COLUMNS))
        if reserved:
            raise ValueError(f"log: {reserved} are filled automatically, do not pass them")
        if "k" not in fields or "f" not in fields:
            raise ValueError("log: k and f are required")
        k = fields["k"]
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 0:
            raise ValueError(f"log: k must be a non-negative int, got {k!r}")

        row: dict[str, object] = {}
        for key, value in fields.items():
            if key == "x":
                x = np.array(value, dtype=np.float64)
                n = self._run.problem.n
                if x.shape != (n,):
                    raise ValueError(f"log: x must have shape ({n},), got {x.shape}")
                self._last_x = x
                if self.store_x:
                    row["x"] = x
                continue
            if not isinstance(value, (numbers.Real, np.bool_)) or isinstance(value, np.ndarray):
                raise TypeError(f"log: {key} must be a real scalar, got {type(value).__name__}")
            row[key] = value
        self._last_f = float(row["f"])  # type: ignore[arg-type]

        oracle = self._run.oracle
        row["cost_total"] = self._run.ledger.total
        row["n_value"] = oracle.n_value
        row["n_grad"] = oracle.n_grad
        row["n_hess"] = oracle.n_hess
        row["n_hvp"] = oracle.n_hvp
        row["time"] = self._run.elapsed()
        for key in row:
            self._columns.setdefault(key, None)
        self._rows.append(row)
        on_row = self._run.on_row
        if on_row is not None and self.ledger is self._run.ledger:
            on_row({key: v.copy() if key == "x" else v for key, v in row.items()})

    # -- stopping ----------------------------------------------------------------

    def should_stop(
        self,
        *,
        k: int,
        f: float | None = None,
        grad_norm: float | None = None,
        x: object | None = None,
    ) -> Status | None:
        """Apply the benchmark's tests, tolerances and budget at iteration ``k``.

        Checked in this order: a non-finite ``f`` or ``grad_norm`` gives
        ``NON_FINITE``; ``grad_norm ≤ gtol`` (if ``gtol`` is set) gives
        ``CONVERGED``; on the root context, the benchmark's
        :class:`~infimum.core.stopping.StoppingTest` passing at the current
        iterate gives ``CONVERGED``; ``k ≥ max_iter`` gives ``MAX_ITER``; a
        spent cost or call budget gives ``BUDGET_EXHAUSTED``. Returns
        ``None`` to continue.

        The current iterate is ``x`` if given, else the last ``x`` passed to
        :meth:`log`; with neither, the benchmark test is skipped. It is
        measured through the measurement oracle, never charged to the
        method. Nested contexts (inner solves) skip the benchmark test: their
        iterates are not iterates of the run.
        """
        for value in (f, grad_norm):
            if value is not None and not math.isfinite(value):
                return Status.NON_FINITE
        tol = self._run.tolerances
        if tol.gtol is not None and grad_norm is not None and grad_norm <= tol.gtol:
            if self._is_root:
                self._run.fired = "gtol"
            return Status.CONVERGED
        if self._is_root:
            point = self._last_x if x is None else x
            if point is not None and self._run.monitor.check(point):
                self._run.fired = self._run.monitor.kind
                return Status.CONVERGED
        if k >= tol.max_iter:
            return Status.MAX_ITER
        budget = self._run.oracle.budget
        if budget.max_cost is not None and self._run.ledger.total >= budget.max_cost:
            return Status.BUDGET_EXHAUSTED
        if budget.max_calls is not None and self._run.oracle.n_calls >= budget.max_calls:
            return Status.BUDGET_EXHAUSTED
        return None

    # -- results -----------------------------------------------------------------

    @property
    def last_x(self) -> np.ndarray | None:
        """Iterate of the last :meth:`log` call that passed ``x``, or ``None``."""
        return None if self._last_x is None else self._last_x.copy()

    @property
    def last_f(self) -> float:
        """``f`` of the last logged row (NaN before the first)."""
        return self._last_f

    def trace(self) -> dict[str, np.ndarray]:
        """The logged rows as equal-length columns.

        Always holds :data:`~infimum.core.result.STANDARD_COLUMNS`, then the
        method's own columns in first-logged order, then ``x`` if stored.
        Integer columns are int64; a column missing from some rows is
        float64 with NaN there.
        """
        rows = self._rows
        names = list(STANDARD_COLUMNS)
        names += [c for c in self._columns if c not in STANDARD_COLUMNS and c != "x"]
        out: dict[str, np.ndarray] = {}
        for name in names:
            values = [row.get(name) for row in rows]
            out[name] = _column(name, values)
        if self.store_x:
            n = self._run.problem.n
            xs = np.full((len(rows), n), np.nan)
            for i, row in enumerate(rows):
                if "x" in row:
                    xs[i] = row["x"]
            out["x"] = xs
        return out

    def finish(self, *, x: object, f: float, status: Status) -> Result:
        """Build the Result of this context's run from its logged rows.

        ``Result.stop_test`` names the test behind a ``CONVERGED`` status:
        the benchmark test or ``"gtol"`` that fired in :meth:`should_stop`
        of the root context, else ``"method"`` (the method decided). It is
        ``None`` for every other status.
        """
        if not isinstance(status, Status):
            raise TypeError(f"status must be a Status, got {status!r}")
        problem = self._run.problem
        x = np.array(x, dtype=np.float64)
        if x.shape != (problem.n,):
            raise ValueError(f"finish: x must have shape ({problem.n},), got {x.shape}")
        trace = self.trace()
        n_iter = int(trace["k"][-1]) if len(trace["k"]) else 0
        stop_test = None
        if status is Status.CONVERGED:
            fired = self._run.fired if self._is_root else None
            stop_test = "method" if fired is None else fired
        return Result(
            x=x,
            f=float(f),
            status=status,
            n_iter=n_iter,
            trace=trace,
            method=self._run.method,
            problem_id=problem.id,
            f_star=problem.f_star,
            x_star=None if problem.x_star is None else problem.x_star.copy(),
            stop_test=stop_test,
        )


def _column(name: str, values: list[object]) -> np.ndarray:
    present = [v for v in values if v is not None]
    complete = len(present) == len(values)
    if name in _INT_COLUMNS and complete:
        return np.array(values, dtype=np.int64)
    if (
        complete
        and present
        and name not in STANDARD_COLUMNS
        and all(isinstance(v, (bool, np.bool_)) for v in present)
    ):
        return np.array(values, dtype=np.bool_)
    if (
        complete
        and present
        and name not in STANDARD_COLUMNS
        and all(
            isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))
            for v in present
        )
    ):
        return np.array(values, dtype=np.int64)
    return np.array([math.nan if v is None else float(v) for v in values], dtype=np.float64)
