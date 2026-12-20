"""Oracle: the only way a method touches a problem.

The oracle counts calls per kind, charges each call's declared cost to a
cost ledger through :func:`infimum.ops.record`, checks shapes and finiteness,
and enforces the run's :class:`Budget`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from infimum import ops
from infimum.core.capability import Capability
from infimum.core.problem import Problem

__all__ = [
    "Budget",
    "BudgetExhausted",
    "MissingCapability",
    "NonFiniteError",
    "Oracle",
]

_KINDS = ("value", "grad", "hess", "hvp")
_REQUIRED = {
    "value": Capability.VALUE,
    "grad": Capability.GRADIENT,
    "hess": Capability.HESSIAN,
    "hvp": Capability.HVP,
}


class BudgetExhausted(Exception):
    """An oracle call would exceed the run's budget. The call was not made."""


class NonFiniteError(ArithmeticError):
    """An oracle input or output was not finite (NaN or ±inf)."""


class MissingCapability(Exception):
    """An oracle kind was requested that the problem does not provide."""


@dataclass(frozen=True)
class Budget:
    """Limits on the work of one run. ``None`` means unlimited.

    Attributes:
        max_cost: Maximum total long operations (oracle costs plus all
            :mod:`infimum.ops` work) in the run's ledger.
        max_calls: Maximum number of oracle calls of all kinds together.
    """

    max_cost: int | None = None
    max_calls: int | None = None

    def __post_init__(self) -> None:
        for name in ("max_cost", "max_calls"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f"{name} must be a non-negative int or None, got {value!r}")


class Oracle:
    """Counted, validated, budgeted access to a :class:`Problem`.

    Each call:

    1. checks that the problem has the capability, and that ``x`` (and the
       direction ``v`` of :meth:`hvp`) is a finite real vector of length
       ``n`` (a wrong shape raises ``ValueError``, a non-finite entry
       :class:`NonFiniteError`);
    2. checks the budget *before* evaluating: if the call would bring the
       oracle-call count above ``max_calls``, or the ledger total plus the
       call's declared cost above ``max_cost``, it raises
       :class:`BudgetExhausted` and nothing is evaluated or charged;
    3. evaluates the problem on read-only float64 copies of its inputs, so
       neither side can modify the other's arrays;
    4. counts the call and records its declared cost as ``"oracle.<kind>"``;
    5. checks the output's shape and finiteness (non-finite raises
       :class:`NonFiniteError`; the call is still counted and charged,
       because the work was done).

    Costs go to the active ledger if it descends from ``ledger`` (so an
    inner solve run under a child ledger is charged there and rolls up), and
    to ``ledger`` itself otherwise.

    Args:
        problem: The problem to wrap.
        ledger: The run's root cost ledger.
        budget: Limits enforced on every call.
    """

    def __init__(self, problem: Problem, ledger: ops.Ledger, budget: Budget | None = None) -> None:
        if not isinstance(problem, Problem):
            raise TypeError(f"problem must be a Problem, got {type(problem).__name__}")
        self._problem = problem
        self._ledger = ledger
        self._budget = Budget() if budget is None else budget
        self._counts = dict.fromkeys(_KINDS, 0)

    # -- metadata visible to methods ---------------------------------------------

    @property
    def n(self) -> int:
        """Dimension of the problem."""
        return self._problem.n

    @property
    def capabilities(self) -> Capability:
        """Oracles the problem provides."""
        return self._problem.capabilities

    @property
    def budget(self) -> Budget:
        return self._budget

    # -- counts ------------------------------------------------------------------

    @property
    def n_value(self) -> int:
        return self._counts["value"]

    @property
    def n_grad(self) -> int:
        return self._counts["grad"]

    @property
    def n_hess(self) -> int:
        return self._counts["hess"]

    @property
    def n_hvp(self) -> int:
        return self._counts["hvp"]

    @property
    def n_calls(self) -> int:
        """Oracle calls of all kinds."""
        return sum(self._counts.values())

    # -- oracles -----------------------------------------------------------------

    def value(self, x: object) -> float:
        """Objective value ``f(x)``."""
        out = self._call("value", x)
        arr = np.asarray(out, dtype=np.float64)
        if arr.shape != ():
            raise ValueError(f"{self._problem.id}: value returned shape {arr.shape}, expected ()")
        self._check_finite(arr, "value")
        return float(arr)

    def grad(self, x: object) -> np.ndarray:
        """Gradient ``∇f(x)``, a new array of shape ``(n,)``."""
        return self._array_out("grad", x, (self.n,))

    def hess(self, x: object) -> np.ndarray:
        """Hessian ``∇²f(x)``, a new array of shape ``(n, n)``."""
        return self._array_out("hess", x, (self.n, self.n))

    def hvp(self, x: object, v: object) -> np.ndarray:
        """Hessian–vector product ``∇²f(x) v``, a new array of shape ``(n,)``.

        Counted as one ``hvp`` call (``n_hvp``), never as a Hessian call,
        and charged the problem's declared ``hvp_cost()``.
        """
        return self._array_out("hvp", x, (self.n,), v)

    # -- internals ---------------------------------------------------------------

    def _array_out(self, kind: str, x: object, shape: tuple[int, ...], *args: object) -> np.ndarray:
        out = np.array(self._call(kind, x, *args), dtype=np.float64)
        if out.shape != shape:
            raise ValueError(
                f"{self._problem.id}: {kind} returned shape {out.shape}, expected {shape}"
            )
        self._check_finite(out, kind)
        return out

    def _call(self, kind: str, x: object, *args: object) -> object:
        if not (self._problem.capabilities & _REQUIRED[kind]):
            raise MissingCapability(f"{self._problem.id} does not provide {kind}")
        xv = self._validated(x, kind)
        argv = [self._validated(a, kind, "v") for a in args]
        cost = _declared_cost(self._problem, kind)
        self._check_budget(kind, cost)
        # Overflow and invalid operations become inf/NaN, which the output
        # check turns into NonFiniteError, so the numpy warning adds nothing.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            out = getattr(self._problem, kind)(xv, *argv)
        self._counts[kind] += 1
        self._charge(f"oracle.{kind}", cost)
        return out

    def _validated(self, x: object, kind: str, name: str = "x") -> np.ndarray:
        arr = np.asarray(x)
        if not (
            arr.dtype == np.bool_
            or np.issubdtype(arr.dtype, np.integer)
            or np.issubdtype(arr.dtype, np.floating)
        ):
            raise TypeError(f"oracle {kind}: {name} must be real numeric, got dtype {arr.dtype}")
        if arr.shape != (self.n,):
            raise ValueError(f"oracle {kind}: {name} must have shape ({self.n},), got {arr.shape}")
        xv = np.array(arr, dtype=np.float64)
        if not np.all(np.isfinite(xv)):
            raise NonFiniteError(f"oracle {kind}: {name} is not finite")
        xv.flags.writeable = False
        return xv

    def _check_budget(self, kind: str, cost: int) -> None:
        b = self._budget
        if b.max_calls is not None and self.n_calls + 1 > b.max_calls:
            raise BudgetExhausted(
                f"oracle {kind}: call budget of {b.max_calls} oracle calls exhausted"
            )
        if b.max_cost is not None and self._ledger.total + cost > b.max_cost:
            raise BudgetExhausted(
                f"oracle {kind}: cost budget of {b.max_cost} long operations exhausted "
                f"(spent {self._ledger.total}, call costs {cost})"
            )

    def _charge(self, op: str, cost: int) -> None:
        active = ops.current_ledger()
        if active is not None and active.is_descendant_of(self._ledger):
            ops.record(op, cost)
        else:
            # Raises if an unrelated ledger is active: the cost must not escape.
            with self._ledger:
                ops.record(op, cost)

    def _check_finite(self, out: np.ndarray, kind: str) -> None:
        if not np.all(np.isfinite(out)):
            raise NonFiniteError(f"{self._problem.id}: {kind} is not finite")

    def __repr__(self) -> str:
        return (
            f"Oracle({self._problem.id!r}, n_value={self.n_value}, "
            f"n_grad={self.n_grad}, n_hess={self.n_hess}, n_hvp={self.n_hvp})"
        )


def _declared_cost(problem: Problem, kind: str) -> int:
    cost = getattr(problem, f"{kind}_cost")()
    if isinstance(cost, bool) or not isinstance(cost, (int, np.integer)) or cost < 0:
        raise TypeError(f"{problem.id}: {kind}_cost() must return a non-negative int, got {cost!r}")
    return int(cost)
