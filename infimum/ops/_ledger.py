"""Cost ledger for long-operation accounting (decision D2).

A :class:`Ledger` keeps, per operation type, the number of long operations
(multiplications and divisions), the number of square roots and the number of
calls. Ledgers form a tree: :meth:`Ledger.child` creates a ledger whose costs
also roll up into its parent and every further ancestor.

Which ledger receives the costs of :mod:`infimum.ops` calls is decided by
activation: ``with ledger:`` makes ``ledger`` the active ledger for the current
execution context (a :mod:`contextvars` variable, so threads and asyncio tasks
each see their own). With no active ledger, ops compute their result and count
nothing.

Rollup follows the explicit parent links, not the order of activation. To keep
cost from escaping an enclosing budget, a ledger may only be activated while
another is active if it descends from the active one.
"""

from __future__ import annotations

import contextvars
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

__all__ = ["CostSummary", "Ledger", "current_ledger", "record"]

_ACTIVE: contextvars.ContextVar[Ledger | None] = contextvars.ContextVar(
    "infimum_ops_active_ledger", default=None
)


@dataclass(frozen=True)
class CostSummary:
    """Immutable copy of a ledger's counts at one moment.

    Attributes:
        long_ops: Long operations (multiplications and divisions) per operation type.
        sqrts: Square roots per operation type. Only types with at least one
            square root appear.
        calls: Number of recorded calls per operation type.
        total: Sum of ``long_ops`` over all types. Square roots are not included.
        total_sqrts: Sum of ``sqrts`` over all types.
    """

    long_ops: Mapping[str, int] = field(default_factory=dict)
    sqrts: Mapping[str, int] = field(default_factory=dict)
    calls: Mapping[str, int] = field(default_factory=dict)
    total: int = 0
    total_sqrts: int = 0


class Ledger:
    """Long-operation counts by operation type, with rollup into parent ledgers.

    Create a root ledger with ``Ledger()`` and nested ones with
    :meth:`child`. Activate a ledger with ``with ledger:``; activation may be
    nested and re-entered.

    Ledgers are not thread-safe: do not record into one ledger (or into
    ledgers sharing an ancestor) from several threads at once.

    Args:
        name: Label of this ledger, used in :attr:`path`.
    """

    def __init__(self, name: str = "root") -> None:
        _check_name(name, "name")
        self._name = name
        self._parent: Ledger | None = None
        self._long_ops: dict[str, int] = {}
        self._sqrts: dict[str, int] = {}
        self._calls: dict[str, int] = {}
        self._total = 0
        self._total_sqrts = 0
        self._tokens: list[contextvars.Token[Ledger | None]] = []

    # -- tree -----------------------------------------------------------------

    @property
    def name(self) -> str:
        """Label of this ledger."""
        return self._name

    @property
    def parent(self) -> Ledger | None:
        """The ledger this one rolls up into, or ``None`` for a root."""
        return self._parent

    @property
    def path(self) -> str:
        """Names from the root down to this ledger, joined by ``/``."""
        names = []
        node: Ledger | None = self
        while node is not None:
            names.append(node._name)
            node = node._parent
        return "/".join(reversed(names))

    def child(self, name: str) -> Ledger:
        """Return a new, empty ledger whose costs also roll up into this one.

        Siblings are independent: costs recorded in one child never appear in
        another.
        """
        node = Ledger(name)
        node._parent = self
        return node

    def is_descendant_of(self, other: Ledger) -> bool:
        """Whether ``other`` is this ledger or one of its ancestors."""
        node: Ledger | None = self
        while node is not None:
            if node is other:
                return True
            node = node._parent
        return False

    # -- activation -----------------------------------------------------------

    def __enter__(self) -> Ledger:
        active = _ACTIVE.get()
        if active is not None and not self.is_descendant_of(active):
            raise RuntimeError(
                f"cannot activate ledger {self.path!r} inside ledger {active.path!r}: "
                "it is not a descendant, so its costs would escape the active ledger. "
                f"Create it with child() on {active.path!r} or one of its descendants."
            )
        self._tokens.append(_ACTIVE.set(self))
        return self

    def __exit__(self, *exc_info: object) -> None:
        _ACTIVE.reset(self._tokens.pop())

    # -- recording ------------------------------------------------------------

    def add(self, op: str, long_ops: int, *, sqrts: int = 0) -> None:
        """Record one call of ``op`` here and in every ancestor.

        Args:
            op: Operation type, e.g. ``"matvec"``.
            long_ops: Multiplications and divisions performed (non-negative int).
            sqrts: Square roots performed (non-negative int).
        """
        _check_name(op, "op")
        self._add(op, _check_count(long_ops, "long_ops"), _check_count(sqrts, "sqrts"))

    def _add(self, op: str, long_ops: int, sqrts: int) -> None:
        node: Ledger | None = self
        while node is not None:
            node._long_ops[op] = node._long_ops.get(op, 0) + long_ops
            node._calls[op] = node._calls.get(op, 0) + 1
            node._total += long_ops
            if sqrts:
                node._sqrts[op] = node._sqrts.get(op, 0) + sqrts
                node._total_sqrts += sqrts
            node = node._parent

    # -- reading --------------------------------------------------------------

    @property
    def long_ops(self) -> Mapping[str, int]:
        """Read-only view of long operations per operation type."""
        return MappingProxyType(self._long_ops)

    @property
    def sqrts(self) -> Mapping[str, int]:
        """Read-only view of square roots per operation type."""
        return MappingProxyType(self._sqrts)

    @property
    def calls(self) -> Mapping[str, int]:
        """Read-only view of call counts per operation type."""
        return MappingProxyType(self._calls)

    @property
    def total(self) -> int:
        """Total long operations over all types (square roots excluded)."""
        return self._total

    @property
    def total_sqrts(self) -> int:
        """Total square roots over all types."""
        return self._total_sqrts

    def summary(self) -> CostSummary:
        """Return an immutable copy of the current counts."""
        return CostSummary(
            long_ops=MappingProxyType(dict(self._long_ops)),
            sqrts=MappingProxyType(dict(self._sqrts)),
            calls=MappingProxyType(dict(self._calls)),
            total=self._total,
            total_sqrts=self._total_sqrts,
        )

    def __repr__(self) -> str:
        return (
            f"Ledger(path={self.path!r}, total={self._total}, "
            f"total_sqrts={self._total_sqrts}, long_ops={self._long_ops!r})"
        )


def current_ledger() -> Ledger | None:
    """Return the active ledger, or ``None`` if no ledger is active."""
    return _ACTIVE.get()


def record(op: str, long_ops: int, *, sqrts: int = 0) -> None:
    """Record a declared cost in the active ledger, if there is one.

    This is the escape hatch for work that does not go through the
    instrumented ops: torch or JAX code, and problem oracles declaring the
    cost of their own evaluations. Counts use the same unit as the ops: long
    operations (multiplications and divisions), with square roots apart.

    The arguments are validated even when no ledger is active, so a bad
    declaration fails the same way in every run.

    Args:
        op: Operation type, e.g. ``"oracle.grad"`` or ``"torch.conv"``.
        long_ops: Multiplications and divisions performed (non-negative int).
        sqrts: Square roots performed (non-negative int).
    """
    _check_name(op, "op")
    long_ops = _check_count(long_ops, "long_ops")
    sqrts = _check_count(sqrts, "sqrts")
    _charge(op, long_ops, sqrts)


def _charge(op: str, long_ops: int, sqrts: int = 0) -> None:
    """Record trusted counts from an instrumented op in the active ledger."""
    ledger = _ACTIVE.get()
    if ledger is not None:
        ledger._add(op, long_ops, sqrts)


def _check_name(value: object, what: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{what} must be a non-empty string, got {value!r}")


def _check_count(value: object, what: str) -> int:
    # bool is an int subclass but a cost of True is a bug, not a count.
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{what} must be an int, got {type(value).__name__}: {value!r}")
    if value < 0:
        raise ValueError(f"{what} must be non-negative, got {value}")
    return int(value)
