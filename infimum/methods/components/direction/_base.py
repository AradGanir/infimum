"""Direction component interface.

A direction is the part of a line-search method that chooses where to go:
steepest descent, Newton, modified Newton, Newton-CG, quasi-Newton, ... The
shared loop :class:`~infimum.methods.linesearch.LineSearchDescent` owns
iteration, stopping, trace logging and status, and asks a direction for
``d`` and a step-size rule for ``α`` at every iteration.

Directions are frozen dataclasses (their hyperparameters), so they are part
of the method's configuration and run hash. Whatever changes during a run
(a quasi-Newton matrix, L-BFGS pairs, counters) lives in a separate **state**
object that the direction creates in :meth:`Direction.start` and the loop
hands back on every call; the configuration itself is never mutated.

Life cycle within one run::

    state ← direction.start(oracle, ctx, it0)
    for k = 0, 1, ...:
        search ← direction(oracle, ctx, state, it)      # d, or a failure
        if not search.ok: stop with an explicit status
        step ← step_size(oracle, it.x, it.f, it.g, search.d)
        it_new ← new iterate (value and gradient at step.x)
        state ← direction.update(oracle, ctx, state, it, it_new, search, step)
        it ← it_new

A direction may use any oracle capability it declares in :attr:`requires`
(Hessian, Hessian–vector products, ...), does all costly work through
:mod:`infimum.ops`, and opens ``ctx.child(...)`` for inner solves (Newton-CG's
CG) so their cost and trace nest under the outer iteration. A direction that
cannot produce a usable ``d`` (not a descent direction, singular or
indefinite model, inner solver breakdown) returns
:meth:`SearchDirection.failure`; it never falls back silently to another
direction.
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

from infimum.core import STANDARD_COLUMNS, Capability, Context, Oracle
from infimum.methods.components.stepsize._base import Step

__all__ = ["Direction", "Iterate", "SearchDirection"]

#: Trace columns the loop fills itself; a direction's ``info`` must not use them.
RESERVED_COLUMNS = frozenset(STANDARD_COLUMNS) | {"x", "backtracks"}


@dataclass(frozen=True, eq=False)
class Iterate:
    """The loop's current point, as seen by a direction.

    Directions must not modify the arrays.

    Attributes:
        x: Current iterate, shape ``(n,)``.
        f: ``f(x)``.
        g: ``∇f(x)``, shape ``(n,)``.
        grad_norm: ``‖∇f(x)‖₂`` (already paid for by the loop).
    """

    x: np.ndarray
    f: float
    g: np.ndarray
    grad_norm: float


@dataclass(frozen=True, eq=False)
class SearchDirection:
    """Outcome of a direction component at one iteration.

    Attributes:
        ok: Whether a usable direction was produced. If not, the loop stops
            without stepping and reports the failure as a status.
        d: The search direction, shape ``(n,)``; ``None`` on failure.
        d_norm: ``‖d‖₂`` if the direction knows it for free (steepest
            descent: ``‖g‖``), else ``None`` and the loop computes it (one
            ``norm``) for the ``step_norm`` column.
        reason: Short explanation of a failure (``""`` on success).
        info: Method-specific scalar trace columns for this iteration's row
            (e.g. inner CG iterations, a skipped update). A direction must
            return the same keys at every iteration.
    """

    ok: bool
    d: np.ndarray | None
    d_norm: float | None = None
    reason: str = ""
    info: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.ok and self.d is None:
            raise ValueError("a successful SearchDirection needs d")
        if not self.ok and not self.reason:
            raise ValueError("a failed SearchDirection needs a reason")
        clash = sorted(set(self.info) & RESERVED_COLUMNS)
        if clash:
            raise ValueError(f"info keys {clash} are filled by the loop")
        for key, value in self.info.items():
            if not isinstance(value, (numbers.Real, np.bool_)) or isinstance(value, np.ndarray):
                raise TypeError(f"info[{key!r}] must be a real scalar, got {type(value).__name__}")

    @classmethod
    def failure(cls, reason: str, **info: Any) -> SearchDirection:
        """A failed search, e.g. ``SearchDirection.failure("not a descent direction")``."""
        return cls(ok=False, d=None, reason=reason, info=info)


class Direction:
    """Base class of direction components. Subclasses are frozen dataclasses.

    Subclasses implement :attr:`label` and :meth:`__call__`; stateful ones
    (quasi-Newton) also override :meth:`start` and :meth:`update`.

    Attributes:
        requires: Oracle capabilities the direction needs beyond the loop's
            own ``VALUE | GRADIENT`` (e.g. ``HESSIAN`` for Newton, ``HVP``
            for Newton-CG).
    """

    requires: ClassVar[Capability] = Capability.NONE

    @property
    def label(self) -> str:
        """Short name used in method display names, e.g. ``"GD"``, ``"BFGS"``."""
        raise NotImplementedError

    def start(self, oracle: Oracle, ctx: Context, it: Iterate) -> Any:
        """Create the per-run state at the starting point (default: ``None``).

        Called once, after the starting point is logged and before the first
        stopping test, so it should not do expensive work that the first
        iteration may not need.
        """
        return None

    def __call__(self, oracle: Oracle, ctx: Context, state: Any, it: Iterate) -> SearchDirection:
        """Return the search direction at ``it`` (or a failure)."""
        raise NotImplementedError

    def update(
        self,
        oracle: Oracle,
        ctx: Context,
        state: Any,
        old: Iterate,
        new: Iterate,
        search: SearchDirection,
        step: Step,
    ) -> Any:
        """Return the state for the next iteration after an accepted step.

        ``old`` and ``new`` are the iterates before and after the step, so a
        quasi-Newton direction forms ``s = new.x − old.x`` and
        ``y = new.g − old.g`` here. The default keeps ``state`` unchanged.
        """
        return state
