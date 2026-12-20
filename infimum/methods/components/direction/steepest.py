"""Steepest-descent direction ``d = −∇f(x)``.

Reference: [nocedal2006] Nocedal & Wright, Numerical Optimization, 2nd ed., 2006,
§2.2 (the steepest-descent direction); [cauchy1847].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from infimum.core import Context, Oracle
from infimum.methods.components.direction._base import Direction, Iterate, SearchDirection

__all__ = ["SteepestDescent"]


@dataclass(frozen=True)
class SteepestDescent(Direction):
    """``d = −∇f(x)``, the steepest-descent direction in the Euclidean norm.

    Stateless and free: negation is not a long operation, and ``‖d‖ = ‖g‖``
    is known from the loop. It is a descent direction whenever ``g ≠ 0``
    (``gᵀd = −‖g‖² < 0``), so it never fails; at ``g = 0`` the step-size
    rule rejects it.

    Cost: none.
    """

    @property
    def label(self) -> str:
        return "GD"

    def __call__(self, oracle: Oracle, ctx: Context, state: Any, it: Iterate) -> SearchDirection:
        return SearchDirection(ok=True, d=-it.g, d_norm=it.grad_norm)
