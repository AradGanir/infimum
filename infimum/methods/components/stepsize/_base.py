"""Step-size component interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from infimum.core import Capability, Oracle

__all__ = ["Step", "StepSize"]


@dataclass(frozen=True, eq=False)
class Step:
    """Outcome of a step-size rule.

    Attributes:
        ok: Whether an acceptable step was found. If not, ``x`` is the
            unchanged current point and the caller should stop with
            ``LINESEARCH_FAILED``.
        alpha: The step length (the last one tried if ``ok`` is false).
        x: The new point ``x + alpha * d``.
        f: ``f(x)`` at the new point if the rule evaluated it, else ``None``.
        g: ``∇f(x)`` at the new point if the rule evaluated it, else ``None``
            (e.g. a Wolfe search that already has the gradient at the
            accepted point, so the caller need not pay for it again).
        backtracks: Number of rejected trial steps.
    """

    ok: bool
    alpha: float
    x: np.ndarray
    f: float | None = None
    backtracks: int = 0
    g: np.ndarray | None = None


class StepSize:
    """Base class of step-size rules. Subclasses are frozen dataclasses.

    Attributes:
        requires: Oracle capabilities the rule needs beyond the method's own.
    """

    requires: ClassVar[Capability] = Capability.NONE

    @property
    def label(self) -> str:
        """Short description used in method display names."""
        raise NotImplementedError

    def __call__(
        self, oracle: Oracle, x: np.ndarray, f: float, g: np.ndarray, d: np.ndarray
    ) -> Step:
        """Choose a step along ``d`` from ``x``, where ``f = f(x)`` and ``g = ∇f(x)``."""
        raise NotImplementedError
