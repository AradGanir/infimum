"""Constant step size ``α_k = α``."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from infimum import ops
from infimum.core import Oracle
from infimum.methods.components.stepsize._base import Step, StepSize

__all__ = ["Constant"]


@dataclass(frozen=True)
class Constant(StepSize):
    """Fixed step length ``alpha`` with no function evaluations.

    For an L-smooth convex ``f``, gradient descent with ``0 < alpha < 2/L``
    decreases ``f`` monotonically; ``alpha = 1/L`` is the classical choice
    ([nesterov2004] §2.1.5). There is no default
    because a good value depends on the problem's ``L``.

    Cost: one ``axpy`` (n long operations).

    Args:
        alpha: Step length, finite and positive.
    """

    alpha: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.alpha) and self.alpha > 0):
            raise ValueError(f"alpha must be finite and positive, got {self.alpha!r}")

    @property
    def label(self) -> str:
        return f"constant α={self.alpha:g}"

    def __call__(
        self, oracle: Oracle, x: np.ndarray, f: float, g: np.ndarray, d: np.ndarray
    ) -> Step:
        return Step(ok=True, alpha=float(self.alpha), x=ops.axpy(self.alpha, d, x))
