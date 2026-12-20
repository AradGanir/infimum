"""Line search for the strong Wolfe conditions: bracketing and zoom.

Name and summary:
    Strong Wolfe line search. Finds a step length ``α`` along a descent
    direction ``d`` that gives sufficient decrease and a small directional
    derivative, by first bracketing an interval of acceptable steps and then
    shrinking it ("zoom") with safeguarded cubic interpolation.

Reference:
    [nocedal2006] Nocedal & Wright, Numerical Optimization, 2nd ed., 2006:
    strong Wolfe conditions (3.7), Algorithm 3.5 (line search), Algorithm 3.6
    (zoom), cubic interpolation (3.59) and its safeguards (§3.5).

Problem class and required capabilities:
    Continuously differentiable ``f``, bounded below along ``d``. Requires
    ``VALUE | GRADIENT``: the gradient is evaluated at every trial point.

Algorithm (variable names as in the code). With ``φ(α) = f(x + α d)`` and
``dφ(α) = ∇f(x + α d)ᵀd``, the strong Wolfe conditions are

    (W1)  φ(α) ≤ φ(0) + c1 α dφ(0)          (sufficient decrease)
    (W2)  |dφ(α)| ≤ c2 |dφ(0)|              (curvature)

::

    slope ← gᵀd                     # dφ(0); fail unless finite and < 0
    # Algorithm 3.5: bracketing
    α_prev ← 0;  α ← alpha_init
    loop:
        evaluate φ(α), dφ(α)                        # one value + one grad call
        if φ(α) violates W1, or (not first trial and φ(α) ≥ φ(α_prev)):
            return zoom(lo=α_prev, hi=α)
        if |dφ(α)| ≤ c2 |slope|: return α          # W1 and W2 hold
        if dφ(α) ≥ 0: return zoom(lo=α, hi=α_prev)
        if α = alpha_max: fail                     # still descending at the cap
        α_prev ← α;  α ← min(2α, alpha_max)

    # Algorithm 3.6: zoom. Invariants: the interval between lo and hi holds
    # strong Wolfe points; lo has the lowest φ of the trials satisfying W1;
    # dφ(lo)·(hi − lo) < 0.
    zoom(lo, hi):
        loop:
            α ← cubic minimizer from φ, dφ at lo and hi       # (3.59)
            α ← clamp(α, ends of [lo, hi] moved 0.1|hi − lo| inward)
            if the cubic has no real, finite minimizer: α ← (lo + hi)/2
            if α equals lo or hi in floating point: fail      # interval exhausted
            evaluate φ(α), dφ(α)
            if φ(α) violates W1 or φ(α) ≥ φ(lo): hi ← α
            else:
                if |dφ(α)| ≤ c2 |slope|: return α
                if dφ(α)(hi − lo) ≥ 0: hi ← lo
                lo ← α

    Every trial counts towards ``max_iter``; the search fails when it is
    used up.

Hyperparameters:
    c1: Sufficient-decrease constant. Default 1e-4 ([nocedal2006] §3.1,
        "say c1 = 10⁻⁴").
    c2: Curvature constant, ``c1 < c2 < 1``. Default 0.9, the value
        [nocedal2006] §3.1 gives for Newton and quasi-Newton directions; use
        0.1 for nonlinear conjugate gradient methods ([nocedal2006] §3.1 and
        §5.2, where c2 < ½ is needed for Fletcher–Reeves).
    alpha_init: First trial step. Default 1, the natural step for Newton and
        quasi-Newton directions ([nocedal2006] §3.5).
    alpha_max: Largest step tried. Default 1e10: [nocedal2006] Alg. 3.5
        requires a cap but gives no value; this one only keeps
        extrapolation finite.
    max_iter: Trial steps allowed over both phases together. Default 50.

Convergence claims:
    If ``f`` is continuously differentiable and bounded below along ``d``,
    ``dφ(0) < 0`` and ``0 < c1 < c2 < 1``, an interval of steps satisfying
    the strong Wolfe conditions exists ([nocedal2006] Lemma 3.1), and with
    enough trials and an unbounded cap Algorithms 3.5/3.6 find a point in it
    ([nocedal2006] §3.5). Strong Wolfe steps give Zoutendijk's condition
    (Theorem 3.2), hence global convergence of gradient-related methods,
    and keep ``sᵀy > 0`` for quasi-Newton updates (§6.1).

Deviations from the reference:
    * The gradient is evaluated at every trial, together with the value, so
      that cubic interpolation always has derivatives at both ends of the
      bracket. Algorithm 3.5 would skip it at trials that fail W1. The
      gradient at the accepted point is returned in ``Step.g``, so the
      caller does not evaluate it again.
    * Extrapolation doubles ``α`` (capped at ``alpha_max``); Algorithm 3.5
      leaves the choice of ``α_{i+1} ∈ (α_i, α_max)`` free.
    * Safeguard: the cubic step is clamped to stay at least ``0.1|hi − lo|``
      from both ends, so each zoom trial shrinks the bracket to at most 0.9
      of its width; the zoom bisects only when the cubic has no real,
      finite minimizer. [nocedal2006] §3.5 asks for a safeguard without
      fixing one. Clamping rather than bisecting matters when the
      acceptable steps are far below ``alpha_init`` (gradient descent on
      badly scaled problems): the bracket then shrinks tenfold per trial,
      not twofold.
    * Failure is explicit (``Step.ok`` false, ``x`` unchanged) when ``d`` is
      not a descent direction, the inputs or a trial value are not finite,
      ``alpha_max`` is reached with ``φ`` still decreasing steeply,
      ``max_iter`` trials are used up, or the zoom interval collapses in
      floating point. There is no fallback to the last trial.

Cost:
    Setup: one ``dot`` (n) for ``gᵀd`` and two ``mul`` (``c1·gᵀd`` and
    ``c2·gᵀd``). Per trial: one ``axpy`` (n), one value and one grad call,
    one ``dot`` (n), and one ``mul`` for the W1 test. Extrapolation: one
    ``mul`` (2α). Each zoom interpolation: one ``mul`` for the safeguard
    width, then three ``mul`` and one ``div`` for ``d1`` and ``d1² −
    dφ(a)dφ(b)``; if that is non-negative, one square root and two ``mul``
    and one ``div`` more for the cubic step; one ``mul`` if it bisects.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from infimum import ops
from infimum.core import Capability, NonFiniteError, Oracle
from infimum.methods.components.stepsize._base import Step, StepSize

__all__ = ["StrongWolfe"]

# The cubic step is kept at least this fraction of the bracket width from
# either end, so every zoom trial shrinks the bracket by a fixed factor.
_SAFEGUARD = 0.1


class _Failed(Exception):
    """Internal: the search cannot continue (non-finite trial value)."""


@dataclass(frozen=True)
class StrongWolfe(StepSize):
    """Step satisfying the strong Wolfe conditions ([nocedal2006] Alg. 3.5/3.6).

    See the module docstring for the algorithm, defaults and costs.

    Args:
        c1: Sufficient-decrease constant, ``0 < c1 < c2``.
        c2: Curvature constant, ``c1 < c2 < 1`` (0.9 for Newton and
            quasi-Newton, 0.1 for nonlinear CG).
        alpha_init: First trial step, finite and positive.
        alpha_max: Largest trial step, finite and at least ``alpha_init``.
        max_iter: Trial steps allowed in total, a positive int.
    """

    requires: ClassVar[Capability] = Capability.VALUE | Capability.GRADIENT

    c1: float = 1e-4
    c2: float = 0.9
    alpha_init: float = 1.0
    alpha_max: float = 1e10
    max_iter: int = 50

    def __post_init__(self) -> None:
        if not 0 < self.c1 < self.c2 < 1:
            raise ValueError(f"need 0 < c1 < c2 < 1, got c1={self.c1!r}, c2={self.c2!r}")
        if not (math.isfinite(self.alpha_init) and self.alpha_init > 0):
            raise ValueError(f"alpha_init must be finite and positive, got {self.alpha_init!r}")
        if not (math.isfinite(self.alpha_max) and self.alpha_max >= self.alpha_init):
            raise ValueError(
                f"alpha_max must be finite and at least alpha_init, got {self.alpha_max!r}"
            )
        if (
            isinstance(self.max_iter, bool)
            or not isinstance(self.max_iter, (int, np.integer))
            or self.max_iter < 1
        ):
            raise ValueError(f"max_iter must be a positive int, got {self.max_iter!r}")

    @property
    def label(self) -> str:
        return "strong Wolfe"

    def __call__(
        self, oracle: Oracle, x: np.ndarray, f: float, g: np.ndarray, d: np.ndarray
    ) -> Step:
        return _Search(self, oracle, x, f, g, d).run()


class _Search:
    """State of one line search: φ(0), dφ(0), the trial count and the last trial."""

    def __init__(
        self,
        rule: StrongWolfe,
        oracle: Oracle,
        x: np.ndarray,
        f: float,
        g: np.ndarray,
        d: np.ndarray,
    ) -> None:
        self.rule = rule
        self.oracle = oracle
        self.x = x
        self.d = d
        self.f0 = float(f)
        self.g = g
        self.trials = 0
        self.alpha = 0.0
        self.x_trial = x
        self.g_trial: np.ndarray | None = None

    def fail(self) -> Step:
        backtracks = max(self.trials - 1, 0)
        return Step(ok=False, alpha=self.alpha, x=self.x, backtracks=backtracks)

    def accept(self, phi: float) -> Step:
        return Step(
            ok=True,
            alpha=self.alpha,
            x=self.x_trial,
            f=phi,
            backtracks=self.trials - 1,
            g=self.g_trial,
        )

    def run(self) -> Step:
        if not (math.isfinite(self.f0) and np.all(np.isfinite(self.g))):
            return self.fail()
        slope = float(ops.dot(self.g, self.d))
        if not (math.isfinite(slope) and slope < 0):
            return self.fail()
        self.slope = slope
        self.c1_slope = float(ops.mul(self.rule.c1, slope))
        # W2 as |dφ(α)| ≤ curv_tol with curv_tol = c2 |dφ(0)| = −c2 dφ(0).
        self.curv_tol = -float(ops.mul(self.rule.c2, slope))
        try:
            return self.bracket()
        except _Failed:
            return self.fail()

    # -- evaluation ----------------------------------------------------------

    def evaluate(self, alpha: float) -> tuple[float, float]:
        """φ(α) and dφ(α), counting the trial. Raises _Failed on non-finite values."""
        self.trials += 1
        self.alpha = alpha
        self.x_trial = ops.axpy(alpha, self.d, self.x)
        try:
            phi = self.oracle.value(self.x_trial)
            self.g_trial = self.oracle.grad(self.x_trial)
            dphi = float(ops.dot(self.g_trial, self.d))
        except NonFiniteError:
            raise _Failed from None
        if not math.isfinite(dphi):
            raise _Failed
        return phi, dphi

    def sufficient_decrease(self, alpha: float, phi: float) -> bool:
        return phi <= self.f0 + float(ops.mul(alpha, self.c1_slope))

    # -- Algorithm 3.5 -------------------------------------------------------

    def bracket(self) -> Step:
        rule = self.rule
        a_prev, phi_prev, dphi_prev = 0.0, self.f0, self.slope
        alpha = float(rule.alpha_init)
        first = True
        while self.trials < rule.max_iter:
            phi, dphi = self.evaluate(alpha)
            if not self.sufficient_decrease(alpha, phi) or (not first and phi >= phi_prev):
                return self.zoom(a_prev, phi_prev, dphi_prev, alpha, phi, dphi)
            if abs(dphi) <= self.curv_tol:
                return self.accept(phi)
            if dphi >= 0:
                return self.zoom(alpha, phi, dphi, a_prev, phi_prev, dphi_prev)
            if alpha >= rule.alpha_max:
                return self.fail()
            a_prev, phi_prev, dphi_prev = alpha, phi, dphi
            alpha = min(float(ops.mul(2.0, alpha)), float(rule.alpha_max))
            first = False
        return self.fail()

    # -- Algorithm 3.6 -------------------------------------------------------

    def zoom(
        self,
        lo: float,
        phi_lo: float,
        dphi_lo: float,
        hi: float,
        phi_hi: float,
        dphi_hi: float,
    ) -> Step:
        while self.trials < self.rule.max_iter:
            alpha = _interpolate(lo, phi_lo, dphi_lo, hi, phi_hi, dphi_hi)
            if alpha == lo or alpha == hi:
                return self.fail()
            phi, dphi = self.evaluate(alpha)
            if not self.sufficient_decrease(alpha, phi) or phi >= phi_lo:
                hi, phi_hi, dphi_hi = alpha, phi, dphi
                continue
            if abs(dphi) <= self.curv_tol:
                return self.accept(phi)
            # dφ(α)·(hi − lo) ≥ 0, decided by signs so no product is formed.
            if dphi == 0 or (dphi > 0) == (hi > lo):
                hi, phi_hi, dphi_hi = lo, phi_lo, dphi_lo
            lo, phi_lo, dphi_lo = alpha, phi, dphi
        return self.fail()


def _interpolate(
    a: float, phi_a: float, dphi_a: float, b: float, phi_b: float, dphi_b: float
) -> float:
    """Safeguarded cubic minimizer on the interval between ``a`` and ``b``.

    The cubic matching ``φ`` and ``dφ`` at both ends has its minimizer at
    ([nocedal2006] (3.59))::

        d1 = dφ(a) + dφ(b) − 3 (φ(a) − φ(b)) / (a − b)
        d2 = sign(b − a) sqrt(d1² − dφ(a) dφ(b))
        α  = b − (b − a) (dφ(b) + d2 − d1) / (dφ(b) − dφ(a) + 2 d2)

    It is clamped to lie at least ``0.1|b − a|`` inside the interval; if it
    is not real and finite, the midpoint is returned.
    """
    width = abs(b - a)
    margin = float(ops.mul(_SAFEGUARD, width))
    low, high = min(a, b), max(a, b)
    d1 = dphi_a + dphi_b - float(ops.div(ops.mul(3.0, phi_a - phi_b), a - b))
    radicand = float(ops.mul(d1, d1)) - float(ops.mul(dphi_a, dphi_b))
    if radicand >= 0 and math.isfinite(radicand):
        root = math.sqrt(radicand)
        ops.record("sqrt", 0, sqrts=1)
        d2 = root if b > a else -root
        denom = dphi_b - dphi_a + float(ops.mul(2.0, d2))
        if denom != 0:
            alpha = b - float(ops.div(ops.mul(b - a, dphi_b + d2 - d1), denom))
            if math.isfinite(alpha):
                return min(max(alpha, low + margin), high - margin)
    return float(ops.mul(0.5, a + b))
