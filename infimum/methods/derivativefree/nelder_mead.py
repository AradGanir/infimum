"""Nelder–Mead simplex method, in the precise form of Lagarias et al.

Name and summary:
    Nelder–Mead. Keeps a simplex of ``n + 1`` points ordered by value and
    replaces the worst vertex by a point on the line through it and the
    centroid of the others (reflection, expansion, outside or inside
    contraction); when none of these improves enough, shrinks the simplex
    toward the best vertex. Uses objective values only.

Reference:
    [nelder1965] for the method. [lagarias1998] Lagarias, Reeds, Wright &
    Wright, SIAM J. Optim. 9(1), 1998, §2 (the precise algorithm followed
    here, with its tie-breaking rules) and §§4–5 (convergence in one and
    two dimensions). [nocedal2006] §9.5 (the same algorithm in the
    parametrization ``x̄(t) = x̄ + t(x_{n+1} − x̄)``). [gao2012] Gao & Han,
    Comput. Optim. Appl. 51(1), 2012 (adaptive coefficients).
    [mckinnon1998] (convergence to a non-stationary point).

Problem class and required capabilities:
    Unconstrained ``f: ℝⁿ → ℝ``, ideally continuous; no derivatives used.
    Requires ``VALUE`` only.

Algorithm (variable names as in the code)::

    v₀ ← x0;  vᵢ ← x0 + δᵢ eᵢ (or x0 + offsets[i−1]),  i = 1..n;  fᵢ ← f(vᵢ)
    sort (v, fv) by value, stably
    for k = 0, 1, 2, ...:
        if ctx.should_stop(k, f₀): return v₀
        if size ≤ xtol·max(1, ‖v₀‖∞) and spread ≤ ftol·max(1, |f₀|):
            return v₀                                    # STEP_TOLERANCE
        xbar ← (1/n) Σ_{i<n} vᵢ;  d ← xbar − vₙ
        xr ← xbar + ρ d;  fr ← f(xr)
        if fr < f₀:                                      # expand
            xe ← xbar + χ (xr − xbar);  fe ← f(xe)
            accept xe if fe < fr else xr
        elif fr < f_{n−1}: accept xr                     # reflect
        elif fr < fₙ:                                    # outside contraction
            xc ← xbar + γ (xr − xbar);  fc ← f(xc)
            accept xc if fc ≤ fr else shrink
        else:                                            # inside contraction
            xcc ← xbar − γ d;  fcc ← f(xcc)
            accept xcc if fcc < fₙ else shrink
        shrink: vᵢ ← v₀ + σ (vᵢ − v₀),  fᵢ ← f(vᵢ),  i = 1..n
        accept x: vₙ ← x, then stable sort (x goes after vertices with equal f)

    size = max_i ‖vᵢ − v₀‖∞ (the simplex's extent around its best vertex),
    spread = fₙ − f₀.

Hyperparameters:
    adaptive: Use the dimension-dependent coefficients of [gao2012]:
        ρ = 1, χ = 1 + 2/n, γ = 3/4 − 1/(2n), σ = 1 − 1/n (equal to the
        standard ones for n = 2; n ≥ 2 required, since σ = 0 at n = 1).
        Default ``False``: the standard ρ = 1, χ = 2, γ = ½, σ = ½ of
        [lagarias1998] §2, [nelder1965] and [nocedal2006] §9.5.
    init: Initial simplex rule when ``offsets`` is ``None``. ``"relative"``
        (default): δᵢ = init_step·x0ᵢ, or init_zero_step when x0ᵢ = 0, the
        rule of MATLAB's ``fminsearch`` (5 % and 0.00025), also used in the
        experiments of [gao2012]. ``"absolute"``: δᵢ = init_step.
    init_step: See ``init``. Default 0.05.
    init_zero_step: See ``init``. Default 0.00025.
    offsets: Explicit initial simplex ``vᵢ = x0 + offsets[i−1]``, an
        ``n × n`` tuple of tuples with linearly independent rows. Overrides
        ``init``. Default ``None``.
    xtol, ftol: Termination tolerances on the simplex size and the value
        spread (both must hold), relative to ``max(1, ·)``. Defaults 1e-8
        and 1e-12, chosen here: the size test is the binding one, and 1e-8
        is about √ε, the accuracy a value-only method can resolve in x
        around a smooth minimizer.

Convergence claims:
    * Strictly convex ``f`` on ℝ (n = 1): converges to the minimizer
      ([lagarias1998] §4).
    * Strictly convex ``f`` on ℝ² with bounded level sets, standard
      coefficients: the vertex values converge to a common limit and the
      simplex diameters go to 0 ([lagarias1998] §5); convergence of the
      vertices to the minimizer is not proved there.
    * No convergence to stationary points in general: on McKinnon's family
      of strictly convex, twice continuously differentiable (for τ > 1)
      functions on ℝ², from a specific simplex, every step is an inside
      contraction and the simplex shrinks to the non-stationary point
      (0, 0) ([mckinnon1998]). The method then ends with STEP_TOLERANCE,
      never CONVERGED, unless the benchmark's own test passes.
    * The standard coefficients degrade as n grows: on the 10-dimensional
      test quadratics the simplex collapses away from x* (scipy's
      implementation does the same from the same simplex); the adaptive
      coefficients of [gao2012], designed for this, solve them.

Deviations from the reference:
    * Row 0 of the trace is ``x0`` and ``f(x0)``, logged before the other
      ``n`` vertices are evaluated; their cost falls into row 1. Rows
      ``k ≥ 1`` log the best vertex ``v₀`` after iteration k.
    * Stopping: the benchmark (``ctx.should_stop``) is asked first; the
      simplex test above, which [lagarias1998] leave open, only ends the
      run with ``STEP_TOLERANCE``. ``grad_norm`` is never available and is
      NaN in the trace; ``step_norm`` and ``alpha`` are NaN too, since
      measuring the best vertex's move would cost a norm per iteration.
    * Cost: the centroid is recomputed each iteration as the free sum of
      the n best vertices scaled by ``1/n`` (n long operations, as
      ``ops.axpy`` onto zero); each trial point is one ``ops.axpy`` (n);
      a shrink is n ``ops.axpy`` (n²); the termination test is 2 ``ops.mul``.
      Additions, subtractions, comparisons and ``∞``-norms are free (D2).
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

import numpy as np

from infimum import ops
from infimum.core import Capability, Context, Oracle, Result, Status
from infimum.methods._base import Hyperparameter, Method, MethodInfo, register

__all__ = ["NelderMead"]

#: Codes of the ``move`` trace column.
REFLECT, EXPAND, OUTSIDE_CONTRACT, INSIDE_CONTRACT, SHRINK = 1, 2, 3, 4, 5

_INITS = ("relative", "absolute")


def _positive(value: object, name: str) -> None:
    if not (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    ):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")


def _nonnegative(value: object, name: str) -> None:
    if not (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    ):
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")


@register
@dataclass(frozen=True)
class NelderMead(Method):
    """Nelder–Mead simplex method (see module docstring).

    Trace columns: the standard ones (``grad_norm``, ``step_norm`` and
    ``alpha`` are NaN), plus ``simplex_size`` and ``f_spread`` (the
    quantities of the termination test) and ``move``: 1 reflection,
    2 expansion, 3 outside contraction, 4 inside contraction, 5 shrink.
    These three are NaN at row 0.
    """

    adaptive: bool = False
    init: str = "relative"
    init_step: float = 0.05
    init_zero_step: float = 0.00025
    offsets: tuple[tuple[float, ...], ...] | None = None
    xtol: float = 1e-8
    ftol: float = 1e-12

    info = MethodInfo(
        name="Nelder–Mead",
        category="derivativefree",
        requires=Capability.VALUE,
        reference="nelder1965",
        hyperparameters=(
            Hyperparameter(
                name="adaptive",
                meaning="dimension-dependent coefficients instead of ρ=1, χ=2, γ=σ=½",
                source="standard: lagarias1998 §2; adaptive: gao2012",
            ),
            Hyperparameter(
                name="init",
                meaning="initial simplex rule: 'relative' or 'absolute' axis steps",
                source="relative: MATLAB fminsearch, as in gao2012's experiments",
            ),
            Hyperparameter(
                name="init_step",
                meaning="initial axis step (fraction of |x0ᵢ| if relative)",
                source="fminsearch (0.05)",
                range=(1e-4, 1.0),
            ),
            Hyperparameter(
                name="init_zero_step",
                meaning="initial axis step where x0ᵢ = 0 (relative rule)",
                source="fminsearch (0.00025)",
                range=(1e-6, 1.0),
            ),
            Hyperparameter(
                name="offsets",
                meaning="explicit initial simplex offsets from x0 (n × n)",
                source="none (overrides init)",
            ),
            Hyperparameter(
                name="xtol",
                meaning="simplex size tolerance, relative to max(1, ‖v₀‖∞)",
                source="chosen here (≈ √ε)",
                range=(1e-12, 1e-3),
            ),
            Hyperparameter(
                name="ftol",
                meaning="value spread tolerance, relative to max(1, |f₀|)",
                source="chosen here",
                range=(1e-16, 1e-3),
            ),
        ),
    )

    def __post_init__(self) -> None:
        if not isinstance(self.adaptive, bool):
            raise TypeError(f"adaptive must be a bool, got {self.adaptive!r}")
        if self.init not in _INITS:
            raise ValueError(f"init must be one of {_INITS}, got {self.init!r}")
        _positive(self.init_step, "init_step")
        _positive(self.init_zero_step, "init_zero_step")
        _nonnegative(self.xtol, "xtol")
        _nonnegative(self.ftol, "ftol")
        if self.offsets is not None:
            rows = self.offsets
            if not isinstance(rows, tuple) or not all(isinstance(r, tuple) for r in rows):
                raise TypeError("offsets must be a tuple of tuples (hashable config)")
            arr = np.array(rows, dtype=np.float64)
            n = len(rows)
            if n == 0 or arr.shape != (n, n):
                raise ValueError(f"offsets must be n × n with n ≥ 1, got shape {arr.shape}")
            if not np.all(np.isfinite(arr)):
                raise ValueError("offsets must be finite")
            if np.linalg.matrix_rank(arr) < n:
                raise ValueError("offsets must be linearly independent (degenerate simplex)")

    @property
    def display_name(self) -> str:
        return "Nelder–Mead (adaptive)" if self.adaptive else "Nelder–Mead"

    def run(self, oracle: Oracle, x0: np.ndarray, ctx: Context) -> Result:
        n = oracle.n
        if self.offsets is not None and len(self.offsets) != n:
            raise ValueError(f"offsets is {len(self.offsets)} × {len(self.offsets)}, n = {n}")
        if self.adaptive and n < 2:
            raise ValueError("adaptive coefficients need n ≥ 2 (σ = 1 − 1/n = 0 at n = 1)")

        f0 = oracle.value(x0)
        ctx.log(k=0, f=f0, x=x0)

        inv_n = ops.div(1.0, n)
        if self.adaptive:
            rho, chi = 1.0, 1.0 + ops.mul(2.0, inv_n)
            gamma, sigma = 0.75 - ops.mul(0.5, inv_n), 1.0 - inv_n
        else:
            rho, chi, gamma, sigma = 1.0, 2.0, 0.5, 0.5

        v = np.empty((n + 1, n))
        fv = np.empty(n + 1)
        v[0], fv[0] = x0, f0
        for i in range(n):
            v[i + 1] = x0
            v[i + 1] += self._offset(x0, i)
            fv[i + 1] = oracle.value(v[i + 1])
        v, fv = _sorted(v, fv)
        zeros = np.zeros(n)

        k = 0
        while True:
            status = ctx.should_stop(k=k, f=float(fv[0]))
            if status is not None:
                return ctx.finish(x=v[0], f=fv[0], status=status)
            # Both thresholds are always formed, so the test costs 2 mul.
            size_tol = ops.mul(self.xtol, max(1.0, float(np.max(np.abs(v[0])))))
            spread_tol = ops.mul(self.ftol, max(1.0, abs(float(fv[0]))))
            if _size(v) <= size_tol and fv[n] - fv[0] <= spread_tol:
                return ctx.finish(x=v[0], f=fv[0], status=Status.STEP_TOLERANCE)

            xbar = ops.axpy(inv_n, v[:n].sum(axis=0), zeros)
            d = xbar - v[n]
            xr = ops.axpy(rho, d, xbar)
            fr = oracle.value(xr)
            new: tuple[np.ndarray, float] | None
            if fr < fv[0]:
                xe = ops.axpy(chi, xr - xbar, xbar)
                fe = oracle.value(xe)
                new, move = ((xe, fe), EXPAND) if fe < fr else ((xr, fr), REFLECT)
            elif fr < fv[n - 1]:
                new, move = (xr, fr), REFLECT
            elif fr < fv[n]:
                xc = ops.axpy(gamma, xr - xbar, xbar)
                fc = oracle.value(xc)
                new, move = ((xc, fc), OUTSIDE_CONTRACT) if fc <= fr else (None, SHRINK)
            else:
                xcc = ops.axpy(-gamma, d, xbar)
                fcc = oracle.value(xcc)
                new, move = ((xcc, fcc), INSIDE_CONTRACT) if fcc < fv[n] else (None, SHRINK)

            if new is None:
                for i in range(1, n + 1):
                    v[i] = ops.axpy(sigma, v[i] - v[0], v[0])
                    fv[i] = oracle.value(v[i])
            else:
                v[n], fv[n] = new
            v, fv = _sorted(v, fv)

            k += 1
            ctx.log(
                k=k,
                f=float(fv[0]),
                x=v[0],
                simplex_size=_size(v),
                f_spread=float(fv[n] - fv[0]),
                move=move,
            )

    def _offset(self, x0: np.ndarray, i: int) -> np.ndarray:
        """Offset of vertex ``i + 1`` from ``x0``; charges the relative rule's product."""
        if self.offsets is not None:
            return np.array(self.offsets[i], dtype=np.float64)
        out = np.zeros_like(x0)
        if self.init == "absolute":
            out[i] = self.init_step
        elif x0[i] != 0:
            out[i] = ops.mul(self.init_step, x0[i])
        else:
            out[i] = self.init_zero_step
        return out


def _sorted(v: np.ndarray, fv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Stable: among equal values the older vertex stays first, and the newly
    # accepted vertex (stored last) goes after them, as [lagarias1998] §2.
    order = np.argsort(fv, kind="stable")
    return v[order], fv[order]


def _size(v: np.ndarray) -> float:
    return float(np.max(np.abs(v[1:] - v[0])))
