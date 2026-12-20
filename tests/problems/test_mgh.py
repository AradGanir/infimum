"""Moré–Garbow–Hillstrom problems 1–18: published data, derivatives, costs.

Published values come from [more1981] Section 3 as printed in its preprint,
Argonne report ANL-AMD-TM-324 (1978), and the starting points and data from
the authors' Fortran (TOMS Algorithm 566). ``REPORT_L2`` holds the final
residual norms ‖r(x*)‖ the report's Table 2 prints to 7 digits.
"""

from __future__ import annotations

import math
from decimal import Decimal

import numpy as np
import pytest

from infimum import ops
from infimum.core import Capability, Oracle
from infimum.problems.analytic import Rosenbrock
from infimum.problems.mgh import (
    MGH_PROBLEMS,
    BiggsEXP6,
    BrownBadlyScaled,
    FreudensteinRoth,
    HelicalValley,
    MGHProblem,
)

EPS = np.finfo(float).eps
RESIDUAL = [cls for cls in MGH_PROBLEMS if issubclass(cls, MGHProblem)]

# number: (n, m, x0, f* as printed or None, x* as printed or None)
PUBLISHED = {
    1: (2, 2, (-1.2, 1.0), "0", (1.0, 1.0)),
    2: (2, 2, (0.5, -2.0), "0", (5.0, 4.0)),
    3: (2, 2, (0.0, 1.0), "0", None),
    4: (2, 3, (1.0, 1.0), "0", (1e6, 2e-6)),
    5: (2, 3, (1.0, 1.0), "0", (3.0, 0.5)),
    6: (2, 10, (0.3, 0.4), "124.362", None),
    7: (3, 3, (-1.0, 0.0, 0.0), "0", (1.0, 0.0, 0.0)),
    8: (3, 15, (1.0, 1.0, 1.0), "8.21487e-3", None),
    9: (3, 15, (0.4, 1.0, 0.0), "1.12793e-8", None),
    10: (3, 16, (0.02, 4000.0, 250.0), "87.9458", None),
    11: (3, 99, (5.0, 2.5, 0.15), "0", (50.0, 25.0, 1.5)),
    12: (3, 10, (0.0, 10.0, 20.0), "0", (1.0, 10.0, 1.0)),
    13: (4, 4, (3.0, -1.0, 0.0, 1.0), "0", (0.0, 0.0, 0.0, 0.0)),
    14: (4, 6, (-3.0, -1.0, -3.0, -1.0), "0", (1.0, 1.0, 1.0, 1.0)),
    15: (4, 11, (0.25, 0.39, 0.415, 0.39), "3.07505e-4", None),
    16: (4, 20, (25.0, 5.0, -5.0, -1.0), "85822.2", None),
    17: (5, 33, (0.5, 1.5, -1.0, 0.01, 0.02), "5.46489e-5", None),
    18: (6, 13, (1.0, 2.0, 1.0, 1.0, 1.0, 1.0), "0", (1.0, 10.0, 1.0, 5.0, 4.0, 3.0)),
}

# Coordinates printed with "…": (number, index, printed digits).
PUBLISHED_PARTIAL_X = [
    (3, 0, "1.098e-5"),
    (3, 1, "9.106"),
    (6, 0, "0.2578"),
    (6, 1, "0.2578"),
]

# ANL-AMD-TM-324 Table 2 (NLSQ1 runs): final ‖r‖ by problem number.
REPORT_L2 = {
    6: "11.15178",
    8: "0.09063596",
    10: "9.377945",
    15: "0.01753584",
    16: "292.9543",
    17: "0.007392493",
}


def number(cls) -> int:
    return 1 if cls is Rosenbrock else cls.NUMBER


def ids(cls) -> str:
    return f"{number(cls):02d}-{cls.__name__}"


def assert_truncation_of(value: float, printed: str) -> None:
    """``printed`` is ``value`` with its later digits cut off ("8.21487…")."""
    p = Decimal(printed)
    ulp = Decimal(1).scaleb(p.as_tuple().exponent)
    v = Decimal(abs(value))
    assert abs(p) <= v < abs(p) + ulp, f"{value!r} does not start with {printed}"
    assert math.copysign(1.0, value) == math.copysign(1.0, float(p)) or p == 0


# -- metadata against the paper ------------------------------------------------


def test_the_set_is_problems_1_to_18_in_order():
    assert [number(cls) for cls in MGH_PROBLEMS] == list(range(1, 19))
    instances = [cls() for cls in MGH_PROBLEMS]
    assert len({p.id for p in instances}) == 18
    assert all(p.id.startswith("mgh/") and p.reference == "more1981" for p in instances)
    assert all("mgh" in p.tags for p in instances)


@pytest.mark.parametrize("cls", MGH_PROBLEMS, ids=ids)
def test_dimensions_start_and_solution_match_the_paper(cls):
    n, m, x0, f_star, x_star = PUBLISHED[number(cls)]
    p = cls()
    assert p.n == n
    if isinstance(p, MGHProblem):
        assert p.m == m
        assert p.residual(p.x0).shape == (m,)
        assert p.jacobian(p.x0).shape == (m, n)
    np.testing.assert_array_equal(p.x0, x0)
    assert p.capabilities == Capability.VALUE | Capability.GRADIENT | Capability.HESSIAN
    assert_truncation_of(p.f_star, f_star)
    if x_star is not None:
        np.testing.assert_array_equal(p.x_star, x_star)


@pytest.mark.parametrize("num, i, printed", PUBLISHED_PARTIAL_X)
def test_computed_minimizers_agree_with_printed_digits(num, i, printed):
    p = MGH_PROBLEMS[num - 1]()
    assert_truncation_of(p.x_star[i], printed)


@pytest.mark.parametrize("num, norm", REPORT_L2.items())
def test_f_star_agrees_with_the_reports_final_residual_norms(num, norm):
    # Printed to 7 significant digits, rounded.
    p = MGH_PROBLEMS[num - 1]()
    d = Decimal(norm)
    half_ulp = Decimal(5).scaleb(d.adjusted() - 7)
    assert abs(Decimal(math.sqrt(p.f_star)) - d) <= half_ulp


# -- minimizers ------------------------------------------------------------------


def _term_scale(p: MGHProblem, x: np.ndarray) -> float:
    """Size of the terms the residuals are computed from: ‖|J||x|‖ + ‖r‖."""
    return float(np.linalg.norm(np.abs(p.jacobian(x)) @ np.abs(x)) + np.linalg.norm(p.residual(x)))


@pytest.mark.parametrize("cls", RESIDUAL, ids=ids)
def test_f_star_is_attained_at_x_star(cls):
    p = cls()
    r = p.residual(p.x_star)
    # Each residual carries a rounding error of order ε·(terms); f = rᵀr turns
    # that into 2‖r‖·δr + δr², plus the rounding of x* itself (∇f(x*) ≈ 0).
    dr = 64 * p.m * EPS * _term_scale(p, p.x_star)
    tol = 2 * np.linalg.norm(r) * dr + dr * dr + 4 * p.m * EPS * p.f_star
    assert abs(p.value(p.x_star) - p.f_star) <= tol


@pytest.mark.parametrize("cls", RESIDUAL, ids=ids)
def test_gradient_vanishes_at_x_star(cls):
    p = cls()
    x = p.x_star
    jac, r = p.jacobian(x), p.residual(x)
    # Rounding in 2Jᵀr, plus x* rounded to double: ∇f(x* + δ) ≈ ∇²f δ, |δ| ≤ ε|x*|.
    tol = (
        64
        * p.m
        * EPS
        * (
            2 * np.linalg.norm(np.abs(jac).T @ np.abs(r))
            + 2 * np.linalg.norm(np.abs(jac).T @ np.abs(jac) @ np.abs(x))
            + np.linalg.norm(np.abs(p.hess(x)) @ np.abs(x))
            + _term_scale(p, x) * np.linalg.norm(jac)
        )
    )
    assert np.linalg.norm(p.grad(x)) <= tol


@pytest.mark.parametrize("cls", RESIDUAL, ids=ids)
def test_x_star_is_a_local_minimizer(cls):
    # Second-order necessary condition, numpy as the eigenvalue oracle.
    p = cls()
    lam = np.linalg.eigvalsh(p.hess(p.x_star))
    assert lam[0] >= -1e3 * p.n * EPS * lam[-1]


def test_freudenstein_roth_local_minimum():
    p = FreudensteinRoth()
    x = np.array([11.412778986902094, -0.8968052532744765])
    assert_truncation_of(p.value(x), "48.9842")
    assert_truncation_of(x[0], "11.41")
    assert_truncation_of(x[1], "-0.8968")
    # ANL-AMD-TM-324 Table 2, least-squares problem 7: ‖r‖ = 6.998875.
    assert abs(math.sqrt(p.value(x)) - 6.998875) <= 5e-7
    assert np.linalg.norm(p.grad(x)) <= 1e-12 * np.linalg.norm(p.jacobian(x)) * 7


def test_biggs_published_value_is_the_two_exponential_critical_point():
    p = BiggsEXP6()
    a, b, c, d = 1.7114159968475964, 17.68319797076766, 2.3262873257965438, 5.186561458484209
    for split in (0.5, 0.2):
        x = np.array([a, b, split * c, d, a, (1 - split) * c])
        # The only printed value that is not a truncation: 5.6556499… is
        # printed as 5.65565 (rounded, or from a run stopped just short).
        assert abs(p.value(x) - 5.65565e-3) <= 1e-8
        assert np.linalg.norm(p.grad(x)) <= 1e-9
    # A second zero-residual minimizer: the first and third terms swapped.
    assert p.value(np.array([4.0, 10.0, 3.0, 5.0, 1.0, 1.0])) <= 1e-28


# -- derivatives (Taylor tests) ---------------------------------------------------

H = np.logspace(0, -10, 41)


def assert_second_order(remainder, scale: float) -> None:
    """The Taylor remainder shrinks like h² until it reaches rounding level.

    Slopes are read between consecutive h. At large h higher-order terms may
    move the slope away from 2, and at small h rounding flattens it; the
    rounding floor is estimated from the smallest h. The last four slopes
    clearly above that floor (the asymptotic regime) must be 2 ± 0.15. A
    wrong derivative leaves an O(h) term that dominates there, giving slope
    1, however small its coefficient. A remainder at rounding level for
    every h means the model is exact.
    """
    # Large steps may leave the region where exp stays finite; those h give
    # non-finite remainders and are skipped.
    with np.errstate(all="ignore"):
        r = np.array([remainder(h) for h in H])
        finite = np.isfinite(r)
        if np.all(r[finite] <= 1e3 * EPS * scale):
            return
        floor = 10.0 * np.max(r[-4:])
        above = finite & (r > 10.0 * floor)
        s = np.diff(np.log(r)) / np.diff(np.log(H))
    pair = above[:-1] & above[1:]
    slopes = s[pair]
    assert slopes.size >= 4, f"remainder never clears rounding: {r}"
    tail = slopes[-4:]
    assert np.all(np.abs(tail - 2.0) <= 0.15), f"slopes {np.round(slopes, 2)}"


def points(p, seed: int):
    rng = np.random.default_rng(seed)
    yield p.x0
    for _ in range(3):
        yield p.x0 + 0.1 * rng.standard_normal(p.n) * (np.abs(p.x0) + 0.1)
    if p.x_star is not None:
        yield p.x_star + 0.1 * rng.standard_normal(p.n) * (np.abs(p.x_star) + 0.1)


def direction(x, rng):
    return rng.standard_normal(x.size) * (np.abs(x) + 1e-2)


@pytest.mark.parametrize("cls", RESIDUAL, ids=ids)
def test_jacobian_passes_taylor_test(cls):
    p = cls()
    rng = np.random.default_rng(10)
    for x in points(p, 0):
        d = direction(x, rng)
        r0, jd = p.residual(x), p.jacobian(x) @ d
        assert_second_order(
            lambda h, x=x, d=d, r0=r0, jd=jd: np.linalg.norm(p.residual(x + h * d) - r0 - h * jd),
            np.linalg.norm(r0) + np.linalg.norm(jd),
        )


@pytest.mark.parametrize("cls", MGH_PROBLEMS, ids=ids)
def test_gradient_passes_taylor_test(cls):
    p = cls()
    rng = np.random.default_rng(11)
    pts = list(points(p, 1))
    if cls is BrownBadlyScaled:
        # Near x₀, f ≈ 10¹² while ∇²f = O(1): the rounding of f, ε·10¹²,
        # hides the h² term at every h where the h³ term is still small.
        # There the gradient is covered by the Jacobian test (∇f = 2Jᵀr).
        pts = pts[-1:]
    for x in pts:
        d = direction(x, rng)
        f0, gd = p.value(x), p.grad(x) @ d
        assert_second_order(
            lambda h, x=x, d=d, f0=f0, gd=gd: abs(p.value(x + h * d) - f0 - h * gd),
            abs(f0) + abs(gd),
        )


@pytest.mark.parametrize("cls", MGH_PROBLEMS, ids=ids)
def test_hessian_passes_taylor_test(cls):
    p = cls()
    rng = np.random.default_rng(12)
    for x in points(p, 2):
        d = direction(x, rng)
        g0, hd = p.grad(x), p.hess(x) @ d
        assert_second_order(
            lambda h, x=x, d=d, g0=g0, hd=hd: np.linalg.norm(p.grad(x + h * d) - g0 - h * hd),
            np.linalg.norm(g0) + np.linalg.norm(hd),
        )


@pytest.mark.parametrize("cls", RESIDUAL, ids=ids)
def test_oracles_agree_with_residual_form(cls):
    p = cls()
    x = next(iter(points(p, 3)))
    r, jac = p.residual(x), p.jacobian(x)
    assert p.value(x) == pytest.approx(float(np.sum(r**2)), rel=4 * p.m * EPS)
    np.testing.assert_allclose(p.grad(x), 2 * jac.T @ r, rtol=1e-13, atol=0)
    h = p.hess(x)
    np.testing.assert_array_equal(h, h.T)


def test_helical_valley_angle_follows_the_fortran():
    p = HelicalValley()
    # On x₁ = 0 the angle is ±1/4 with the sign of x₂; θ is continuous across
    # x₁ = 0 for x₂ > 0.
    for x2, theta in ((1.0, 0.25), (-1.0, -0.25), (0.0, 0.25)):
        r = p.residual(np.array([0.0, x2, 0.0]))
        assert r[0] == pytest.approx(-100.0 * theta, abs=0)
    for x1 in (1e-12, -1e-12):
        r = p.residual(np.array([x1, 1.0, 0.0]))
        assert r[0] == pytest.approx(-25.0, rel=1e-10)


# -- starting-point scaling ---------------------------------------------------------


@pytest.mark.parametrize("cls", RESIDUAL, ids=ids)
@pytest.mark.parametrize("factor", [10.0, 100.0])
def test_scaled_starting_points(cls, factor):
    p, q = cls(), cls(factor)
    np.testing.assert_array_equal(q.x0, factor * p.x0)
    assert q.id == f"{p.id}@{factor:g}x0" and q.factor == factor
    assert q.f_star == p.f_star
    np.testing.assert_array_equal(q.x_star, p.x_star)
    assert cls(1).id == p.id


@pytest.mark.parametrize("factor", [0.0, float("nan"), float("inf"), True, "10"])
def test_invalid_factor_is_rejected(factor):
    with pytest.raises((TypeError, ValueError)):
        FreudensteinRoth(factor)


# -- declared costs -------------------------------------------------------------------


class Counted:
    """A number that counts the multiplications and divisions it takes part in."""

    count = 0
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = float(v)

    @staticmethod
    def _v(o):
        return o.v if isinstance(o, Counted) else float(o)

    def _op(self, o, f, long_op):
        if isinstance(o, np.ndarray):
            return NotImplemented
        if long_op:
            Counted.count += 1
        return Counted(f(self.v, self._v(o)))

    def __add__(self, o):
        return self._op(o, lambda a, b: a + b, False)

    def __radd__(self, o):
        return self._op(o, lambda a, b: b + a, False)

    def __sub__(self, o):
        return self._op(o, lambda a, b: a - b, False)

    def __rsub__(self, o):
        return self._op(o, lambda a, b: b - a, False)

    def __mul__(self, o):
        return self._op(o, lambda a, b: a * b, True)

    def __rmul__(self, o):
        return self._op(o, lambda a, b: b * a, True)

    def __truediv__(self, o):
        return self._op(o, lambda a, b: a / b, True)

    def __rtruediv__(self, o):
        return self._op(o, lambda a, b: b / a, True)

    def __pow__(self, o):
        # Non-integer powers only (Gulf): exp(x₃ log a), not a long operation.
        return self._op(o, lambda a, b: a**b, False)

    def __neg__(self):
        return Counted(-self.v)

    def __abs__(self):
        return Counted(abs(self.v))

    def __gt__(self, o):
        return self.v > self._v(o)

    def __lt__(self, o):
        return self.v < self._v(o)

    def __ge__(self, o):
        return self.v >= self._v(o)

    def __float__(self):
        return self.v

    def exp(self):
        return Counted(math.exp(self.v))

    def log(self):
        return Counted(math.log(self.v))

    def sqrt(self):
        return Counted(math.sqrt(self.v))

    def arctan(self):
        return Counted(math.atan(self.v))


def traced(fn, *args):
    Counted.count = 0
    out = fn(*args)
    return out, Counted.count


def as_counted(a):
    return np.array([Counted(v) for v in np.ravel(a)], dtype=object).reshape(np.shape(a))


def as_float(a):
    return np.array([float(v) for v in np.ravel(a)]).reshape(np.shape(a))


@pytest.mark.parametrize("cls", RESIDUAL, ids=ids)
def test_declared_costs_match_the_code(cls):
    p = cls()
    rng = np.random.default_rng(4)
    starts = [p.x0, p.x0 + 0.1 * rng.standard_normal(p.n) * (np.abs(p.x0) + 0.1)]
    if cls is HelicalValley:
        starts.append(np.array([0.7, -0.3, 0.2]))  # the x₁ > 0 branch
    for x in starts:
        xc = as_counted(x)
        r, c_r = traced(p.residual, xc)
        jac, c_j = traced(p.jacobian, xc)
        s, c_s = traced(p.curvature, xc, r)
        assert (c_r, c_j, c_s) == (p.residual_cost(), p.jacobian_cost(), p.curvature_cost())
        # The traced run computed the same numbers as the float run.
        for got, want in (
            (r, p.residual(x)),
            (jac, p.jacobian(x)),
            (s, p.curvature(x, p.residual(x))),
        ):
            atol = 1e-12 * np.max(np.abs(want))  # entries that cancel to ~0
            np.testing.assert_allclose(as_float(got), want, rtol=1e-12, atol=atol)
    m, n = p.m, p.n
    assert p.value_cost() == p.residual_cost() + m
    assert p.grad_cost() == p.residual_cost() + p.jacobian_cost() + m * n
    assert p.hess_cost() == p.residual_cost() + p.jacobian_cost() + p.curvature_cost() + m * n * n


@pytest.mark.parametrize("cls", MGH_PROBLEMS, ids=ids)
def test_oracle_charges_declared_costs(cls):
    p = cls()
    ledger = ops.Ledger()
    oracle = Oracle(p, ledger)
    oracle.value(p.x0)
    oracle.grad(p.x0)
    oracle.hess(p.x0)
    assert ledger.total == p.value_cost() + p.grad_cost() + p.hess_cost()
