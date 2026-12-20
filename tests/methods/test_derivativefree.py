"""Nelder–Mead and compass search: contracts, convergence claims, exact costs."""

from __future__ import annotations

import math

import numpy as np
import pytest

from infimum.core import (
    Budget,
    Capability,
    Context,
    IncompatibleProblem,
    Problem,
    Status,
    Tolerances,
    run,
)
from infimum.methods import REGISTRY, CompassSearch, NelderMead
from infimum.methods.derivativefree.nelder_mead import (
    EXPAND,
    INSIDE_CONTRACT,
    OUTSIDE_CONTRACT,
    REFLECT,
)
from infimum.problems import ConvexQuadratic, Rosenbrock

EPS = np.finfo(np.float64).eps
METHODS = (NelderMead(), NelderMead(adaptive=True), CompassSearch(), CompassSearch(phi=2.0))
LONG = Tolerances(max_iter=100_000)


class ValueOnly(Problem):
    """``f(x) = Σ wᵢ (xᵢ − cᵢ)²`` with only the VALUE capability; grad/hess raise."""

    def __init__(self, n=2, x0=None, cost=3):
        self.w = np.arange(1.0, n + 1)
        self.c = np.linspace(-1.0, 1.0, n) if n > 1 else np.array([0.5])
        self.cost = cost
        super().__init__(
            id=f"test/value-only-{n}",
            n=n,
            x0=np.ones(n) if x0 is None else x0,
            x_star=self.c,
            f_star=0.0,
            capabilities=Capability.VALUE,
        )

    def value(self, x):
        return float(self.w @ (x - self.c) ** 2)

    def grad(self, x):  # pragma: no cover - must never be called
        raise AssertionError("gradient requested")

    def value_cost(self):
        return self.cost


class McKinnon(Problem):
    """McKinnon's function on ℝ² ([mckinnon1998] eq. (1)).

    ``f(x, y) = θφ|x|^τ + y + y²`` for ``x ≤ 0``, ``θx^τ + y + y²`` for
    ``x > 0``; strictly convex, minimizer ``(0, −½)``, ``f* = −¼``.
    """

    def __init__(self, tau=2.0, theta=6.0, phi=60.0):
        self.tau, self.theta, self.phi = tau, theta, phi
        super().__init__(
            id=f"test/mckinnon-{tau:g}-{theta:g}-{phi:g}",
            n=2,
            x0=[0.0, 0.0],
            x_star=[0.0, -0.5],
            f_star=-0.25,
            capabilities=Capability.VALUE,
        )

    def value(self, x):
        a = (
            self.theta * self.phi * abs(x[0]) ** self.tau
            if x[0] <= 0
            else self.theta * x[0] ** self.tau
        )
        return float(a + x[1] + x[1] ** 2)

    def value_cost(self):
        return 4


# McKinnon's starting simplex: (0, 0), (1, 1) and ((1 + √33)/8, (1 − √33)/8).
MCKINNON_OFFSETS = ((1.0, 1.0), ((1 + math.sqrt(33)) / 8, (1 - math.sqrt(33)) / 8))


def _ledger_run(method, problem, x0=None, tolerances=None):
    ctx = Context.create(problem, tolerances=tolerances)
    start = np.array(problem.x0 if x0 is None else x0, dtype=np.float64)
    with ctx:
        result = method.run(ctx.oracle, start, ctx)
    return result, ctx.ledger


# -- registry and configuration --------------------------------------------------


def test_registered_with_value_only():
    assert REGISTRY["Nelder–Mead"] is NelderMead
    assert REGISTRY["Compass search"] is CompassSearch
    for cls, ref in ((NelderMead, "nelder1965"), (CompassSearch, "kolda2003")):
        assert cls.info.requires == Capability.VALUE
        assert cls.info.category == "derivativefree"
        assert cls.info.reference == ref
    assert NelderMead(adaptive=True).display_name == "Nelder–Mead (adaptive)"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"init": "random"},
        {"init_step": 0.0},
        {"init_zero_step": -1.0},
        {"xtol": math.nan},
        {"ftol": -1e-3},
        {"offsets": ((1.0, 0.0), (2.0, 0.0))},  # degenerate
        {"offsets": ((1.0, 0.0),)},  # not square
        {"offsets": ((1.0, math.inf), (0.0, 1.0))},
    ],
)
def test_nelder_mead_rejects_bad_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        NelderMead(**kwargs)


def test_nelder_mead_rejects_mutable_offsets_and_wrong_dimension():
    with pytest.raises(TypeError):
        NelderMead(offsets=[[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(TypeError):
        NelderMead(adaptive=1)
    with pytest.raises(ValueError, match="offsets"):
        run(NelderMead(offsets=((1.0,),)), ValueOnly(2))
    with pytest.raises(ValueError, match="n ≥ 2"):
        run(NelderMead(adaptive=True), ValueOnly(1))


@pytest.mark.parametrize(
    "kwargs",
    [{"delta0": 0.0}, {"theta": 1.0}, {"theta": 0.0}, {"phi": 0.5}, {"delta_tol": 0.0}],
)
def test_compass_rejects_bad_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        CompassSearch(**kwargs)


def test_configs_are_hashable():
    assert hash(NelderMead(offsets=MCKINNON_OFFSETS)) == hash(NelderMead(offsets=MCKINNON_OFFSETS))
    assert len({CompassSearch(), CompassSearch(phi=2.0), CompassSearch()}) == 2


# -- contracts ---------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS, ids=lambda m: repr(m))
def test_never_requests_a_gradient(method):
    # A value-only problem raises if anything but f is requested ...
    result = run(method, ValueOnly(3), tolerances=LONG)
    assert result.status is Status.STEP_TOLERANCE
    # ... and on a problem that offers derivatives, none are used.
    result = run(method, Rosenbrock(), tolerances=Tolerances(max_iter=200))
    assert np.all(result.trace["n_grad"] == 0) and np.all(result.trace["n_hess"] == 0)


def test_refuses_a_problem_without_values():
    class NoValue(ValueOnly):
        def __init__(self):
            super().__init__(2)
            self.capabilities = Capability.GRADIENT

    for method in (NelderMead(), CompassSearch()):
        with pytest.raises(IncompatibleProblem):
            run(method, NoValue())


@pytest.mark.parametrize("method", METHODS, ids=lambda m: repr(m))
def test_trace_contract(method):
    problem = Rosenbrock()
    result = run(method, problem, tolerances=Tolerances(max_iter=50))
    trace = result.trace
    lengths = {len(col) for col in trace.values()}
    assert lengths == {result.n_iter + 1}
    assert trace["f"][0] == problem.value(problem.x0)
    np.testing.assert_array_equal(trace["x"][0], problem.x0)
    # Gradient-based columns are not available: NaN throughout, never a number.
    assert np.all(np.isnan(trace["grad_norm"]))
    assert np.all(np.isnan(trace["alpha"]))
    # Values never increase: the best vertex / current iterate only improves.
    assert np.all(np.diff(trace["f"][1:]) <= 0)
    assert result.f == trace["f"][-1]
    np.testing.assert_array_equal(result.x, trace["x"][-1])


@pytest.mark.parametrize("method", METHODS, ids=lambda m: repr(m))
def test_deterministic_and_does_not_mutate_x0(method):
    problem = ConvexQuadratic(4, 10.0, seed=3)
    x0 = np.linspace(-1.0, 2.0, 4)
    keep = x0.copy()
    a = run(method, problem, x0=x0, tolerances=LONG)
    b = run(method, problem, x0=x0, tolerances=LONG)
    np.testing.assert_array_equal(x0, keep)
    assert a.status is b.status and a.n_iter == b.n_iter
    for name in a.trace:
        if name != "time":
            np.testing.assert_array_equal(a.trace[name], b.trace[name])


@pytest.mark.parametrize("method", METHODS, ids=lambda m: repr(m))
@pytest.mark.parametrize("max_calls", [1, 2, 7, 40])
def test_respects_the_call_budget(method, max_calls):
    result = run(method, ConvexQuadratic(3, 10.0), budget=Budget(max_calls=max_calls))
    assert result.status is Status.BUDGET_EXHAUSTED
    assert result.trace["n_value"][-1] <= max_calls


@pytest.mark.parametrize("method", METHODS, ids=lambda m: repr(m))
def test_max_iter(method):
    result = run(method, Rosenbrock(), tolerances=Tolerances(max_iter=5))
    assert result.status is Status.MAX_ITER and result.n_iter == 5


# -- convergence -------------------------------------------------------------------


def _distance_allowance(problem, xtol=1e-8):
    # The simplex test bounds the simplex's extent by xtol·max(1, ‖v₀‖∞), not
    # the best vertex's distance to x*; allow a factor 100 on top of it.
    return 100 * xtol * max(1.0, float(np.max(np.abs(problem.x_star))))


@pytest.mark.parametrize("n", [2, 5])
@pytest.mark.parametrize("kappa", [1.0, 10.0, 100.0])
@pytest.mark.parametrize("adaptive", [False, True])
def test_nelder_mead_solves_convex_quadratics(n, kappa, adaptive):
    problem = ConvexQuadratic(n, kappa, seed=1)
    result = run(NelderMead(adaptive=adaptive), problem, tolerances=LONG)
    assert result.status is Status.STEP_TOLERANCE
    assert np.max(np.abs(result.x - problem.x_star)) <= _distance_allowance(problem)


@pytest.mark.parametrize("kappa", [1.0, 10.0, 100.0])
def test_adaptive_nelder_mead_solves_n10_quadratics(kappa):
    problem = ConvexQuadratic(10, kappa, seed=1)
    result = run(NelderMead(adaptive=True), problem, tolerances=LONG)
    assert result.status is Status.STEP_TOLERANCE
    assert np.max(np.abs(result.x - problem.x_star)) <= _distance_allowance(problem)


def test_standard_nelder_mead_stagnates_in_n10_and_says_so():
    # Known weakness motivating [gao2012]: with the standard coefficients the
    # simplex collapses away from x* in moderate dimension. The run must end
    # with STEP_TOLERANCE (the method's own test), not CONVERGED.
    problem = ConvexQuadratic(10, 10.0, seed=1)
    result = run(NelderMead(), problem, tolerances=LONG)
    assert result.status is Status.STEP_TOLERANCE
    assert np.max(np.abs(result.x - problem.x_star)) > 1e-2


@pytest.mark.parametrize("adaptive", [False, True])
def test_nelder_mead_solves_rosenbrock(adaptive):
    problem = Rosenbrock()
    result = run(NelderMead(adaptive=adaptive), problem, tolerances=LONG)
    assert result.status is Status.STEP_TOLERANCE
    assert np.max(np.abs(result.x - problem.x_star)) <= _distance_allowance(problem)
    assert result.f <= 1e-14


def test_nelder_mead_one_dimensional_strictly_convex():
    # [lagarias1998] §4: in 1-D, NM converges to the minimizer of a strictly
    # convex function.
    problem = ValueOnly(1, x0=[7.0])
    result = run(NelderMead(), problem, tolerances=LONG)
    assert result.status is Status.STEP_TOLERANCE
    assert abs(result.x[0] - 0.5) <= _distance_allowance(problem)


@pytest.mark.parametrize("params", [(2.0, 6.0, 60.0), (3.0, 6.0, 400.0), (1.0, 15.0, 10.0)])
def test_nelder_mead_stagnates_on_mckinnon_with_an_honest_status(params):
    # [mckinnon1998]: from this simplex every step is an inside contraction and
    # the simplex shrinks onto the non-stationary point (0, 0).
    problem = McKinnon(*params)
    result = run(NelderMead(offsets=MCKINNON_OFFSETS), problem, tolerances=LONG)
    assert result.status is Status.STEP_TOLERANCE
    assert result.status is not Status.CONVERGED
    np.testing.assert_array_equal(result.x, [0.0, 0.0])
    assert result.f - problem.f_star == 0.25
    assert np.all(result.trace["move"][1:] == INSIDE_CONTRACT)
    # Compass search, which has a convergence theory for smooth f, solves it.
    if params[0] > 1:
        other = run(CompassSearch(), problem, tolerances=LONG)
        assert other.status is Status.STEP_TOLERANCE
        np.testing.assert_allclose(other.x, problem.x_star, atol=1e-7)


def _check_compass_gradient_bound(problem, result, theta, lipschitz, value_error):
    # [kolda2003] §3: at an unsuccessful iteration with step Δ_k, in exact
    # arithmetic ‖∇f(x_k)‖ ≤ √n · M · Δ_k / 2 (f(x ± Δeᵢ) ≥ f(x) and Taylor give
    # |∂ᵢf| ≤ MΔ/2). With values computed to within e_f each comparison can be
    # wrong by 2e_f, adding 2e_f/Δ_k per coordinate. The run ends right after
    # an unsuccessful poll whose Δ_k is the final delta / θ.
    assert not result.trace["success"][-1]
    delta_k = result.trace["delta"][-1] / theta
    g = np.linalg.norm(problem.grad(result.x))
    bound = math.sqrt(problem.n) * (lipschitz * delta_k / 2 + 2 * value_error / delta_k)
    assert g <= bound
    return bound


def _quadratic_value_error(problem, x):
    # Standard bound for the computed ½xᵀAx − bᵀx: γ_n-type, with γ ≈ (n + 2)ε
    # on the absolute values of the terms ([higham2002] §3.1).
    terms = 0.5 * np.abs(x) @ (np.abs(problem.A) @ np.abs(x)) + np.abs(problem.b) @ np.abs(x)
    return 2 * (problem.n + 2) * EPS * terms


@pytest.mark.parametrize("n", [2, 5, 10])
@pytest.mark.parametrize("kappa", [1.0, 10.0, 100.0])
@pytest.mark.parametrize("phi", [1.0, 2.0])
def test_compass_solves_convex_quadratics_within_its_gradient_bound(n, kappa, phi):
    problem = ConvexQuadratic(n, kappa, seed=1)
    method = CompassSearch(phi=phi)
    result = run(method, problem, tolerances=LONG)
    assert result.status is Status.STEP_TOLERANCE
    e_f = _quadratic_value_error(problem, result.x)
    gbound = _check_compass_gradient_bound(
        problem, result, method.theta, problem.eigenvalues[-1], e_f
    )
    # Strong convexity: ‖x − x*‖ ≤ ‖∇f(x)‖ / λ₁; x* itself is exact to κ·ε.
    err = np.linalg.norm(result.x - problem.x_star)
    assert err <= gbound / problem.eigenvalues[0] + 10 * kappa * EPS * np.linalg.norm(
        problem.x_star
    )


def test_compass_solves_rosenbrock():
    problem = Rosenbrock()
    method = CompassSearch()
    result = run(method, problem, tolerances=LONG)
    assert result.status is Status.STEP_TOLERANCE
    # Local Lipschitz constant of ∇f within a step of x: ‖∇²f(x)‖₂ with 1 % margin.
    # f = 100(x₂ − x₁²)² + (1 − x₁)² is computed to within a few ε·(its terms).
    lipschitz = 1.01 * np.linalg.norm(problem.hess(result.x), 2)
    x1, x2 = result.x
    e_f = 10 * EPS * (100 * (abs(x2) + x1 * x1) ** 2 + (1 + abs(x1)) ** 2)
    _check_compass_gradient_bound(problem, result, method.theta, lipschitz, e_f)
    assert np.max(np.abs(result.x - problem.x_star)) <= 1e-4


# -- exact costs -------------------------------------------------------------------


def test_nelder_mead_exact_costs_by_hand():
    # n = 1, f(x) = (x − ½)², x0 = 1, absolute initial step 1: v = (1, 2),
    # f = (¼, 9/4). Setup: f(1), 1/n (1 div), f(2). Iteration 1: termination
    # test (2 mul); centroid xbar = 1 (axpy); xr = xbar + (xbar − 2) = 0 (axpy),
    # fr = ¼ ties f₀ = f_{n−1}, so no expansion or reflection; fr < fₙ gives an
    # outside contraction xc = 1 + ½(0 − 1) = ½ (axpy), fc = 0 ≤ fr: accepted.
    problem = ValueOnly(1, x0=[1.0], cost=5)
    method = NelderMead(init="absolute", init_step=1.0)
    result, ledger = _ledger_run(method, problem, tolerances=Tolerances(max_iter=1))
    assert result.status is Status.MAX_ITER
    assert result.trace["move"][1] == OUTSIDE_CONTRACT
    assert result.trace["n_value"].tolist() == [1, 4]
    np.testing.assert_array_equal(result.x, [0.5])
    assert dict(ledger.long_ops) == {"oracle.value": 20, "div": 1, "mul": 2, "axpy": 3}
    assert result.trace["cost_total"].tolist() == [5, 26]
    assert ledger.total == 26


def test_nelder_mead_cost_per_iteration_formula():
    # Every evaluated trial point is one axpy of length n, plus one for the
    # centroid and 2 mul for the termination test:
    #   Δcost_k = 2 + n·(1 + Δn_value) + c_f·Δn_value.
    # Row 1 also holds the setup: 1 div, one mul per nonzero x0ᵢ (relative rule),
    # 2 mul for the adaptive coefficients.
    for method in (NelderMead(), NelderMead(adaptive=True)):
        problem = Rosenbrock()
        n, cf = problem.n, problem.value_cost()
        result, ledger = _ledger_run(method, problem, tolerances=Tolerances(max_iter=300))
        cost, nv = result.trace["cost_total"], result.trace["n_value"]
        assert cost[0] == cf and nv[0] == 1
        d_nv = np.diff(nv)
        expected = 2 + n * (1 + d_nv) + cf * d_nv
        # The n setup vertices are evaluated without an axpy (one coordinate changes).
        expected[0] += 1 + n + (2 if method.adaptive else 0) - n * n
        np.testing.assert_array_equal(np.diff(cost), expected)
        # The run ends on the simplex test, whose 2 mul come after the last row.
        assert result.status is Status.STEP_TOLERANCE
        assert ledger.total == cost[-1] + 2
        moves = set(result.trace["move"][1:].astype(int).tolist())
        assert {REFLECT, EXPAND, INSIDE_CONTRACT} <= moves


def test_compass_exact_costs():
    # Polling is additions only; each delta update is one mul (none when φ = 1
    # on a success).
    for method in (CompassSearch(), CompassSearch(phi=2.0, delta0=0.3)):
        problem = ValueOnly(3, cost=7)
        result, ledger = _ledger_run(method, problem, tolerances=Tolerances(max_iter=60))
        trace = result.trace
        success = trace["success"][1:].astype(bool)
        updates = (~success) | (method.phi != 1.0)
        np.testing.assert_array_equal(
            np.diff(trace["cost_total"]), 7 * np.diff(trace["n_value"]) + updates
        )
        assert set(ledger.long_ops) <= {"oracle.value", "mul"}
        # step_norm is the nominal step on success, 0 otherwise.
        delta_before = trace["delta"][:-1]
        np.testing.assert_array_equal(trace["step_norm"][1:], np.where(success, delta_before, 0.0))


@pytest.mark.parametrize("method", METHODS, ids=lambda m: repr(m))
def test_per_row_callback_sees_every_logged_row(method):
    # D9 live runs: the context's callback fires once per trace row, in order.
    problem = Rosenbrock()
    rows = []
    ctx = Context.create(problem, tolerances=Tolerances(max_iter=30), on_row=rows.append)
    with ctx:
        result = method.run(ctx.oracle, np.array(problem.x0), ctx)
    trace = result.trace
    assert len(rows) == len(trace["k"]) == result.n_iter + 1
    assert [row["k"] for row in rows] == trace["k"].tolist()
    assert [row["f"] for row in rows] == trace["f"].tolist()
    assert [row["cost_total"] for row in rows] == trace["cost_total"].tolist()
    np.testing.assert_array_equal(np.array([row["x"] for row in rows]), trace["x"])
