import math

import numpy as np
import pytest

from infimum.core import STANDARD_COLUMNS, Budget, Status, StoppingTest, Tolerances, run
from infimum.methods import GradientDescent
from infimum.methods.components.stepsize import Armijo, Constant, ExactQuadratic
from infimum.problems import ConvexQuadratic, Rosenbrock

EPS = np.finfo(float).eps

# Tests below that check the absolute gradient tolerance turn the benchmark's
# relative test (D11) off, so only gtol decides convergence.
GTOL_ONLY = StoppingTest("none")


def well_conditioned():
    return ConvexQuadratic(20, 10.0, seed=0)


# Line searches that compare f values (Armijo) cannot resolve progress once
# f − f* is near the rounding error of f, about ε·|f*| (f* is far from 0 for
# these quadratics). Targets and iteration limits below are derived from that
# floor and from each step rule's linear rate, not tuned to pass.


def rounding_floor(q):
    """A gap f − f* safely above the rounding error of evaluating f."""
    return 1e4 * EPS * max(1.0, abs(q.f_star))


def reachable_gtol(q):
    """A gradient tolerance reached before the gap falls to the rounding floor.

    f − f* ≥ ‖∇f‖²/(2L), so while ‖∇f‖ > gtol the gap stays above
    gtol²/(2L) = rounding_floor(q) and every line-search decision is
    determined by the math, not by rounding.
    """
    return math.sqrt(2 * q.eigenvalues[-1] * rounding_floor(q))


def armijo_rate(rule, mu, lipschitz):
    """Per-step contraction of f − f* for Armijo-backtracking GD on a quadratic.

    Along d = −g, f(x + αd) = f(x) − α‖g‖²(1 − αR/2) with R = gᵀAg/‖g‖² ∈ [μ, L].
    The Armijo test accepts α iff t = αR ≤ 2(1 − c1); backtracking from α0
    accepts α0 or a step whose predecessor α/ρ was rejected, so
    t ∈ [min(α0 μ, 2ρ(1 − c1)), 2(1 − c1)]. The decrease ‖g‖² φ(t)/R with
    φ(t) = t(1 − t/2) (concave, minimal at an endpoint) is at least
    φ_min ‖g‖²/L, and ‖g‖² ≥ 2μ(f − f*), hence
    f_{k+1} − f* ≤ (1 − 2 φ_min μ/L)(f_k − f*).
    """
    t_max = 2 * (1 - rule.c1)
    t_min = min(rule.alpha0 * mu, rule.rho * t_max)

    def phi(t):
        return t * (1 - t / 2)

    return 1 - 2 * min(phi(t_min), phi(t_max)) * mu / lipschitz


def iterations_to_reach(rate, gap0, gap):
    """Smallest k with rate**k * gap0 ≤ gap."""
    return math.ceil(math.log(gap / gap0) / math.log(rate))


def step_rate(step, q):
    mu, lipschitz = q.eigenvalues[0], q.eigenvalues[-1]
    kappa = lipschitz / mu
    if isinstance(step, Armijo):
        return armijo_rate(step, mu, lipschitz)
    if isinstance(step, ExactQuadratic):
        return ((kappa - 1) / (kappa + 1)) ** 2  # [nocedal2006] Thm 3.3
    # α = 1/L: each eigencomponent of x − x* shrinks by 1 − λᵢ/L ≤ 1 − 1/κ.
    assert step.alpha == 1 / lipschitz
    return (1 - 1 / kappa) ** 2


def assert_contracts(gap, rate, q):
    """Check f_{k+1} − f* ≤ rate (f_k − f*) wherever f_k − f* is above the floor."""
    slack = 10 * EPS * max(1.0, abs(q.f_star))
    checked = 0
    for before, after in zip(gap[:-1], gap[1:]):
        if before > rounding_floor(q):
            assert after <= rate * before + slack
            checked += 1
    assert checked >= 10


@pytest.mark.parametrize(
    "step", [Armijo(), Constant(1 / 10.0), ExactQuadratic()], ids=lambda s: s.label
)
def test_converges_on_a_well_conditioned_quadratic(step):
    q = well_conditioned()
    gtol = reachable_gtol(q)
    gap0 = q.value(q.x0) - q.f_star
    # After max_iter steps f − f* ≤ floor = gtol²/(2L) at the latest, and
    # ‖∇f‖² ≤ 2L(f − f*) then gives ‖∇f‖ ≤ gtol.
    max_iter = iterations_to_reach(step_rate(step, q), gap0, rounding_floor(q))
    r = run(
        GradientDescent(step),
        q,
        tolerances=Tolerances(gtol=gtol, max_iter=max_iter),
        stopping=GTOL_ONLY,
    )
    assert r.status is Status.CONVERGED
    # ‖x − x*‖ ≤ ‖∇f(x)‖ / λ_min, up to the κ·ε error in x* itself.
    err = np.linalg.norm(r.x - q.x_star)
    assert err <= gtol / q.eigenvalues[0] + 100 * 10.0 * EPS * np.linalg.norm(q.x_star)


@pytest.mark.parametrize("kappa", [10.0, 100.0])
def test_exact_line_search_contracts_at_the_theoretical_rate(kappa):
    # [nocedal2006] Thm 3.3: f_{k+1} − f* ≤ ((κ−1)/(κ+1))² (f_k − f*).
    q = ConvexQuadratic(30, kappa, seed=1)
    r = run(
        GradientDescent(ExactQuadratic()),
        q,
        tolerances=Tolerances(gtol=1e-9, max_iter=10_000),
        stopping=GTOL_ONLY,
    )
    assert r.status is Status.CONVERGED
    gap = r.trace["f"] - q.f_star
    rate = ((kappa - 1) / (kappa + 1)) ** 2
    # Evaluating f near f* has rounding of order ε·|f*|: only check above that floor.
    floor = 1e3 * EPS * max(1.0, abs(q.f_star))
    checked = 0
    for before, after in zip(gap[:-1], gap[1:]):
        if before > floor:
            assert after <= rate * before + 10 * EPS * max(1.0, abs(q.f_star))
            checked += 1
    assert checked >= 10


@pytest.mark.parametrize(
    "c1, kappa",
    # The bound is 1 − O(c1/κ): with the default c1 it is weak, so keep κ small
    # there to bound the run time if convergence ever regresses.
    [(1e-4, 10.0), (0.5, 100.0)],
)
def test_armijo_decreases_f_sufficiently_and_contracts_at_its_rate(c1, kappa):
    q = ConvexQuadratic(30, kappa, seed=2)
    rule = Armijo(c1=c1)
    rate = armijo_rate(rule, q.eigenvalues[0], q.eigenvalues[-1])
    gap0 = q.value(q.x0) - q.f_star
    max_iter = iterations_to_reach(rate, gap0, rounding_floor(q))
    r = run(
        GradientDescent(rule),
        q,
        tolerances=Tolerances(gtol=reachable_gtol(q), max_iter=max_iter),
        stopping=GTOL_ONLY,
    )
    assert r.status is Status.CONVERGED
    t = r.trace
    slack = 4 * EPS * np.abs(t["f"][:-1])
    # d = −g, so the Armijo condition reads f_{k+1} ≤ f_k − c1 α_k ‖g_k‖².
    bound = t["f"][:-1] - c1 * t["alpha"][1:] * t["grad_norm"][:-1] ** 2
    assert np.all(t["f"][1:] <= bound + slack)
    assert np.all(np.diff(t["f"]) <= slack)
    assert_contracts(t["f"] - q.f_star, rate, q)


def test_rosenbrock_reaches_tolerance_with_armijo_within_budget():
    p = Rosenbrock()
    r = run(
        GradientDescent(Armijo()),
        p,
        budget=Budget(max_calls=100_000),
        tolerances=Tolerances(gtol=1e-4, max_iter=100_000),
        stopping=GTOL_ONLY,
    )
    assert r.status is Status.CONVERGED
    assert r.trace["grad_norm"][-1] <= 1e-4
    # Near x*, ‖x − x*‖ ≲ ‖∇f‖/λ_min(∇²f(x*)) with λ_min ≈ 0.4.
    assert np.linalg.norm(r.x - p.x_star) <= 1e-3
    assert r.f - p.f_star <= 1e-7


def test_trace_has_the_contract_columns():
    q = ConvexQuadratic(4, 5.0)
    r = run(GradientDescent(Constant(0.1)), q, tolerances=Tolerances(gtol=1e-6), stopping=GTOL_ONLY)
    t = r.trace
    assert tuple(t)[: len(STANDARD_COLUMNS)] == STANDARD_COLUMNS
    assert set(t) == set(STANDARD_COLUMNS) | {"backtracks", "x"}
    K = r.n_iter + 1
    assert all(len(col) == K for col in t.values()) and t["x"].shape == (K, 4)
    assert math.isnan(t["step_norm"][0]) and math.isnan(t["alpha"][0])
    np.testing.assert_allclose(t["step_norm"][1:], np.linalg.norm(np.diff(t["x"], axis=0), axis=1))
    np.testing.assert_array_equal(t["x"][-1], r.x)
    assert r.f == t["f"][-1] and r.method == "GD (constant α=0.1)"
    assert r.problem_id == q.id and r.f_star == q.f_star


def test_x_is_not_stored_for_large_n():
    r = run(
        GradientDescent(Constant(0.1)),
        ConvexQuadratic(11, 5.0),
        tolerances=Tolerances(1e-4),
        stopping=GTOL_ONLY,
    )
    assert "x" not in r.trace


def test_cost_accounting_for_constant_step():
    n = 4
    q = ConvexQuadratic(n, 5.0)
    r = run(GradientDescent(Constant(0.1)), q, tolerances=Tolerances(gtol=1e-6), stopping=GTOL_ONLY)
    value, grad = n * n + 2 * n + 1, n * n
    initial = value + grad + n  # f, ∇f, ‖∇f‖
    per_iteration = n + value + grad + n + 1  # axpy, f, ∇f, ‖∇f‖, mul for α‖d‖
    expected = initial + per_iteration * np.arange(r.n_iter + 1)
    np.testing.assert_array_equal(r.trace["cost_total"], expected)
    np.testing.assert_array_equal(r.trace["n_value"], np.arange(r.n_iter + 1) + 1)
    np.testing.assert_array_equal(r.trace["n_grad"], np.arange(r.n_iter + 1) + 1)
    assert not r.trace["n_hess"].any()


@pytest.mark.parametrize(
    "step, scalar_ops",
    [
        # step_norm = α‖g‖ is one mul; Armijo adds 3b + 2 mul; exact adds one div.
        (Constant(0.1), lambda b: {"mul": 1}),
        (Armijo(), lambda b: {"mul": 1 + 3 * b + 2}),
        (ExactQuadratic(), lambda b: {"mul": 1, "div": 1}),
    ],
    ids=["constant", "armijo", "exact"],
)
def test_scalar_operations_are_counted_exactly(step, scalar_ops):
    from infimum.core import Context

    q = ConvexQuadratic(6, 50.0, seed=3)
    ctx = Context.create(q, tolerances=Tolerances(gtol=1e-8, max_iter=40), stopping=GTOL_ONLY)
    with ctx:
        r = GradientDescent(step).run(ctx.oracle, q.x0.copy(), ctx)
    backtracks = np.nan_to_num(r.trace["backtracks"][1:]).astype(int)
    expected = {"mul": 0, "div": 0}
    for b in backtracks:
        for op, count in scalar_ops(int(b)).items():
            expected[op] += count
    got = {op: ctx.ledger.long_ops.get(op, 0) for op in ("mul", "div")}
    assert r.n_iter > 0 and got == expected


def test_line_search_failure_is_reported():
    r = run(GradientDescent(Armijo(max_backtracks=0)), Rosenbrock())
    assert r.status is Status.LINESEARCH_FAILED
    assert r.n_iter == 0
    np.testing.assert_array_equal(r.x, [-1.2, 1.0])


def test_budget_exhaustion_is_reported():
    r = run(GradientDescent(), Rosenbrock(), budget=Budget(max_cost=500))
    assert r.status is Status.BUDGET_EXHAUSTED
    assert r.trace["cost_total"][-1] <= 500


def test_does_not_mutate_x0():
    x0 = np.array([-1.2, 1.0])
    run(GradientDescent(Constant(1e-3)), Rosenbrock(), x0=x0, tolerances=Tolerances(max_iter=50))
    np.testing.assert_array_equal(x0, [-1.2, 1.0])


@pytest.mark.parametrize("step", [Armijo(), Constant(1e-3)], ids=lambda s: s.label)
def test_is_deterministic(step):
    def go():
        return run(GradientDescent(step), Rosenbrock(), tolerances=Tolerances(max_iter=200))

    a, b = go(), go()
    assert a.status is b.status
    np.testing.assert_array_equal(a.x, b.x)
    for name in a.trace:
        if name != "time":
            np.testing.assert_array_equal(a.trace[name], b.trace[name])


def test_configuration_is_frozen_and_hashable():
    gd = GradientDescent(Armijo(c1=1e-3))
    assert gd == GradientDescent(Armijo(c1=1e-3))
    assert hash(gd) == hash(GradientDescent(Armijo(c1=1e-3)))
    with pytest.raises(AttributeError):
        gd.step = Armijo()
    with pytest.raises(TypeError):
        GradientDescent(step=0.1)
