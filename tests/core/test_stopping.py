"""Benchmark stopping (D11): StoppingTest, the measurement oracle and run()."""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from infimum import ops
from infimum.core import (
    Budget,
    Capability,
    Context,
    MeasurementOracle,
    Status,
    StoppingTest,
    Tolerances,
    run,
)
from infimum.methods import GradientDescent
from infimum.methods.components.stepsize import Armijo
from infimum.problems import ConvexQuadratic, Rosenbrock

from .toys import FixedStep, Sphere

NONE = StoppingTest("none")


class NoFStar(Sphere):
    """Sphere whose optimal value is not known, so only gradient tests apply."""

    def __init__(self, n=3, **kwargs):
        super().__init__(n, **kwargs)
        self.f_star = None


class Halving:
    """Derivative-free toy: x ← x/2, using values only."""

    display_name = "halving"
    required_capabilities = Capability.VALUE

    def run(self, oracle, x0, ctx):
        x = x0
        f = oracle.value(x)
        ctx.log(k=0, f=f, x=x)
        k = 0
        while (status := ctx.should_stop(k=k, f=f)) is None:
            x = ops.axpy(-0.5, x, x)
            f = oracle.value(x)
            k += 1
            ctx.log(k=k, f=f, x=x)
        return ctx.finish(x=x, f=f, status=status)


class DeclaresConvergence:
    """Toy method that decides convergence itself, without should_stop."""

    def run(self, oracle, x0, ctx):
        f = oracle.value(x0)
        ctx.log(k=0, f=f, x=x0)
        return ctx.finish(x=x0, f=f, status=Status.CONVERGED)


def first_k(ratio, tau):
    """Smallest k with ratio**k ≤ tau."""
    k = 0
    while ratio**k > tau:
        k += 1
    return k


def assert_same_method_trace(a, b):
    """Every column the method is accountable for agrees exactly (not ``time``)."""
    assert set(a.trace) == set(b.trace)
    for name in a.trace:
        if name != "time":
            np.testing.assert_array_equal(a.trace[name], b.trace[name], err_msg=name)
    np.testing.assert_array_equal(a.x, b.x)
    assert a.f == b.f or (math.isnan(a.f) and math.isnan(b.f))


# -- StoppingTest -------------------------------------------------------------


def test_defaults_and_dict_round_trip():
    s = StoppingTest()
    assert (s.test, s.tau) == ("auto", 1e-6)
    for t in (s, StoppingTest("relative_gradient", 1e-3), NONE):
        d = t.to_dict()
        assert type(d) is dict and set(d) == {"test", "tau"}
        assert StoppingTest.from_dict(d) == t
        assert hash(StoppingTest.from_dict(d)) == hash(t)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"test": "absolute"},
        {"tau": -1e-3},
        {"tau": 1.0},
        {"tau": math.nan},
        {"tau": math.inf},
        {"tau": True},
        {"tau": "1e-6"},
    ],
)
def test_invalid_stopping_test_is_rejected(kwargs):
    with pytest.raises(ValueError):
        StoppingTest(**kwargs)


def test_from_dict_rejects_unknown_keys():
    with pytest.raises(ValueError, match="gtol"):
        StoppingTest.from_dict({"test": "auto", "tau": 1e-6, "gtol": 1e-6})


def test_auto_resolves_from_the_problem():
    auto = StoppingTest()
    assert auto.resolve(Sphere(3)) == "more_wild"
    assert auto.resolve(NoFStar(3)) == "relative_gradient"
    value_only = NoFStar(3, hessian=False)
    value_only.capabilities = Capability.VALUE
    assert auto.resolve(value_only) == "none"


def test_explicit_test_the_problem_cannot_support_is_refused():
    with pytest.raises(ValueError, match="f\\*"):
        run(FixedStep(), NoFStar(3), stopping=StoppingTest("more_wild"))
    value_only = Sphere(3, hessian=False)
    value_only.capabilities = Capability.VALUE
    with pytest.raises(ValueError, match="gradients"):
        run(Halving(), value_only, stopping=StoppingTest("relative_gradient"))


def test_tolerances_have_no_absolute_gtol_by_default():
    assert Tolerances().gtol is None
    assert Tolerances(gtol=None, max_iter=3).max_iter == 3


# -- the tests fire at the right iterate --------------------------------------


@pytest.mark.parametrize("tau", [0.3, 1e-1, 1e-3, 1e-7])
def test_more_wild_fires_at_the_first_qualifying_iterate(tau):
    # FixedStep on ½‖x‖² halves x exactly, so f_k − f* = 4⁻ᵏ (f(x0) − f*).
    r = run(FixedStep(), Sphere(3), stopping=StoppingTest("more_wild", tau))
    assert r.status is Status.CONVERGED and r.stop_test == "more_wild"
    assert r.n_iter == first_k(0.25, tau)


@pytest.mark.parametrize("tau", [0.3, 1e-1, 1e-3, 1e-7])
def test_relative_gradient_fires_at_the_first_qualifying_iterate(tau):
    # ‖∇f(x_k)‖ = ‖x_k‖ = 2⁻ᵏ ‖∇f(x0)‖, exactly.
    r = run(FixedStep(), NoFStar(3), stopping=StoppingTest(tau=tau))
    assert r.status is Status.CONVERGED and r.stop_test == "relative_gradient"
    assert r.n_iter == first_k(0.5, tau)


@pytest.mark.parametrize("problem", [Rosenbrock(), ConvexQuadratic(10, 100.0, seed=3)])
@pytest.mark.parametrize("test", ["more_wild", "relative_gradient"])
def test_stops_where_a_brute_force_scan_of_the_trace_says(problem, test):
    tau = 1e-4
    method = GradientDescent(Armijo())
    ref = run(method, problem, tolerances=Tolerances(max_iter=3_000), stopping=NONE)
    xs = ref.trace["x"]
    if test == "more_wild":
        measured = np.array([problem.value(x) for x in xs]) - problem.f_star
        passes = measured <= tau * measured[0]
    else:
        measured = np.array([np.linalg.norm(problem.grad(x)) for x in xs])
        passes = measured <= tau * measured[0]
    assert passes.any(), "reference run too short to reach the test"
    expected = int(np.argmax(passes))

    r = run(
        method, problem, tolerances=Tolerances(max_iter=3_000), stopping=StoppingTest(test, tau)
    )
    assert r.status is Status.CONVERGED and r.stop_test == test
    assert r.n_iter == expected
    for name in ("f", "cost_total", "n_value", "n_grad"):
        np.testing.assert_array_equal(r.trace[name], ref.trace[name][: expected + 1])


def test_stop_test_records_which_test_decided():
    assert run(FixedStep(), Sphere(3)).stop_test == "more_wild"
    r = run(FixedStep(), Sphere(3), tolerances=Tolerances(gtol=1e-1), stopping=NONE)
    assert r.stop_test == "gtol"
    assert run(DeclaresConvergence(), Sphere(3)).stop_test == "method"
    r = run(FixedStep(), Sphere(3), tolerances=Tolerances(max_iter=2), stopping=NONE)
    assert r.status is Status.MAX_ITER and r.stop_test is None
    r = run(FixedStep(), Sphere(3), budget=Budget(max_calls=3))
    assert r.status is Status.BUDGET_EXHAUSTED and r.stop_test is None


def test_gtol_still_applies_alongside_the_protocol_test():
    # Whichever fires first ends the run: a loose gtol beats a tight τ.
    r = run(
        FixedStep(), Sphere(3), tolerances=Tolerances(gtol=0.5), stopping=StoppingTest(tau=1e-9)
    )
    assert r.stop_test == "gtol" and r.n_iter == first_k(0.5, 0.5 / np.sqrt(14.0))


# -- measurement is never charged to the method -------------------------------


@settings(max_examples=40, deadline=None)
@given(
    x0=st.lists(st.floats(-10.0, 10.0), min_size=1, max_size=6),
    tau=st.floats(1e-8, 0.5),
    test=st.sampled_from(["auto", "more_wild", "relative_gradient"]),
    f_star_known=st.booleans(),
)
def test_measurement_never_changes_method_counts(x0, tau, test, f_star_known):
    n = len(x0)
    problem = Sphere(n, x0=x0) if f_star_known else NoFStar(n, x0=x0)
    if test == "more_wild" and not f_star_known:
        test = "relative_gradient"
    measured = run(FixedStep(), problem, stopping=StoppingTest(test, tau), seed=1)
    # The same run, stopped at the same iteration by max_iter alone, with no
    # measurement at all, must have spent exactly the same.
    plain = run(
        FixedStep(), problem, tolerances=Tolerances(max_iter=measured.n_iter), stopping=NONE, seed=1
    )
    assert_same_method_trace(measured, plain)


def test_derivative_free_method_is_never_billed_for_measured_gradients():
    # No f*, so the protocol measures gradients; the method requests none.
    problem = NoFStar(4)
    r = run(Halving(), problem, stopping=StoppingTest(tau=1e-3))
    assert r.status is Status.CONVERGED and r.stop_test == "relative_gradient"
    assert r.n_iter == first_k(0.5, 1e-3)
    assert not r.trace["n_grad"].any()
    # Value calls (n+1 each) and the axpy (n) are the only charges.
    k = np.arange(r.n_iter + 1)
    np.testing.assert_array_equal(r.trace["n_value"], k + 1)
    np.testing.assert_array_equal(r.trace["cost_total"], 5 * (k + 1) + 4 * k)


def test_measurement_has_its_own_ledger_and_counts():
    problem = Sphere(3)
    ctx = Context.create(problem, stopping=StoppingTest("more_wild", 0.5))
    with ctx:
        ctx.log(k=0, f=7.0, x=problem.x0)
        assert ctx.should_stop(k=0) is None
        ctx.log(k=1, f=0.0, x=np.zeros(3))
        assert ctx.should_stop(k=1) is Status.CONVERGED
        assert ctx.should_stop(k=1) is Status.CONVERGED  # same point: not measured again
    assert ctx.oracle.n_calls == 0 and ctx.ledger.total == 0
    np.testing.assert_array_equal(ctx.trace()["n_value"], [0, 0])
    m = ctx.measurement.oracle
    assert isinstance(m, MeasurementOracle)
    # f(x0) once as the reference, then each distinct iterate once.
    assert (m.n_value, m.n_grad) == (3, 0)
    assert m.ledger.parent is None and m.ledger.total == 3 * problem.value_cost()
    assert ctx.measurement.reference == 7.0


def test_measurement_oracle_ignores_the_active_ledger():
    m = MeasurementOracle(Sphere(3))
    with ops.Ledger("method") as active:
        m.value(np.ones(3))
        m.grad(np.ones(3))
    assert active.total == 0 and dict(active.calls) == {}
    assert dict(m.ledger.calls) == {"oracle.value": 1, "oracle.grad": 1}
    assert m.budget.max_calls is None and m.budget.max_cost is None


def test_nested_contexts_skip_the_protocol_test():
    problem = Sphere(3)
    ctx = Context.create(problem, stopping=StoppingTest("more_wild", 0.5))
    with ctx:
        inner = ctx.child("inner")
        with inner:
            assert inner.should_stop(k=0, x=np.zeros(3)) is None
        assert ctx.should_stop(k=0, x=np.zeros(3)) is Status.CONVERGED
    assert ctx.measurement.oracle.n_value == 2


def test_without_an_iterate_the_protocol_test_is_skipped():
    ctx = Context.create(Sphere(3), stopping=StoppingTest("more_wild", 0.5))
    with ctx:
        ctx.log(k=0, f=0.0)  # no x
        assert ctx.should_stop(k=0, f=0.0) is None
    assert ctx.measurement.oracle.n_calls == 0


def test_measurement_time_is_tracked():
    ctx = Context.create(Sphere(3))
    with ctx:
        ctx.log(k=0, f=7.0, x=np.ones(3))
        ctx.should_stop(k=0)
    assert ctx.measurement.elapsed > 0.0


# -- D11 regression: Armijo GD no longer stalls on κ = 100 --------------------


def test_armijo_converges_on_kappa_100_under_more_wild_where_gtol_stalls():
    # With f* ≈ −984 the absolute ‖∇f‖ ≤ 1e-6 asks for f − f* ≈ 1e-13, about
    # the rounding error of f itself: Armijo cannot resolve the decrease and
    # backtracks until the budget runs out. The relative test is reachable.
    q = ConvexQuadratic(100, 100.0, seed=0)
    budget = Budget(max_calls=40_000)
    old = run(
        GradientDescent(Armijo()),
        q,
        budget=budget,
        tolerances=Tolerances(gtol=1e-6, max_iter=50_000),
        stopping=NONE,
    )
    assert old.status is Status.BUDGET_EXHAUSTED
    new = run(GradientDescent(Armijo()), q, budget=budget, tolerances=Tolerances(max_iter=50_000))
    assert new.status is Status.CONVERGED and new.stop_test == "more_wild"
    gap0 = q.value(q.x0) - q.f_star
    assert new.f - q.f_star <= 1e-6 * gap0
    assert new.trace["n_value"][-1] + new.trace["n_grad"][-1] < 2_000
