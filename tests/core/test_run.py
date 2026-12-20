import numpy as np
import pytest

from infimum.core import (
    STANDARD_COLUMNS,
    Budget,
    Capability,
    IncompatibleProblem,
    Status,
    StoppingTest,
    Tolerances,
    run,
)

from .toys import FixedStep, InPlace, Sphere


def test_run_converges_and_returns_a_complete_result():
    p = Sphere(3)
    r = run(FixedStep(), p, tolerances=Tolerances(gtol=1e-8), stopping=StoppingTest("none"))
    assert r.status is Status.CONVERGED and r.stop_test == "gtol"
    assert r.method == "fixed step" and r.problem_id == p.id
    assert r.f_star == 0.0
    np.testing.assert_allclose(r.x, 0.0, atol=1e-8)
    t = r.trace
    assert set(STANDARD_COLUMNS) <= set(t) and "noise" in t
    lengths = {len(col) for col in t.values()}
    assert lengths == {r.n_iter + 1}
    np.testing.assert_array_equal(t["k"], np.arange(r.n_iter + 1))
    np.testing.assert_array_equal(t["x"][-1], r.x)
    # Per iteration: value (n+1) + axpy (n) + norm (n), plus the initial value + norm.
    assert t["cost_total"][-1] == (4 + 3) + r.n_iter * (4 + 3 + 3)
    np.testing.assert_array_equal(t["n_value"], np.arange(r.n_iter + 1) + 1)


def test_run_stops_at_max_iter():
    r = run(FixedStep(), Sphere(3), tolerances=Tolerances(gtol=0.0, max_iter=4))
    assert r.status is Status.MAX_ITER and r.n_iter == 4


def test_budget_exhaustion_returns_last_logged_point():
    r = run(FixedStep(), Sphere(3), budget=Budget(max_calls=7), tolerances=Tolerances(gtol=0.0))
    assert r.status is Status.BUDGET_EXHAUSTED
    # 2 calls per iteration: rows 0..2 complete, the 7th call is a value at k=3.
    assert r.n_iter == 2
    np.testing.assert_array_equal(r.x, r.trace["x"][-1])
    assert r.f == r.trace["f"][-1]


def test_cost_budget_is_never_exceeded_by_oracle_calls():
    r = run(FixedStep(), Sphere(3), budget=Budget(max_cost=50), tolerances=Tolerances(gtol=0.0))
    assert r.status is Status.BUDGET_EXHAUSTED
    assert r.trace["cost_total"][-1] <= 50


def test_non_finite_start_value_gives_non_finite_status():
    class Overflow(Sphere):
        def value(self, x):
            return 1e308 * 10.0

    r = run(FixedStep(), Overflow(3))
    assert r.status is Status.NON_FINITE
    assert r.n_iter == 0 and len(r.trace["k"]) == 0
    np.testing.assert_array_equal(r.x, [1.0, 2.0, 3.0])
    assert np.isnan(r.f)


def test_missing_capability_is_refused():
    class NeedsHessian(FixedStep):
        required_capabilities = Capability.VALUE | Capability.HESSIAN

    with pytest.raises(IncompatibleProblem, match="HESSIAN"):
        run(NeedsHessian(), Sphere(3, hessian=False))
    assert run(NeedsHessian(), Sphere(3)).status is Status.CONVERGED


def test_x0_is_never_mutated():
    x0 = np.array([1.0, 2.0, 3.0])
    r = run(InPlace(), Sphere(3), x0=x0)
    np.testing.assert_array_equal(x0, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(r.x, [7.0, 7.0, 7.0])


@pytest.mark.parametrize("x0", [np.ones(2), [1.0, np.nan, 0.0]])
def test_invalid_x0_is_rejected(x0):
    with pytest.raises(ValueError):
        run(FixedStep(), Sphere(3), x0=x0)


def test_run_must_return_a_result():
    class NoResult:
        def run(self, oracle, x0, ctx):
            return None

    with pytest.raises(TypeError):
        run(NoResult(), Sphere(3))


def test_runs_are_deterministic_for_a_seed():
    def go(seed):
        return run(FixedStep(), Sphere(3), seed=seed, tolerances=Tolerances(gtol=1e-6)).trace

    a, b, c = go(5), go(5), go(6)
    for name in a:
        if name != "time":
            np.testing.assert_array_equal(a[name], b[name])
    assert not np.array_equal(a["noise"], c["noise"])
