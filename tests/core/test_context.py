import math

import numpy as np
import pytest

from infimum import ops
from infimum.core import STANDARD_COLUMNS, Budget, Context, Status, Tolerances

from .toys import Sphere


def make(n=3, **kwargs):
    return Context.create(Sphere(n), **kwargs)


def test_log_fills_cost_counts_and_time():
    ctx = make()
    with ctx:
        ctx.log(k=0, f=1.0)
        ctx.oracle.value(np.ones(3))
        ops.dot(np.ones(3), np.ones(3))
        ctx.log(k=1, f=0.5, grad_norm=0.1, step_norm=0.2, alpha=0.3)
    t = ctx.trace()
    np.testing.assert_array_equal(t["cost_total"], [0, 7])
    np.testing.assert_array_equal(t["n_value"], [0, 1])
    np.testing.assert_array_equal(t["n_grad"], [0, 0])
    np.testing.assert_array_equal(t["n_hess"], [0, 0])
    assert np.all(np.diff(t["time"]) >= 0) and t["time"][0] >= 0


def test_trace_has_standard_columns_with_nan_for_missing_values():
    ctx = make()
    ctx.log(k=0, f=2.0, grad_norm=1.0)
    ctx.log(k=1, f=1.0, grad_norm=0.5, step_norm=0.1, alpha=1.0)
    t = ctx.trace()
    assert tuple(t)[: len(STANDARD_COLUMNS)] == STANDARD_COLUMNS
    assert all(len(col) == 2 for col in t.values())
    assert math.isnan(t["step_norm"][0]) and math.isnan(t["alpha"][0])
    for name in ("k", "cost_total", "n_value", "n_grad", "n_hess"):
        assert t[name].dtype == np.int64
    for name in ("f", "grad_norm", "step_norm", "alpha", "time"):
        assert t[name].dtype == np.float64


def test_method_columns_keep_their_type_or_become_nan_filled_floats():
    ctx = make()
    ctx.log(k=0, f=1.0, backtracks=0, accepted=True)
    ctx.log(k=1, f=1.0, backtracks=3, accepted=False, radius=2.0)
    t = ctx.trace()
    assert list(t)[len(STANDARD_COLUMNS) :] == ["backtracks", "accepted", "radius", "x"]
    assert t["backtracks"].dtype == np.int64
    assert t["accepted"].dtype == np.bool_
    assert t["radius"].dtype == np.float64 and math.isnan(t["radius"][0])


def test_x_is_stored_for_small_n_only_unless_requested():
    small = make(10)
    small.log(k=0, f=0.0, x=np.ones(10))
    assert small.trace()["x"].shape == (1, 10)
    large = make(11)
    large.log(k=0, f=0.0, x=np.ones(11))
    assert "x" not in large.trace()
    np.testing.assert_array_equal(large.last_x, np.ones(11))
    forced = make(11, store_x=True)
    forced.log(k=0, f=0.0, x=np.ones(11))
    assert forced.trace()["x"].shape == (1, 11)


def test_logged_x_is_copied():
    ctx = make()
    x = np.ones(3)
    ctx.log(k=0, f=0.0, x=x)
    x[:] = 5.0
    np.testing.assert_array_equal(ctx.trace()["x"][0], np.ones(3))
    np.testing.assert_array_equal(ctx.last_x, np.ones(3))


def test_empty_trace_has_all_columns():
    t = make().trace()
    assert set(STANDARD_COLUMNS) <= set(t)
    assert t["x"].shape == (0, 3)


@pytest.mark.parametrize(
    "fields, error",
    [
        ({"f": 1.0}, ValueError),
        ({"k": 0}, ValueError),
        ({"k": -1, "f": 1.0}, ValueError),
        ({"k": 0.0, "f": 1.0}, ValueError),
        ({"k": 0, "f": 1.0, "cost_total": 3}, ValueError),
        ({"k": 0, "f": 1.0, "time": 3.0}, ValueError),
        ({"k": 0, "f": 1.0, "x": np.ones(2)}, ValueError),
        ({"k": 0, "f": 1.0, "extra": np.ones(2)}, TypeError),
        ({"k": 0, "f": 1.0, "extra": "text"}, TypeError),
    ],
)
def test_invalid_log_calls_are_rejected(fields, error):
    with pytest.raises(error):
        make().log(**fields)


def test_should_stop_order_and_conditions():
    ctx = make(tolerances=Tolerances(gtol=1e-3, max_iter=5), budget=Budget(max_calls=1))
    assert ctx.should_stop(k=0, f=1.0, grad_norm=1.0) is None
    assert ctx.should_stop(k=0, f=math.nan, grad_norm=0.0) is Status.NON_FINITE
    assert ctx.should_stop(k=0, grad_norm=math.inf) is Status.NON_FINITE
    assert ctx.should_stop(k=9, grad_norm=1e-3) is Status.CONVERGED
    assert ctx.should_stop(k=5, grad_norm=1.0) is Status.MAX_ITER
    ctx.oracle.value(np.ones(3))
    assert ctx.should_stop(k=1, grad_norm=1.0) is Status.BUDGET_EXHAUSTED


def test_should_stop_on_spent_cost_budget():
    ctx = make(budget=Budget(max_cost=3))
    with ctx:
        ops.dot(np.ones(3), np.ones(3))
    assert ctx.should_stop(k=0) is Status.BUDGET_EXHAUSTED


def test_tolerances_are_validated():
    for kwargs in ({"gtol": -1.0}, {"gtol": math.nan}, {"max_iter": -1}, {"max_iter": 2.0}):
        with pytest.raises(ValueError):
            Tolerances(**kwargs)


def test_child_ledger_rolls_up_and_trace_is_separate():
    ctx = make()
    with ctx:
        ops.dot(np.ones(3), np.ones(3))
        with ctx.child("inner") as inner:
            ops.dot(np.ones(3), np.ones(3))
            ctx.oracle.value(np.ones(3))
            inner.log(k=0, f=1.0)
        ctx.log(k=0, f=1.0)
    assert inner.ledger.total == 7
    assert ctx.ledger.total == 10
    assert inner.ledger.long_ops["oracle.value"] == 4
    assert ctx.children == [inner]
    # Child rows report the run-wide cumulative cost, so they share one axis.
    assert inner.trace()["cost_total"][0] == 10
    assert ctx.trace()["cost_total"][0] == 10
    assert len(ctx.trace()["k"]) == 1


def test_rng_is_seeded_and_children_get_independent_reproducible_streams():
    def draws(seed):
        ctx = make(seed=seed)
        a, b = ctx.child("a"), ctx.child("b")
        return ctx.rng.random(), a.rng.random(), b.rng.random()

    assert draws(0) == draws(0)
    assert draws(0) != draws(1)
    root, a, b = draws(0)
    assert len({root, a, b}) == 3


def test_finish_builds_result_from_rows():
    ctx = make(method="m")
    ctx.log(k=0, f=2.0, x=np.ones(3))
    ctx.log(k=1, f=1.0, x=np.zeros(3))
    r = ctx.finish(x=np.zeros(3), f=1.0, status=Status.MAX_ITER)
    assert r.n_iter == 1
    assert r.method == "m" and r.problem_id == "toy/sphere-3"
    assert r.f_star == 0.0
    np.testing.assert_array_equal(r.x_star, np.zeros(3))
    assert r.trace["x"].shape == (2, 3)
    with pytest.raises(TypeError):
        ctx.finish(x=np.zeros(3), f=1.0, status="converged")
    with pytest.raises(ValueError):
        ctx.finish(x=np.zeros(2), f=1.0, status=Status.MAX_ITER)


# -- per-row callback (D9) --------------------------------------------------------


def run_fixed_step(**kwargs):
    from .toys import FixedStep

    ctx = make(**kwargs)
    with ctx:
        result = FixedStep().run(ctx.oracle, ctx._run.problem.x0.copy(), ctx)
    return ctx, result


def test_on_row_receives_every_root_row_in_order():
    rows = []
    _, result = run_fixed_step(on_row=rows.append, tolerances=Tolerances(gtol=1e-8))
    trace = result.trace
    assert len(rows) == len(trace["k"]) > 2
    for i, row in enumerate(rows):
        for name, value in row.items():
            if name == "x":
                np.testing.assert_array_equal(value, trace["x"][i])
            else:
                assert value == trace[name][i], name
    assert set(rows[-1]) == set(trace)


def test_on_row_gets_copies_that_cannot_change_the_trace():
    def vandal(row):
        row["f"] = -1.0
        row["x"][:] = 99.0

    ctx = make(on_row=vandal)
    ctx.log(k=0, f=1.0, x=np.ones(3))
    t = ctx.trace()
    assert t["f"][0] == 1.0 and np.all(t["x"][0] == 1.0)


def test_on_row_skips_child_contexts_and_propagates_errors():
    rows = []
    ctx = make(on_row=rows.append)
    ctx.child("inner").log(k=0, f=3.0)
    ctx.log(k=0, f=1.0)
    assert [row["f"] for row in rows] == [1.0]

    def boom(row):
        raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError):
        make(on_row=boom).log(k=0, f=1.0)
    with pytest.raises(TypeError):
        make(on_row=42)


def test_runs_without_on_row_are_unchanged():
    tol = Tolerances(gtol=1e-8)
    _, plain = run_fixed_step(tolerances=tol)
    _, watched = run_fixed_step(tolerances=tol, on_row=lambda row: None)
    assert plain.status is watched.status
    np.testing.assert_array_equal(plain.x, watched.x)
    assert list(plain.trace) == list(watched.trace)
    for name in plain.trace:
        if name != "time":
            np.testing.assert_array_equal(plain.trace[name], watched.trace[name])


def test_log_fills_the_hvp_count():
    ctx = make()
    with ctx:
        ctx.log(k=0, f=1.0)
        ctx.oracle.hvp(np.ones(3), np.ones(3))
        ctx.log(k=1, f=0.5)
    t = ctx.trace()
    np.testing.assert_array_equal(t["n_hvp"], [0, 1])
    np.testing.assert_array_equal(t["n_hess"], [0, 0])
    assert t["n_hvp"].dtype == np.int64
