import numpy as np
import pytest

from infimum import ops
from infimum.core import Budget, BudgetExhausted, MissingCapability, NonFiniteError, Oracle

from .toys import Broken, Sphere


def make(problem=None, **budget):
    ledger = ops.Ledger()
    return Oracle(problem or Sphere(3), ledger, Budget(**budget)), ledger


def test_calls_are_counted_per_kind_and_costs_recorded():
    oracle, ledger = make()
    x = np.ones(3)
    assert oracle.value(x) == 1.5
    oracle.value(x)
    np.testing.assert_array_equal(oracle.grad(x), x)
    oracle.hess(x)
    assert (oracle.n_value, oracle.n_grad, oracle.n_hess, oracle.n_calls) == (2, 1, 1, 4)
    assert dict(ledger.long_ops) == {"oracle.value": 8, "oracle.grad": 0, "oracle.hess": 0}
    assert dict(ledger.calls) == {"oracle.value": 2, "oracle.grad": 1, "oracle.hess": 1}
    assert ledger.total == 8


def test_cost_goes_to_the_active_descendant_ledger_and_rolls_up():
    oracle, ledger = make()
    inner = ledger.child("inner")
    with ledger, inner:
        oracle.value(np.ones(3))
    assert inner.total == 4
    assert ledger.total == 4


def test_cost_cannot_escape_into_an_unrelated_ledger():
    oracle, _ = make()
    with ops.Ledger("other"), pytest.raises(RuntimeError):
        oracle.value(np.ones(3))


def test_call_budget_refuses_the_call_that_would_exceed_it():
    problem = Sphere(3)
    oracle, ledger = make(problem, max_calls=2)
    oracle.value(np.ones(3))
    oracle.grad(np.ones(3))
    with pytest.raises(BudgetExhausted):
        oracle.value(np.ones(3))
    assert oracle.n_calls == 2
    assert len(problem.seen) == 2
    assert ledger.total == 4


def test_cost_budget_counts_ops_work_and_refuses_before_evaluating():
    problem = Sphere(3)
    oracle, ledger = make(problem, max_cost=10)
    with ledger:
        oracle.value(np.ones(3))  # 4
        ops.dot(np.ones(3), np.ones(3))  # 3 -> 7
        with pytest.raises(BudgetExhausted):
            oracle.value(np.ones(3))  # would be 11
        oracle.grad(np.ones(3))  # free: still allowed
    assert ledger.total == 7
    assert (oracle.n_value, oracle.n_grad) == (1, 1)


def test_budget_values_are_validated():
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError):
            Budget(max_cost=bad)
        with pytest.raises(ValueError):
            Budget(max_calls=bad)


@pytest.mark.parametrize("x", [np.ones(2), np.ones((3, 1)), 1.0, np.ones(4)])
def test_wrong_input_shape_raises_value_error(x):
    oracle, _ = make()
    with pytest.raises(ValueError):
        oracle.value(x)
    assert oracle.n_calls == 0


def test_non_real_input_raises_type_error():
    oracle, _ = make()
    with pytest.raises(TypeError):
        oracle.grad(np.ones(3, dtype=complex))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_input_raises_before_evaluating(bad):
    oracle, ledger = make()
    with pytest.raises(NonFiniteError):
        oracle.value(np.array([0.0, bad, 1.0]))
    assert oracle.n_calls == 0
    assert ledger.total == 0


def test_integer_input_is_accepted():
    oracle, _ = make()
    assert oracle.value(np.array([1, 0, 0])) == 0.5


@pytest.mark.parametrize("out", [np.nan, np.inf, np.array([1.0, np.nan, 0.0])])
def test_non_finite_output_raises_but_is_counted_and_charged(out):
    oracle, ledger = make(Broken(out))
    kind = "value" if np.ndim(out) == 0 else "grad"
    with pytest.raises(NonFiniteError):
        getattr(oracle, kind)(np.ones(3))
    assert oracle.n_calls == 1
    assert ledger.calls[f"oracle.{kind}"] == 1


def test_overflow_inside_the_problem_becomes_non_finite_error_without_warning():
    oracle, _ = make(Broken(None))
    oracle._problem.value = lambda x: np.float64(1e300) * np.float64(1e300)
    with pytest.raises(NonFiniteError):
        oracle.value(np.ones(3))


def test_wrong_output_shape_raises():
    oracle, _ = make(Broken(np.ones(2)))
    with pytest.raises(ValueError):
        oracle.grad(np.ones(3))
    oracle, _ = make(Broken(np.ones(3)))
    with pytest.raises(ValueError):
        oracle.value(np.ones(3))


def test_missing_capability_raises():
    oracle, _ = make(Sphere(3, hessian=False))
    with pytest.raises(MissingCapability):
        oracle.hess(np.ones(3))


def test_bad_declared_cost_raises():
    problem = Sphere(3)
    problem.value_cost = lambda: 2.5
    oracle, _ = make(problem)
    with pytest.raises(TypeError):
        oracle.value(np.ones(3))


def test_inputs_are_never_mutated_and_outputs_are_fresh():
    problem = Sphere(3)
    oracle, _ = make(problem)
    x = np.array([1.0, 2.0, 3.0])
    g = oracle.grad(x)
    assert problem.seen[-1] is not x
    assert not problem.seen[-1].flags.writeable
    g[:] = 0.0
    np.testing.assert_array_equal(x, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(problem.seen[-1], [1.0, 2.0, 3.0])


# -- Hessian–vector products (D12) ---------------------------------------------


def test_hvp_is_counted_apart_and_charged_its_declared_cost():
    oracle, ledger = make()
    v = np.array([1.0, -2.0, 0.5])
    np.testing.assert_array_equal(oracle.hvp(np.ones(3), v), v)
    oracle.hvp(np.ones(3), v)
    assert (oracle.n_hvp, oracle.n_hess, oracle.n_calls) == (2, 0, 2)
    # Sphere's default product: hess_cost() + n² = 0 + 9 per call.
    assert dict(ledger.long_ops) == {"oracle.hvp": 18}
    assert dict(ledger.calls) == {"oracle.hvp": 2}


def test_hvp_counts_against_the_call_budget():
    oracle, _ = make(max_calls=1)
    oracle.hvp(np.ones(3), np.ones(3))
    with pytest.raises(BudgetExhausted):
        oracle.hvp(np.ones(3), np.ones(3))


@pytest.mark.parametrize(
    "v, error",
    [
        (np.ones(2), ValueError),
        (np.ones((3, 1)), ValueError),
        (np.array([1.0, np.nan, 0.0]), NonFiniteError),
        (np.ones(3, dtype=complex), TypeError),
    ],
)
def test_hvp_direction_is_validated_before_evaluating(v, error):
    oracle, ledger = make()
    with pytest.raises(error):
        oracle.hvp(np.ones(3), v)
    assert oracle.n_calls == 0 and ledger.total == 0


def test_hvp_needs_the_capability():
    oracle, _ = make(Sphere(3, hessian=False))
    with pytest.raises(MissingCapability):
        oracle.hvp(np.ones(3), np.ones(3))


def test_hvp_inputs_are_read_only_copies():
    seen = []

    class Spy(Sphere):
        def hvp(self, x, v):
            seen.append(v)
            return v.copy()

    oracle, _ = make(Spy(3))
    v = np.array([1.0, 2.0, 3.0])
    out = oracle.hvp(np.ones(3), v)
    assert seen[-1] is not v and not seen[-1].flags.writeable
    out[:] = 0.0
    np.testing.assert_array_equal(v, [1.0, 2.0, 3.0])
