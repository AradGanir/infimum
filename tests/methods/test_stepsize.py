import math

import numpy as np
import pytest

from infimum import ops
from infimum.core import Budget, Capability, Oracle
from infimum.methods.components.stepsize import Armijo, Constant, ExactQuadratic
from infimum.problems import ConvexQuadratic, Rosenbrock


def setup(problem):
    ledger = ops.Ledger()
    return Oracle(problem, ledger, Budget()), ledger


def state(oracle, x):
    f, g = oracle.value(x), oracle.grad(x)
    return x, f, g, -g


def test_constant_step():
    oracle, ledger = setup(Rosenbrock())
    x, f, g, d = state(oracle, np.array([-1.2, 1.0]))
    before = ledger.total
    with ledger:
        step = Constant(1e-3)(oracle, x, f, g, d)
    assert step.ok and step.alpha == 1e-3 and step.f is None and step.backtracks == 0
    np.testing.assert_array_equal(step.x, x - 1e-3 * g)
    assert ledger.total - before == 2  # one axpy of length 2
    assert Constant(0.5).label == "constant α=0.5"


@pytest.mark.parametrize("alpha", [0.0, -1.0, math.inf, math.nan])
def test_constant_rejects_bad_alpha(alpha):
    with pytest.raises(ValueError):
        Constant(alpha)


def test_armijo_accepts_the_first_step_with_sufficient_decrease():
    oracle, ledger = setup(Rosenbrock())
    x, f, g, d = state(oracle, np.array([-1.2, 1.0]))
    rule = Armijo()
    with ledger:
        step = rule(oracle, x, f, g, d)
    assert step.ok
    assert step.alpha == 0.5**step.backtracks
    assert step.f == oracle._problem.value(step.x)
    assert step.f <= f + rule.c1 * step.alpha * (g @ d)
    # The previous trial (twice as long) did not satisfy the condition.
    longer = x + 2 * step.alpha * d
    assert oracle._problem.value(longer) > f + rule.c1 * 2 * step.alpha * (g @ d)
    # Cost: one dot (2), then per trial one axpy (2) and one value call (4).
    trials = step.backtracks + 1
    assert ledger.long_ops["dot"] == 2
    assert ledger.long_ops["axpy"] == 2 * trials
    assert ledger.calls["oracle.value"] == 1 + trials
    # Scalars: c1·α·slope (2 mul) per trial, α ← ρα (1 mul) per backtrack.
    assert ledger.long_ops["mul"] == 3 * step.backtracks + 2
    assert "div" not in ledger.long_ops


def test_armijo_fails_on_an_ascent_direction_without_evaluating():
    oracle, ledger = setup(Rosenbrock())
    x, f, g, _ = state(oracle, np.array([-1.2, 1.0]))
    before = ledger.total
    with ledger:
        step = Armijo()(oracle, x, f, g, g)
    assert not step.ok and step.alpha == 0.0
    assert oracle.n_value == 1
    assert ledger.total - before == 2  # the slope dot only, no scalar ops
    assert "mul" not in ledger.long_ops


def test_armijo_fails_after_max_backtracks():
    oracle, ledger = setup(Rosenbrock())
    x, f, g, d = state(oracle, np.array([-1.2, 1.0]))
    with ledger:
        step = Armijo(alpha0=1.0, max_backtracks=2)(oracle, x, f, g, d)
    assert not step.ok and step.backtracks == 3 and step.alpha == 0.25
    np.testing.assert_array_equal(step.x, x)
    assert oracle.n_value == 1 + 3
    # 3 trials × 2 mul for the test, 2 contractions (none after the last trial).
    assert ledger.long_ops["mul"] == 3 * 2 + 2


def test_armijo_rejects_a_non_finite_trial_and_backtracks():
    class Cliff(Rosenbrock):
        def value(self, x):
            return math.inf if abs(x[0]) > 10 else super().value(x)

    oracle, _ = setup(Cliff())
    x, f, g, d = state(oracle, np.array([-1.2, 1.0]))
    step = Armijo()(oracle, x, f, g, d)
    assert step.ok and step.backtracks >= 5  # |−1.2 + α·215.6| ≤ 10 needs α ≤ 1/16


@pytest.mark.parametrize(
    "kwargs",
    [
        {"c1": 0.0},
        {"c1": 1.0},
        {"rho": 1.0},
        {"rho": 0.0},
        {"alpha0": 0.0},
        {"alpha0": math.inf},
        {"max_backtracks": -1},
        {"max_backtracks": 1.5},
    ],
)
def test_armijo_rejects_bad_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        Armijo(**kwargs)


def test_exact_step_minimizes_along_the_direction_on_a_quadratic():
    q = ConvexQuadratic(6, 20.0, seed=1)
    oracle, ledger = setup(q)
    x, f, g, d = state(oracle, np.ones(6))
    before = ledger.total
    with ledger:
        step = ExactQuadratic()(oracle, x, f, g, d)
    assert step.ok and step.f is None
    expected = (g @ g) / (g @ q.A @ g)
    assert step.alpha == pytest.approx(expected, rel=1e-14)
    # Exact: the new gradient is orthogonal to the search direction.
    g_new = q.grad(step.x)
    assert abs(g_new @ d) <= 1e-12 * np.linalg.norm(g_new) * np.linalg.norm(d) * 20
    assert ExactQuadratic.requires == Capability.HESSIAN
    assert ledger.long_ops["matvec"] == 36 and ledger.long_ops["dot"] == 12
    assert ledger.long_ops["div"] == 1 and "mul" not in ledger.long_ops
    # matvec, 2 dot, div for α, axpy (the Hessian call of q costs 0).
    assert ledger.total - before == 36 + 12 + 1 + 6


def test_exact_step_fails_on_negative_curvature():
    oracle, ledger = setup(Rosenbrock())
    x, f, g, _ = state(oracle, np.array([0.0, 1.0]))
    with ledger:
        step = ExactQuadratic()(oracle, x, f, g, np.array([1.0, 0.0]))
    assert not step.ok
    assert "div" not in ledger.long_ops  # α is not formed when the search fails
