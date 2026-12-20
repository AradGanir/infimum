import dataclasses
import math
from dataclasses import dataclass

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from infimum import ops
from infimum.core import Budget, Capability, Oracle, Problem, Status, Tolerances, run
from infimum.methods import GradientDescent
from infimum.methods.components.stepsize import StrongWolfe
from infimum.problems import ConvexQuadratic, Rosenbrock


class Func1D(Problem):
    """A 1-D problem from callables, with zero declared oracle cost."""

    def __init__(self, value, grad):
        super().__init__(
            id="toy/func1d",
            n=1,
            x0=np.zeros(1),
            capabilities=Capability.VALUE | Capability.GRADIENT,
        )
        self._value, self._grad = value, grad

    def value(self, x):
        return self._value(float(x[0]))

    def grad(self, x):
        return np.array([self._grad(float(x[0]))])

    def value_cost(self):
        return 0

    def grad_cost(self):
        return 0


def setup(problem):
    ledger = ops.Ledger()
    return Oracle(problem, ledger, Budget()), ledger


def assert_strong_wolfe(problem, rule, x, f, g, d, step):
    """Both strong Wolfe conditions, evaluated with the rule's own arithmetic."""
    assert step.ok
    slope = float(g @ d)
    phi = problem.value(x + step.alpha * d)
    dphi = float(problem.grad(x + step.alpha * d) @ d)
    assert step.f == phi
    np.testing.assert_array_equal(step.x, x + step.alpha * d)
    assert phi <= f + step.alpha * (rule.c1 * slope)
    assert abs(dphi) <= -(rule.c2 * slope)


# -- the strong Wolfe conditions hold -------------------------------------------


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    n=st.integers(2, 6),
    log_kappa=st.floats(0.0, 4.0),
    seed=st.integers(0, 2**16),
    log_alpha_init=st.floats(-3.0, 3.0),
    c2=st.sampled_from([0.1, 0.5, 0.9]),
)
def test_strong_wolfe_on_random_quadratics(n, log_kappa, seed, log_alpha_init, c2):
    problem = ConvexQuadratic(n, 10.0**log_kappa, seed=seed)
    rng = np.random.default_rng(seed + 1)
    x = problem.x_star + rng.standard_normal(n)
    g = problem.grad(x)
    # A descent direction d = −Mg with M diagonal positive (scaled gradient).
    d = -rng.uniform(0.1, 10.0, n) * g
    rule = StrongWolfe(c2=c2, alpha_init=10.0**log_alpha_init)
    oracle, _ = setup(problem)
    f = problem.value(x)
    step = rule(oracle, x, f, g, d)
    assert_strong_wolfe(problem, rule, x, f, g, d, step)


@settings(max_examples=200, deadline=None)
@given(
    x=st.tuples(st.floats(-2.0, 2.0), st.floats(-1.0, 3.0)),
    scale=st.tuples(st.floats(0.1, 10.0), st.floats(0.1, 10.0)),
    c2=st.sampled_from([0.1, 0.9]),
)
def test_strong_wolfe_on_rosenbrock(x, scale, c2):
    problem = Rosenbrock()
    x = np.array(x)
    g = problem.grad(x)
    if np.linalg.norm(g) < 1e-8:
        return
    d = -np.array(scale) * g
    rule = StrongWolfe(c2=c2)
    oracle, _ = setup(problem)
    f = problem.value(x)
    step = rule(oracle, x, f, g, d)
    assert_strong_wolfe(problem, rule, x, f, g, d, step)


def test_quadratic_minimizer_is_found_exactly_by_cubic_interpolation():
    # φ(α) = (α − 3)²: doubling brackets [2, 4], and the cubic through
    # quadratic data is exact, so the zoom lands on α = 3.
    p = Func1D(lambda t: (t - 3.0) ** 2, lambda t: 2.0 * (t - 3.0))
    oracle, _ = setup(p)
    x = np.zeros(1)
    step = StrongWolfe(c2=1e-3)(oracle, x, 9.0, p.grad(x), np.ones(1))
    assert step.ok and step.alpha == 3.0 and step.f == 0.0
    assert step.backtracks == 3  # trials at 1, 2, 4, then 3


def test_loose_c2_accepts_the_first_step():
    p = Func1D(lambda t: (t - 3.0) ** 2, lambda t: 2.0 * (t - 3.0))
    oracle, _ = setup(p)
    x = np.zeros(1)
    step = StrongWolfe()(oracle, x, 9.0, p.grad(x), np.ones(1))
    assert step.ok and step.alpha == 1.0 and step.backtracks == 0


@pytest.mark.parametrize("alpha_init", [1e-3, 1.0, 50.0])
def test_tight_c2_finds_a_known_minimizer(alpha_init):
    # φ(α) = eᵅ − 2α has its minimizer at ln 2, where φ'' = 2. With
    # |φ'(α)| ≤ c2|φ'(0)| = c2, the mean value theorem on [ln 2, α] with
    # φ'' ≥ 1 near ln 2 gives |α − ln 2| ≤ c2.
    p = Func1D(lambda t: math.exp(t) - 2.0 * t, lambda t: math.exp(t) - 2.0)
    oracle, _ = setup(p)
    x = np.zeros(1)
    rule = StrongWolfe(c1=1e-10, c2=1e-9, alpha_init=alpha_init)
    step = rule(oracle, x, 1.0, p.grad(x), np.ones(1))
    assert step.ok
    assert abs(step.alpha - math.log(2.0)) <= 1e-9
    assert_strong_wolfe(p, rule, x, 1.0, p.grad(x), np.ones(1), step)


def test_nonconvex_1d_step_is_strong_wolfe():
    # φ(α) = (α² − 1)² − α from α = 0 along +1: φ'(0) = −1, a local
    # maximum of the quartic lies between the start and the minimizer.
    p = Func1D(lambda t: (t * t - 1.0) ** 2 - t, lambda t: 4.0 * t * (t * t - 1.0) - 1.0)
    x = np.array([0.0])
    for alpha_init in (0.1, 1.0, 5.0):
        rule = StrongWolfe(c2=0.1, alpha_init=alpha_init)
        oracle, _ = setup(p)
        step = rule(oracle, x, 1.0, p.grad(x), np.ones(1))
        assert_strong_wolfe(p, rule, x, 1.0, p.grad(x), np.ones(1), step)


# -- explicit failures ----------------------------------------------------------


@pytest.mark.parametrize("sign", [1.0, 0.0])
def test_fails_without_evaluating_on_a_non_descent_direction(sign):
    problem = Rosenbrock()
    oracle, _ = setup(problem)
    x = np.array([-1.2, 1.0])
    g = problem.grad(x)
    d = sign * g if sign else np.array([-g[1], g[0]])  # ascent, or orthogonal
    step = StrongWolfe()(oracle, x, problem.value(x), g, d)
    assert not step.ok and step.alpha == 0.0 and step.f is None
    np.testing.assert_array_equal(step.x, x)
    assert oracle.n_calls == 0


def test_fails_on_non_finite_inputs():
    oracle, _ = setup(Rosenbrock())
    x = np.array([-1.2, 1.0])
    rule = StrongWolfe()
    assert not rule(oracle, x, math.nan, np.ones(2), -np.ones(2)).ok
    assert not rule(oracle, x, 1.0, np.array([math.inf, 0.0]), -np.ones(2)).ok
    assert oracle.n_calls == 0


def unbounded():
    # φ(α) = −α: W1 always holds, W2 never does.
    return Func1D(lambda t: -t, lambda t: -1.0)


def test_fails_at_alpha_max_while_still_descending():
    oracle, _ = setup(unbounded())
    x = np.zeros(1)
    step = StrongWolfe(alpha_max=8.0)(oracle, x, 0.0, -np.ones(1), np.ones(1))
    assert not step.ok and step.f is None
    np.testing.assert_array_equal(step.x, x)
    assert oracle.n_value == 4  # α = 1, 2, 4, 8
    assert step.alpha == 8.0 and step.backtracks == 3


def test_fails_after_max_iter_trials():
    oracle, _ = setup(unbounded())
    x = np.zeros(1)
    step = StrongWolfe(max_iter=3)(oracle, x, 0.0, -np.ones(1), np.ones(1))
    assert not step.ok
    np.testing.assert_array_equal(step.x, x)
    assert oracle.n_value == 3


def test_fails_when_zoom_runs_out_of_trials():
    p = Func1D(lambda t: (t - 3.0) ** 2, lambda t: 2.0 * (t - 3.0))
    oracle, _ = setup(p)
    x = np.zeros(1)
    # Brackets [2, 4] at the third trial, then has no trial left to zoom.
    step = StrongWolfe(c2=1e-3, max_iter=3)(oracle, x, 9.0, p.grad(x), np.ones(1))
    assert not step.ok and oracle.n_value == 3


def test_fails_on_a_non_finite_trial_value():
    # Overflows beyond t = 1.5: the first trial is non-finite, and there is
    # no silent backtracking past it.
    p = Func1D(lambda t: math.inf if t > 1.5 else -t, lambda t: -1.0)
    oracle, _ = setup(p)
    x = np.zeros(1)
    step = StrongWolfe(alpha_init=2.0)(oracle, x, 0.0, -np.ones(1), np.ones(1))
    assert not step.ok and step.f is None
    np.testing.assert_array_equal(step.x, x)
    assert oracle.n_value == 1


def test_fails_when_the_conditions_are_unsatisfiable_in_floating_point():
    # A kink at 1: φ' jumps from −1 to +1, so no point has |φ'| ≤ c2 = 0.5.
    # The zoom shrinks the bracket around 1 until it collapses or the trials run out.
    p = Func1D(lambda t: abs(t - 1.0), lambda t: math.copysign(1.0, t - 1.0))
    oracle, _ = setup(p)
    x = np.zeros(1)
    step = StrongWolfe(c2=0.5, alpha_init=3.0, max_iter=200)(
        oracle, x, 1.0, -np.ones(1), np.ones(1)
    )
    assert not step.ok
    np.testing.assert_array_equal(step.x, x)
    assert oracle.n_value < 200  # stopped by the collapsed bracket, not the limit


# -- cost ------------------------------------------------------------------------


def nonzero(counts):
    return {k: v for k, v in counts.items() if v}


def half_square():
    return Func1D(lambda t: 0.5 * t * t, lambda t: t)


def test_cost_of_a_first_trial_acceptance():
    oracle, ledger = setup(half_square())
    x = np.ones(1)
    with ledger:
        step = StrongWolfe()(oracle, x, 0.5, np.ones(1), -np.ones(1))
    assert step.ok and step.alpha == 1.0
    # gᵀd (1), c1·gᵀd and c2·gᵀd (2 mul); trial: axpy (1), dot (1), W1 mul (1).
    assert nonzero(ledger.long_ops) == {"dot": 2, "axpy": 1, "mul": 3}
    assert ledger.calls["oracle.value"] == 1 and ledger.calls["oracle.grad"] == 1
    assert ledger.total_sqrts == 0


def test_cost_of_a_zoom_with_cubic_interpolation():
    # x = 1, d = −1, α_init = 3: φ(3) = 2 violates W1, so zoom on [0, 3].
    # From φ(0) = ½, φ'(0) = −1, φ(3) = 2, φ'(3) = 2: d1 = −½, d2 = 3/2 and
    # the cubic gives α = 3 − 3·4/6 = 1, the exact minimizer.
    oracle, ledger = setup(half_square())
    x = np.ones(1)
    with ledger:
        step = StrongWolfe(alpha_init=3.0)(oracle, x, 0.5, np.ones(1), -np.ones(1))
    assert step.ok and step.alpha == 1.0 and step.backtracks == 1
    # mul: setup 2, W1 tests 2, safeguard width 1, cubic 5 (3·Δφ, d1²,
    # φ'(a)φ'(b), 2·d2, (b − a)·numerator). div: 2. One square root.
    assert nonzero(ledger.long_ops) == {"dot": 3, "axpy": 2, "mul": 10, "div": 2}
    assert nonzero(ledger.sqrts) == {"sqrt": 1}
    assert ledger.calls["oracle.value"] == 2 and ledger.calls["oracle.grad"] == 2


# -- configuration ---------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"c1": 0.0},
        {"c1": 0.5, "c2": 0.5},
        {"c1": 0.6, "c2": 0.5},
        {"c2": 1.0},
        {"c1": -1e-4},
        {"c2": math.nan},
        {"alpha_init": 0.0},
        {"alpha_init": math.inf},
        {"alpha_max": 0.5},
        {"alpha_max": math.inf},
        {"max_iter": 0},
        {"max_iter": 2.0},
        {"max_iter": True},
    ],
)
def test_rejects_bad_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        StrongWolfe(**kwargs)


def test_config_is_frozen_and_labelled():
    rule = StrongWolfe()
    assert (rule.c1, rule.c2, rule.alpha_init, rule.max_iter) == (1e-4, 0.9, 1.0, 50)
    assert rule.label == "strong Wolfe"
    assert rule.requires == Capability.VALUE | Capability.GRADIENT
    with pytest.raises(AttributeError):
        rule.c1 = 0.1
    assert StrongWolfe() == StrongWolfe() and hash(StrongWolfe()) == hash(StrongWolfe())


# -- inside a method -------------------------------------------------------------


def test_gradient_descent_converges_on_rosenbrock():
    p = Rosenbrock()
    r = run(
        GradientDescent(StrongWolfe()),
        p,
        budget=Budget(max_calls=100_000),
        tolerances=Tolerances(gtol=1e-4, max_iter=100_000),
    )
    assert r.status is Status.CONVERGED
    assert r.method == "GD (strong Wolfe)"
    assert r.trace["grad_norm"][-1] <= 1e-4
    # Near x*, ‖x − x*‖ ≲ ‖∇f‖/λ_min(∇²f(x*)) with λ_min ≈ 0.4.
    assert np.linalg.norm(r.x - p.x_star) <= 1e-3
    assert r.f - p.f_star <= 1e-7


@dataclass(frozen=True)
class GradientDroppingStrongWolfe(StrongWolfe):
    """StrongWolfe without ``Step.g``, as before the rule returned it."""

    def __call__(self, oracle, x, f, g, d):
        return dataclasses.replace(super().__call__(oracle, x, f, g, d), g=None)


def test_returned_gradient_saves_one_grad_call_per_iteration():
    p = Rosenbrock()
    tol = Tolerances(max_iter=30)
    reuse = run(GradientDescent(StrongWolfe()), p, tolerances=tol, store_x=True)
    plain = run(GradientDescent(GradientDroppingStrongWolfe()), p, tolerances=tol, store_x=True)
    assert reuse.n_iter == plain.n_iter == 30
    for name in ("x", "f", "grad_norm", "alpha", "step_norm", "n_value"):
        np.testing.assert_array_equal(reuse.trace[name], plain.trace[name], err_msg=name)
    k = reuse.trace["k"]
    np.testing.assert_array_equal(reuse.trace["n_grad"], plain.trace["n_grad"] - k)
    np.testing.assert_array_equal(
        reuse.trace["cost_total"], plain.trace["cost_total"] - k * p.grad_cost()
    )
