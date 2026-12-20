"""The shared line-search loop, its preset mechanics and the GD port."""

import math
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import pytest

from infimum import ops
from infimum.core import Capability, Context, Status, StoppingTest, Tolerances, run
from infimum.methods import REGISTRY, GradientDescent
from infimum.methods.components.direction import Direction, SearchDirection, SteepestDescent
from infimum.methods.components.stepsize import Armijo, Constant, ExactQuadratic, Step
from infimum.methods.linesearch import DIRECTION_FAILED, LineSearchDescent
from infimum.problems import ConvexQuadratic, Rosenbrock

# Tests that check the absolute gradient tolerance turn the benchmark's
# relative test (D11) off, so only gtol decides convergence.
GTOL_ONLY = StoppingTest("none")


class ReferenceGD:
    """The gradient-descent loop as it was before the port (``main`` at 1e7f882).

    Kept verbatim apart from the step_norm product, which is counted now.
    """

    display_name = "reference"

    def __init__(self, step):
        self.step = step

    def run(self, oracle, x0, ctx):
        x = x0
        f = oracle.value(x)
        g = oracle.grad(x)
        grad_norm = float(ops.norm(g))
        ctx.log(k=0, f=f, grad_norm=grad_norm, x=x)
        k = 0
        while True:
            status = ctx.should_stop(k=k, f=f, grad_norm=grad_norm)
            if status is not None:
                return ctx.finish(x=x, f=f, status=status)
            d = -g
            step = self.step(oracle, x, f, g, d)
            if not step.ok:
                return ctx.finish(x=x, f=f, status=Status.LINESEARCH_FAILED)
            step_norm = step.alpha * grad_norm
            x = step.x
            f = oracle.value(x) if step.f is None else step.f
            g = oracle.grad(x)
            grad_norm = float(ops.norm(g))
            k += 1
            ctx.log(
                k=k,
                f=f,
                grad_norm=grad_norm,
                step_norm=step_norm,
                alpha=step.alpha,
                x=x,
                backtracks=step.backtracks,
            )


CASES = [
    (Armijo(), Rosenbrock(), Tolerances(gtol=1e-4, max_iter=2000)),
    (Constant(0.1), ConvexQuadratic(4, 5.0), Tolerances(gtol=1e-6)),
    (ExactQuadratic(), ConvexQuadratic(30, 100.0, seed=1), Tolerances(gtol=1e-9, max_iter=10_000)),
    (Armijo(c1=0.5), ConvexQuadratic(30, 100.0, seed=2), Tolerances(gtol=1e-6, max_iter=3000)),
]


@pytest.mark.parametrize("step, problem, tol", CASES, ids=lambda v: getattr(v, "label", None))
def test_gradient_descent_preset_reproduces_the_pre_port_loop(step, problem, tol):
    new = run(GradientDescent(step), problem, tolerances=tol, stopping=GTOL_ONLY, store_x=True)
    old = run(ReferenceGD(step), problem, tolerances=tol, stopping=GTOL_ONLY, store_x=True)
    assert new.status is old.status
    np.testing.assert_array_equal(new.x, old.x)
    assert set(new.trace) == set(old.trace)
    for name in new.trace:
        if name not in ("time", "cost_total"):
            np.testing.assert_array_equal(new.trace[name], old.trace[name], err_msg=name)
    # The only difference: the step_norm product α‖g‖ is now one counted mul.
    np.testing.assert_array_equal(
        new.trace["cost_total"] - old.trace["cost_total"], np.arange(new.n_iter + 1)
    )


@pytest.mark.parametrize("step", [Armijo(), Constant(1e-3)], ids=lambda s: s.label)
def test_gradient_descent_is_the_generic_loop_with_steepest_descent(step):
    tol = Tolerances(max_iter=300)
    a = run(GradientDescent(step), Rosenbrock(), tolerances=tol)
    b = run(LineSearchDescent(SteepestDescent(), step), Rosenbrock(), tolerances=tol)
    assert a.status is b.status and a.method == f"GD ({step.label})" == b.method
    for name in a.trace:
        if name != "time":
            np.testing.assert_array_equal(a.trace[name], b.trace[name])


def test_preset_keeps_its_public_interface():
    gd = GradientDescent(Armijo(c1=1e-3))
    assert gd.step == Armijo(c1=1e-3) and gd.direction == SteepestDescent()
    assert GradientDescent(step=Constant(0.1)).step == Constant(0.1)
    assert REGISTRY["Gradient descent"] is GradientDescent
    assert [h.name for h in GradientDescent.info.hyperparameters] == ["step"]
    with pytest.raises(TypeError):
        GradientDescent(SteepestDescent(), Armijo())  # the direction is fixed
    # A preset and the equivalent generic loop are different configurations.
    assert gd != LineSearchDescent(SteepestDescent(), Armijo(c1=1e-3))


def test_generic_loop_is_not_registered_and_validates_components():
    assert LineSearchDescent not in REGISTRY.values()
    with pytest.raises(TypeError):
        LineSearchDescent(Armijo(), Armijo())
    with pytest.raises(TypeError):
        LineSearchDescent(SteepestDescent(), SteepestDescent())


@dataclass(frozen=True)
class Ascent(Direction):
    """Returns +g once ``fail_at`` iterations have passed: not a descent direction."""

    fail_at: int = 0

    @property
    def label(self) -> str:
        return "ascent"

    def start(self, oracle, ctx, it):
        return {"k": 0}

    def __call__(self, oracle, ctx, state, it):
        if state["k"] >= self.fail_at:
            slope = float(ops.dot(it.g, it.g))
            return SearchDirection.failure("not a descent direction", slope=slope)
        return SearchDirection(ok=True, d=-it.g, info={"slope": -(it.grad_norm**2)})

    def update(self, oracle, ctx, state, old, new, search, step):
        return {"k": state["k"] + 1}


def test_a_direction_failure_stops_with_an_explicit_status():
    p = Rosenbrock()
    r = run(LineSearchDescent(Ascent(fail_at=0), Armijo()), p)
    assert r.status is DIRECTION_FAILED
    assert r.n_iter == 0
    np.testing.assert_array_equal(r.x, p.x0)
    # No step was tried: only the starting value and gradient were evaluated.
    assert r.trace["n_value"][-1] == 1 and r.trace["n_grad"][-1] == 1


def test_a_later_direction_failure_keeps_the_last_iterate_and_info_columns():
    r = run(LineSearchDescent(Ascent(fail_at=3), Constant(1e-3)), Rosenbrock())
    assert r.status is DIRECTION_FAILED and r.n_iter == 3
    np.testing.assert_array_equal(r.x, r.trace["x"][-1])
    assert list(r.trace)[-2:] == ["slope", "x"]
    assert math.isnan(r.trace["slope"][0]) and np.all(r.trace["slope"][1:] < 0)
    assert r.method == "ascent (constant α=0.001)"


@dataclass(frozen=True)
class Recorder(Direction):
    """Steepest descent that records what the loop hands to update()."""

    requires: ClassVar[Capability] = Capability.HESSIAN
    seen: list = field(default_factory=list, compare=False, hash=False)

    @property
    def label(self) -> str:
        return "rec"

    def start(self, oracle, ctx, it):
        return 0

    def __call__(self, oracle, ctx, state, it):
        return SearchDirection(ok=True, d=-it.g)  # no d_norm: the loop pays a norm

    def update(self, oracle, ctx, state, old, new, search, step):
        self.seen.append((state, old.x.copy(), new.x.copy(), new.g.copy(), step.alpha))
        return state + 1


def test_update_sees_consecutive_iterates_and_state_threads_through():
    q = ConvexQuadratic(3, 4.0, seed=6)
    rec = Recorder()
    method = LineSearchDescent(rec, Constant(0.05))
    assert method.required_capabilities == (
        Capability.VALUE | Capability.GRADIENT | Capability.HESSIAN
    )
    r = run(method, q, tolerances=Tolerances(max_iter=5), store_x=True)
    assert [s for s, *_ in rec.seen] == [0, 1, 2, 3, 4]
    xs = r.trace["x"]
    for i, (_, old, new, g_new, alpha) in enumerate(rec.seen):
        np.testing.assert_array_equal(old, xs[i])
        np.testing.assert_array_equal(new, xs[i + 1])
        np.testing.assert_array_equal(g_new, q.grad(xs[i + 1]))
        assert alpha == 0.05
    # Without d_norm the loop computes ‖d‖ (n mults) on top of α‖d‖ (1 mul).
    n = q.n
    value, grad = n * n + 2 * n + 1, n * n
    per_iteration = n + value + grad + n + n + 1  # axpy, f, ∇f, ‖∇f‖, ‖d‖, mul
    assert np.all(np.diff(r.trace["cost_total"]) == per_iteration)
    np.testing.assert_allclose(
        r.trace["step_norm"][1:], np.linalg.norm(np.diff(xs, axis=0), axis=1)
    )


def test_state_is_per_run():
    method = LineSearchDescent(Ascent(fail_at=2), Constant(1e-3))
    a = run(method, Rosenbrock())
    b = run(method, Rosenbrock())
    assert a.n_iter == b.n_iter == 2


def test_runs_inside_a_context_created_by_hand():
    q = ConvexQuadratic(4, 5.0)
    ctx = Context.create(q, tolerances=Tolerances(gtol=1e-6), stopping=GTOL_ONLY)
    with ctx:
        r = GradientDescent(Constant(0.1)).run(ctx.oracle, q.x0.copy(), ctx)
    assert r.status is Status.CONVERGED


@dataclass(frozen=True)
class GradientReturningConstant(Constant):
    """Constant step that also returns ∇f at the new point, as a Wolfe search does."""

    def __call__(self, oracle, x, f, g, d):
        step = super().__call__(oracle, x, f, g, d)
        return Step(ok=True, alpha=step.alpha, x=step.x, g=oracle.grad(step.x))


def test_loop_reuses_the_gradient_a_step_rule_returns():
    tol = Tolerances(max_iter=20)
    plain = run(GradientDescent(Constant(1e-3)), Rosenbrock(), tolerances=tol)
    reuse = run(GradientDescent(GradientReturningConstant(1e-3)), Rosenbrock(), tolerances=tol)
    for name in ("f", "grad_norm", "alpha", "step_norm", "n_value", "cost_total"):
        np.testing.assert_array_equal(plain.trace[name], reuse.trace[name])
    # One grad call per iteration either way: the rule's, not a second one.
    np.testing.assert_array_equal(reuse.trace["n_grad"], np.arange(reuse.n_iter + 1) + 1)
