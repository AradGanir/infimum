"""Contract tests for direction components (run over every Direction subclass)."""

import dataclasses
import importlib
import pkgutil

import numpy as np
import pytest

import infimum
from infimum import ops
from infimum.core import Capability, Context, Tolerances
from infimum.methods.components.direction import (
    Direction,
    Iterate,
    SearchDirection,
    SteepestDescent,
)
from infimum.methods.components.stepsize import Step
from infimum.problems import ConvexQuadratic, Rosenbrock

# Example configurations for directions whose constructor needs arguments.
EXAMPLES: dict = {}


def all_directions():
    for mod in pkgutil.walk_packages(infimum.__path__, "infimum."):
        importlib.import_module(mod.name)
    found, stack = [], list(Direction.__subclasses__())
    while stack:
        cls = stack.pop()
        stack.extend(cls.__subclasses__())
        if cls.__module__.startswith("infimum."):
            found.append(cls)
    return sorted(found, key=lambda c: c.__qualname__)


DIRECTIONS = [EXAMPLES.get(cls, cls)() for cls in all_directions()]


def test_steepest_descent_is_discovered():
    assert any(isinstance(d, SteepestDescent) for d in DIRECTIONS)


def iterate(oracle, x):
    g = oracle.grad(x)
    return Iterate(x=x, f=oracle.value(x), g=g, grad_norm=float(np.linalg.norm(g)))


def contexts(problem):
    ctx = Context.create(problem, tolerances=Tolerances())
    return ctx, ctx.oracle


@pytest.mark.parametrize("direction", DIRECTIONS, ids=lambda d: type(d).__name__)
class TestDirectionContract:
    def test_is_a_frozen_hashable_dataclass(self, direction):
        assert dataclasses.is_dataclass(direction)
        assert direction.__dataclass_params__.frozen
        assert hash(direction) == hash(dataclasses.replace(direction))
        assert direction == dataclasses.replace(direction)

    def test_declares_label_and_capabilities(self, direction):
        assert isinstance(direction.label, str) and direction.label
        assert isinstance(direction.requires, Capability)

    @pytest.mark.parametrize(
        "problem", [Rosenbrock(), ConvexQuadratic(5, 30.0, seed=4)], ids=lambda p: p.id
    )
    def test_gives_a_finite_descent_direction_and_leaves_inputs_alone(self, direction, problem):
        if direction.requires & ~problem.capabilities:
            pytest.skip("problem lacks a capability the direction needs")
        ctx, oracle = contexts(problem)
        with ctx:
            it = iterate(oracle, problem.x0.copy())
            snapshot = (it.x.copy(), it.g.copy())
            state = direction.start(oracle, ctx, it)
            search = direction(oracle, ctx, state, it)
        assert isinstance(search, SearchDirection) and search.ok
        d = search.d
        assert d.shape == (problem.n,) and d.dtype == np.float64 and np.all(np.isfinite(d))
        assert d is not it.g and d is not it.x
        assert it.g @ d < 0
        if search.d_norm is not None:
            assert search.d_norm == pytest.approx(np.linalg.norm(d), rel=4 * np.finfo(float).eps)
        np.testing.assert_array_equal(it.x, snapshot[0])
        np.testing.assert_array_equal(it.g, snapshot[1])

    def test_is_deterministic_and_updates_state(self, direction):
        problem = ConvexQuadratic(4, 10.0, seed=5)
        if direction.requires & ~problem.capabilities:
            pytest.skip("problem lacks a capability the direction needs")

        def two_iterations():
            ctx, oracle = contexts(problem)
            with ctx:
                it = iterate(oracle, problem.x0.copy())
                state = direction.start(oracle, ctx, it)
                first = direction(oracle, ctx, state, it)
                x_new = ops.axpy(1e-3, first.d, it.x)
                new = iterate(oracle, x_new)
                step = Step(ok=True, alpha=1e-3, x=x_new)
                state = direction.update(oracle, ctx, state, it, new, first, step)
                second = direction(oracle, ctx, state, new)
            return first.d, second.d

        a, b = two_iterations(), two_iterations()
        for u, v in zip(a, b):
            np.testing.assert_array_equal(u, v)


def test_steepest_descent_is_the_negative_gradient_at_no_cost():
    problem = Rosenbrock()
    ctx, oracle = contexts(problem)
    it = iterate(oracle, problem.x0.copy())
    before = ctx.ledger.total
    with ctx:
        search = SteepestDescent()(oracle, ctx, None, it)
    np.testing.assert_array_equal(search.d, -it.g)
    assert search.d_norm == it.grad_norm and search.info == {}
    assert ctx.ledger.total == before
    assert SteepestDescent().label == "GD" and SteepestDescent.requires == Capability.NONE


def test_search_direction_validates_its_fields():
    with pytest.raises(ValueError):
        SearchDirection(ok=True, d=None)
    with pytest.raises(ValueError):
        SearchDirection(ok=False, d=None)  # a failure needs a reason
    with pytest.raises(ValueError):
        SearchDirection(ok=True, d=np.ones(2), info={"alpha": 1.0})  # loop-owned column
    with pytest.raises(TypeError):
        SearchDirection(ok=True, d=np.ones(2), info={"inner": np.ones(2)})
    failed = SearchDirection.failure("not a descent direction", curvature=-1.0)
    assert not failed.ok and failed.d is None and failed.info == {"curvature": -1.0}


def test_base_direction_is_abstract():
    with pytest.raises(NotImplementedError):
        Direction().label  # noqa: B018
    with pytest.raises(NotImplementedError):
        Direction()(None, None, None, None)
    assert Direction().start(None, None, None) is None
    assert Direction().update(None, None, "s", None, None, None, None) == "s"
