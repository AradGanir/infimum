import numpy as np
import pytest

from infimum.core.objective import Objective
from infimum.core.state import State
from infimum.functions.rosenbrock import rosenbrock
from infimum.linesearch.stepsize import Armijo, Constant

SIGMA = 1e-4

# analytic reference; its bound methods serve as plain f / grad callables
rb = rosenbrock()


def make_state(x):
    x = np.array(x)
    return State(k=0, x=x, f=rb.f(x), g=rb.grad(x))


@pytest.mark.parametrize("x", [[-0.9, 2.0], [-1.2, 1.0], [0.0, 0.0], [3.0, -3.0]])
def test_armijo_step_satisfies_sufficient_decrease(x):
    obj = rosenbrock()
    state = make_state(x)
    d = -state.g

    alpha = Armijo(SIGMA)(obj, state, d)

    assert 0 < alpha <= 1
    assert rb.f(state.x + alpha * d) <= state.f + SIGMA * alpha * (state.g @ d)


def test_armijo_does_not_reevaluate_f_at_x():
    # on a quadratic bowl the full step along -g/2 lands on the minimiser,
    # so the first trial is accepted: exactly one evaluation
    obj = Objective(lambda x: x @ x)
    x = np.array([1.0, 2.0])
    state = State(k=0, x=x, f=x @ x, g=2 * x)

    alpha = Armijo(SIGMA)(obj, state, -x)

    assert alpha == 1.0
    assert obj.nfev == 1


def test_armijo_ascent_direction_raises():
    obj = rosenbrock()
    state = make_state([-0.9, 2.0])
    with pytest.raises(ValueError):
        Armijo(SIGMA)(obj, state, state.g)


def test_armijo_gives_up_after_max_backtracks():
    obj = rosenbrock()
    state = make_state([-0.9, 2.0])
    with pytest.raises(RuntimeError):
        Armijo(SIGMA, max_backtracks=1)(obj, state, -state.g)


def test_constant_returns_its_step():
    assert Constant(0.5)(None, None, None) == 0.5
