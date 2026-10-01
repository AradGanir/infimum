import numpy as np
import pytest

from infimum.core.history import History
from infimum.core.objective import Objective
from infimum.core.stopping import StoppingRule
from infimum.functions import rosenbrock as rb
from infimum.linesearch.directions import Newton, SteepestDescent
from infimum.linesearch.solver import LineSearchSolver
from infimum.linesearch.stepsize import Armijo, Constant

X0 = np.array([-0.9, 2.0])
XHAT = np.array([1.0, 1.0])


def rosenbrock():
    # fresh objective per test so evaluation counters start at zero
    return Objective(rb.f, rb.g, rb.H)


def test_newton_full_step_converges_in_5():
    solver = LineSearchSolver(Newton(), Constant(1), StoppingRule(gtol=1e-6))
    result = solver.solve(rosenbrock(), X0)

    assert result.status == "gtol"
    assert result.nit == 5
    np.testing.assert_allclose(result.x, XHAT, atol=1e-8)


def test_newton_armijo_converges_in_19():
    solver = LineSearchSolver(Newton(), Armijo(1e-4), StoppingRule(gtol=1e-6))
    result = solver.solve(rosenbrock(), X0)

    assert result.status == "gtol"
    assert result.nit == 19
    np.testing.assert_allclose(result.x, XHAT, atol=1e-6)


def test_newton_armijo_decreases_f_every_iteration():
    solver = LineSearchSolver(Newton(), Armijo(1e-4), StoppingRule(gtol=1e-6))
    result = solver.solve(rosenbrock(), X0)

    assert np.all(np.diff(result.history.f) < 0)


def test_steepest_descent_regression():
    # matches the original prototype: k = 14378, f = 6.05109235e-13
    solver = LineSearchSolver(SteepestDescent(), Armijo(1e-4), StoppingRule(gtol=1e-6, maxits=50000))
    result = solver.solve(rosenbrock(), X0)

    assert result.status == "gtol"
    assert result.nit == 14378
    assert result.f == pytest.approx(6.05109235e-13, rel=1e-6)


def test_stops_on_maxits():
    solver = LineSearchSolver(SteepestDescent(), Armijo(1e-4), StoppingRule(maxits=10))
    result = solver.solve(rosenbrock(), X0)

    assert result.status == "maxits"
    assert result.nit == 10


def test_start_at_minimiser_takes_no_steps():
    solver = LineSearchSolver(SteepestDescent(), Armijo(1e-4), StoppingRule())
    result = solver.solve(rosenbrock(), XHAT)

    assert result.status == "gtol"
    assert result.nit == 0


def test_result_reports_evaluation_counts():
    obj = rosenbrock()
    solver = LineSearchSolver(Newton(), Constant(1), StoppingRule(gtol=1e-6))
    result = solver.solve(obj, X0)

    # one f, grad and hess per state: the initial one plus one per iteration
    assert (result.nfev, result.ngev, result.nhev) == (6, 6, 6)


def test_history_has_one_entry_per_state():
    history = History(xhat=XHAT, store_x=True)
    solver = LineSearchSolver(Newton(), Constant(1), StoppingRule(gtol=1e-6))
    result = solver.solve(rosenbrock(), X0, history)

    n = result.nit + 1
    assert len(history.f) == len(history.gnorm) == len(history.x) == len(history.error) == n
    np.testing.assert_array_equal(history.x[0], X0)
    np.testing.assert_array_equal(history.x[-1], result.x)


def test_steepest_descent_needs_no_hessian():
    obj = rosenbrock()
    solver = LineSearchSolver(SteepestDescent(), Armijo(1e-4), StoppingRule(maxits=5))
    solver.solve(obj, X0)

    assert obj.nhev == 0


def test_integer_x0_is_accepted():
    solver = LineSearchSolver(Newton(), Constant(1), StoppingRule(gtol=1e-6))
    result = solver.solve(rosenbrock(), [0, 0])

    assert result.status == "gtol"
    np.testing.assert_allclose(result.x, XHAT, atol=1e-8)


def test_x0_must_be_one_dimensional():
    solver = LineSearchSolver(SteepestDescent(), Armijo(1e-4), StoppingRule())
    with pytest.raises(ValueError):
        solver.solve(rosenbrock(), np.zeros((2, 1)))
