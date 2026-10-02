"""
Implements the functions and the starting conditions, as well as solves, the functions in the Moré, Garbow & Hillstrom Paper
"""
import numpy as np

from infimum.core.objective import Objective
from infimum.linesearch.directions import Direction, Newton
from infimum.linesearch.stepsize import StepSize, Armijo, Constant
from infimum.core.stopping import StoppingRule
from infimum.linesearch.solver import LineSearchSolver
from infimum.core.history import History

from infimum.core.objective import check_derivatives_random

#from infimum.functions.rosenbrock import rosenbrock


# Define Functions Directly From the Paper!

def rosenbrock_function():
    """
    n=2, m=2
    f_1(x) = 10(x_2-x_1^2)
    f_2(x) = 1 - x_1
    x_0 = (-1.2, 1)
    f = 0 at [1,1]
    """
    def f(x):
        return 100*(x[1]-x[0]**2)**2 + (1-x[0])**2
    def grad(x):
        return np.array([-400*x[0]*(x[1] - x[0] ** 2)  - 2*(1-x[0]), 200 * (x[1] - x[0] ** 2)])
    def hess(x):
        return np.array([[1200 * x[0]**2 - 400*x[1]+2, -400*x[0]], [-400*x[0], 200]])

    x0 = [-1.2, 1]
    xhat = [1,1]

    return [Objective(f, grad, hess), x0, xhat]


def powell_badly_scaled():
    """
    n=2, m=2
    f_1(x) = 10^4x_1x_2 - 1
    f_2(x) = e^{-x1} + e^{-x2} - 1.0001
    x_0 = (0, 1)
    xhat = 1.098...10^-5, 9.106
    """



def solve_function(func: Objective, direction: Direction, stepsize: StepSize, stop: StoppingRule, x0, xhat):
    solver = LineSearchSolver(direction, stepsize, stop)
    result = solver.solve(func, x0, history=History(xhat=xhat, verbose=True, print_every=1))
    print(result.status, result.nit, result.f, result.x)


def main():
    funcs = [rosenbrock_function]
    stop = StoppingRule(gtol=1e-8, maxits=50000)
    for func in funcs:
        fc = func()
        x0 = fc[1]
        xhat = fc[2]
        func = fc[0]
        solve_function(func, Newton(), Constant(1), stop, x0, xhat)

    pbs = powell_badly_scaled()
    check_derivatives_random(pbs, 2)

if __name__ == "__main__":
    main()
