import numpy as np

from infimum.core.objective import Objective


def rosenbrock():
    def f(x):
        return 100 * (x[1] - x[0] ** 2)**2 + (1-x[0])**2
    def grad(x):
        return np.array([-400*x[0]*(x[1] - x[0] ** 2)  - 2*(1-x[0]), 200 * (x[1] - x[0] ** 2)])
    def hess(x):
        return np.array([[1200 * x[0]**2 - 400*x[1]+2, -400*x[0]], [-400*x[0], 200]])

    return Objective(f, grad, hess)
