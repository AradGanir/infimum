import numpy as np

from infimum.core.objective import Objective


def f(x):
    u = x[1] - x[0] ** 2
    return 100 * u**2 + (1-x[0])**2
def g(x):
    u = x[1] - x[0] ** 2
    return np.array([-400*x[0]*u - 2*(1-x[0]), 200 * u])
def H(x):
    u = x[1] - x[0] ** 2
    return np.array([[1200 * x[0]**2 - 400*x[1]+2, -400*x[0]], [-400*x[0], 200]])

rosenbrockFunction = Objective(f, g, H)