from collections.abc import Callable
import numpy as np

def armijo(func: Callable, x, d, sigma):
    """
    Computes Armijo Step Length
    :param func: function handle for func,grad,Hessian evaluation
    :param x: current x
    :param d: descent direction
    :param sigma: armijo parameter
    :return: computed step length(scalar)
    """
    a = 1
    j = 0
    phi = lambda a: func(x + np.dot(a, d))[0]
    f, g, _ = func(x)
    psi = lambda a: f+sigma * a * np.dot(g, d)
    while phi(a) > psi(a):
        a = a/2
        j += 1

    return a
