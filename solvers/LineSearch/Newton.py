import numpy as np
from collections.abc import Callable
import scipy.linalg as la

def Newton(func, x0, maxits, gtol, xtol, xhat):
    f, g, H = func(x0)
    d = la.solve(H, -g)
    alpha = 1
    k = 0
    xk = x0
    print(f"{'k':>4} {'f(x_k)':>16} {'||e_k||_2':>16}")
    print(f"{k:4d} {f:16.8e} {np.linalg.norm(xk - xhat):16.8e}")
    while k < maxits and np.linalg.norm(g)>gtol and np.linalg.norm(d)>xtol:
        xk = xk+alpha*d
        k += 1
        f, g, H = func(xk)
        d = la.solve(H, -g)
        print(f"{k:4d} {f:16.8e} {np.linalg.norm(xk - xhat):16.8e}")

    return xk