import numpy as np
from solvers.StepSize.Armijo import armijo

def SteepestDescent(func, x, maxits, gtol, sigma, xhat):
    k = 0
    f, g, _ = func(x)
    print(f"{'k':>4} {'f(x_k)':>16} {'||e_k||_2':>16}")
    print(f"{k:4d} {f:16.8e} {np.linalg.norm(x - xhat):16.8e}")
    x = x
    while np.linalg.norm(g) > gtol and k < maxits:
        step_size = armijo(func, x, -g, sigma)
        x = x- step_size*g
        k += 1
        if k % 1000 == 0:
            print(f"{k:4d} {f:16.8e} {np.linalg.norm(x - xhat):16.8e}")

        f, g, _ = func(x)

    print(f"{k:4d} {f:16.8e} {np.linalg.norm(x - xhat):16.8e}")