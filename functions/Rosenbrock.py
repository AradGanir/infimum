import numpy as np

def Rosenbrock(x: np.ndarray) -> list:
    """
    Rosenbrock Function

    Parameters
    x - vector(size 2)

    outputs:
    f(x): value at x
    g(x): gradient at x
    H(x): Hessian at x
    """

    u = x[1] - x[0]**2
    f = 100 * u**2 + (1-x[0])**2
    g = np.array([-400*x[0]*u - 2*(1-x[0]), 200 * u])
    H = np.array([[1200 * x[0]**2 - 400*x[1]+2, -400*x[0]], [-400*x[0], 200]])


    return [f, g, H]