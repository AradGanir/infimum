import numpy as np

from infimum.core.objective import Objective

def quadratic(A, b=None):
    """ f(x) = 1/2 x^T A x - b^T"""

    A = np.asarray(A, dtype=np.float64)
    n = A.shape[0]
    if A.shape != (n, n) or not np.allclose(A, A.T):
        raise ValueError("A must be a symmetric nxn matrix")

    b = np.zeros(n) if b is None else np.asarray(b, np.float64)

    def f(x):
        return 0.5 * x @ A @ x - b @ x
    def grad(x):
        return A @ x - b
    def hess(x):
        return A

    return Objective(f, grad, hess)


def spd_matrix(n, cond, rotate=True, seed = 0):
    """ Generates a symmetric positive definite matrix with eigenvalues spread from 1 to cond
    Guarantees a positive definite matrix BECAUSE
    
    - Positive Eigenvalues
    - Diagonalizable

    """
    eigvals = np.linspace(1.0, cond, n)
    if not rotate:
        return np.diag(eigvals)
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n,n)))
    A = Q @ np.diag(eigvals) @ Q.T
    return (A + A.T) / 2


