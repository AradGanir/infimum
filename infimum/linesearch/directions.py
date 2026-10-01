import numpy as np
import scipy.linalg as la

class Direction:
    needs_hessian = False
    def __call__(self, obj, state) -> np.ndarray: # SteepestDescent, Newton, ModifiedNewton, BFGS, CG
        raise NotImplementedError
    def update(self, old, new): #quasi-Newton needs s_k, y_k
        pass


class SteepestDescent(Direction):
    def __call__(self, obj, state):
        return -state.g

class Newton(Direction):
    needs_hessian = True
    def __call__(self, obj, state):
        return solve(state.H, -state.g)


def solve(A, B):
    return la.solve(A, B)