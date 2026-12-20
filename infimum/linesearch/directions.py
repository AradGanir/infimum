import numpy as np


class Direction:
    needs_hessian = False
    # SteepestDescent, Newton, ModifiedNewton, BFGS, CG
    def __call__(self, obj, state) -> np.ndarray:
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
    return np.linalg.solve(A, B)
