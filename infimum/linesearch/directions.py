import numpy as np

class Direction:
    def __call__(self, obj, state) -> np.ndarray: # SteepestDescent, Newton, ModifiedNewton, BFGS, CG
        raise NotImplementedError
    def update(self, old, new): #quasi-Newton needs s_k, y_k
        raise NotImplementedError