import numpy as np

class StepSize:
    def __call__(self, obj, state, d) -> float:
        raise NotImplementedError
    def update(self, old, new):
        pass

class Constant(StepSize):
    def __init__(self, step_size=1):
        self.step_size = step_size
    def __call__(self, obj=None, state=None, d=None) -> float:
        return self.step_size

class Armijo(StepSize):
    def __init__(self, sigma, shrink_factor = 2, max_backtracks = 100):
        self.sigma = sigma
        self.shrink_factor = shrink_factor
        self.max_backtracks = max_backtracks

    def __call__(self, obj, state, d) -> float:
        slope = state.g @ d
        if slope > 0:
            raise ValueError("Armijo: d is NOT a descent direction")

        a = 1.0
        for _ in range(self.max_backtracks):
            f_trial = obj.f(state.x + a*d)
            if f_trial <= state.f + self.sigma * a * slope:
                return a
            a /= self.shrink_factor


        raise RuntimeError("Armijo: no suitable step size found within max backtracks")

        return a
class Exact(StepSize):
    def __call__(self, obj, state, d) -> float:

        H = state.H if state.H is not None else obj.hess(state.x)
        return (state.g @ d) / (d @ H @ state.g)