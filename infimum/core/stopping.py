import numpy as np

from infimum.core.state import State


class StoppingRule:
    def __init__(self, gtol=1e-6, xtol=1e-12, ftol=None, maxits=10000):
        self.gtol = gtol
        self.xtol = xtol
        self.ftol = ftol
        self.maxits = maxits
    def __call__(self, state: State):
            if np.linalg.norm(state.g) <= self.gtol:
                return "gtol"
            if (
                self.xtol is not None
                and state.s is not None
                and np.linalg.norm(state.s) <= self.xtol
            ):
                return "xtol"
            if state.k >= self.maxits:
                return "maxits"
            return None


