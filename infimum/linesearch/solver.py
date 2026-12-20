from dataclasses import dataclass

import numpy as np

from infimum.core.history import History
from infimum.core.state import State


@dataclass
class Result:
    x: np.ndarray
    f: float
    status: str
    nit: int
    nfev: int
    ngev: int
    nhev: int
    history: History



class LineSearchSolver:
    def __init__(self, direction, step, stop, callbacks=()):
        self.direction = direction # its a method
        self.step = step # Its a method
        self.stop = stop # Its a class!


    def _make_state(self, obj, k, x, d=None, alpha=None):
        H = obj.hess(x) if self.direction.needs_hessian else None
        return State(k=k, x=x, f=obj.f(x), g=obj.grad(x), H=H, d=d, alpha=alpha)


    def solve(self, obj, x0, history=None):
        x0 = np.asarray(x0, dtype=np.float64)
        if x0.ndim != 1:
            raise ValueError(f"x0 must have 1 dimension, got shape {x0.ndim}")
        if history is None:
            history = History()

        state = self._make_state(obj, 0, x0)
        history.record(state)
        status = self.stop(state)

        while status is None:
            d = self.direction(obj, state)
            try:
                alpha = self.step(obj, state, d)
            except (ValueError, RuntimeError):
                status = "linesearch_failed"
                break

            new = self._make_state(obj, state.k + 1, state.x + alpha * d, d=d, alpha=alpha)
            self.direction.update(state, new)
            state = new

            history.record(state)
            status = self.stop(state)

        return Result(
            x=state.x,
            f=state.f,
            status=status,
            nit = state.k,
            nfev = obj.nfev,
            ngev = obj.ngev,
            nhev = obj.nhev,
            history = history,
        )
