import numpy as np


class History:
    def __init__(
        self, store_x=False, xhat=None, verbose=False, print_every=10, store_states=False
    ):
        self._store_x = store_x
        self._store_states = store_states
        self._xhat = None if xhat is None else np.asarray(xhat, dtype=np.float64)
        self._verbose = verbose
        self._print_every = print_every

        self.f = []
        self.gnorm = []
        self.alpha = []
        self.x = []
        self.error = []
        self.states = []


    def record(self, state):
        self.f.append(state.f)
        self.gnorm.append(np.linalg.norm(state.g))
        self.alpha.append(state.alpha)

        if self._store_x:
            self.x.append(state.x.copy())
        if self._store_states:
            self.states.append(state)
        if self._xhat is not None:
            self.error.append(np.linalg.norm(state.x - self._xhat))

        if self._verbose:
            self._print(state)


    def _print(self, state):
        has_error = self._xhat is not None

        if state.k == 0:
            header = f"{'k':>6} {'f(x_k)':>16} {'||g_k||_2':>16}"
            if has_error:
                header += f" {'||e_k||_2':>16}"
            print(header)

        if state.k % self._print_every == 0:
            row = f"{state.k:6d} {state.f:16.8e} {self.gnorm[-1]:16.8e}"
            if has_error:
                row += f" {self.error[-1]:16.8e}"
            print(row)
