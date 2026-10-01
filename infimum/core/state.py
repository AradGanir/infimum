from dataclasses import dataclass
from typing import Optional

import numpy as np

@dataclass
class State:
    k: int # iteration number
    x: np.ndarray
    f: float # function value
    g: np.ndarray # grad value

    H: Optional[np.ndarray] = None
    # Last Step Taken:
    d: np.ndarray = None  # direction
    alpha: float = None

    @property
    def s(self):
        if self.d or self.alpha is None:
            return None
        return self.alpha * self.d
