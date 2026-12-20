from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class State:
    k: int  # iteration number
    x: np.ndarray  # current point
    f: float  # function value
    g: np.ndarray  # grad value

    H: Optional[np.ndarray] = None
    # Last Step Taken:
    d: Optional[np.ndarray] = None  # direction
    alpha: Optional[float] = None

    @property
    def s(self):
        if self.d is None or self.alpha is None:
            return None
        return self.alpha * self.d

