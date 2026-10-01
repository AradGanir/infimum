from dataclasses import dataclass
import numpy as np

@dataclass
class State:
    k: int

    f: float
    g: np.ndarray
    d: np.ndarray = None
    alpha: float = None

