"""Shared fixtures for the reporting tests: headless backend, no leaked figures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from infimum.report import style  # noqa: E402


@pytest.fixture(autouse=True)
def _house_style_and_cleanup():
    with style():
        yield
    plt.close("all")


class FakeStatus:
    """Stands in for a Status enum member; reporting reads only ``name``."""

    def __init__(self, name: str) -> None:
        self.name = name


@dataclass
class FakeResult:
    method: str
    trace: dict[str, np.ndarray]
    status: Any = None
    problem_id: str = "test/problem"
    f_star: float | None = 0.0
    x_star: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.status is None:
            self.status = FakeStatus("CONVERGED")


def make_trace(f, *, n: int = 2, with_x: bool = False) -> dict[str, np.ndarray]:
    f = np.asarray(f, dtype=np.float64)
    k = np.arange(f.size, dtype=np.float64)
    trace = {
        "k": k,
        "f": f,
        "grad_norm": np.sqrt(np.abs(f)) + 1.0,
        "cost_total": 10.0 * k,
        "time": 1e-3 * k,
    }
    if with_x:
        t = np.linspace(0.0, 1.0, f.size)
        trace["x"] = np.column_stack([-1.0 + 2.0 * t, 1.0 - 0.5 * t * (1 - t)])[:, :n]
    return trace
