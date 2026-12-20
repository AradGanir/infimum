"""Render the first infimum report figures from synthetic, Result-like objects.

Nothing here comes from the benchmark runner. The convergence traces are made up
(a linearly and a quadratically convergent sequence, plus a run that fails), and
the Rosenbrock paths come from a few lines of plain numpy (gradient descent with
backtracking and damped Newton), not from ``infimum.methods``. The figures only
exercise the reporting layer.

Run from the repository root::

    uv run python examples/report_demo.py

Figures are written to ``results/figures/`` as PDF and PNG.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from infimum.report import (  # noqa: E402
    contour_path,
    convergence,
    convergence_panels,
    default_palette,
    figsize,
    savefig,
    use_style,
)

OUT = Path(__file__).resolve().parent.parent / "results" / "figures"


@dataclass
class DemoResult:
    """Carries the Result attributes the reporting layer reads."""

    method: str
    problem_id: str
    trace: dict[str, np.ndarray]
    status: Any
    f_star: float | None = 0.0
    x_star: np.ndarray | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class DemoStatus:
    """Stands in for the Status enum: reporting reads only ``.name``."""

    def __init__(self, name: str) -> None:
        self.name = name


def _trace(
    f: np.ndarray, grad_norm: np.ndarray, cost_per_iter: float, seconds_per_iter: float
) -> dict[str, np.ndarray]:
    k = np.arange(f.size, dtype=np.float64)
    return {
        "k": k,
        "f": f,
        "grad_norm": grad_norm,
        "cost_total": k * cost_per_iter,
        "time": k * seconds_per_iter,
    }


def synthetic_convergence() -> list[DemoResult]:
    n = 100  # pretend dimension, for the cost of an iteration
    # Linear convergence: e_{k+1} = 0.8 e_k, cheap iterations (a few matvecs).
    e_lin = 10.0 * 0.8 ** np.arange(120)
    # Quadratic convergence: e_{k+1} = e_k^2 / 2 until it underflows to 0, which
    # the plot clips at the floor. Expensive iterations (a factorization each).
    e_quad = [10.0]
    while len(e_quad) < 12:
        e_quad.append(e_quad[-1] ** 2 / 20.0 if e_quad[-1] > 1e-160 else 0.0)
    e_quad = np.array(e_quad)
    # A run that stagnates and then fails in its line search.
    e_fail = 10.0 * (0.9 ** np.arange(40)) + 2e-3
    return [
        DemoResult(
            "Gradient descent",
            "synthetic/quadratic",
            _trace(e_lin, np.sqrt(2 * e_lin), 3 * n**2, 1e-4),
            DemoStatus("CONVERGED"),
        ),
        DemoResult(
            "Newton",
            "synthetic/quadratic",
            _trace(e_quad, np.sqrt(2 * e_quad), n**3 / 3 + 2 * n**2, 2e-3),
            DemoStatus("CONVERGED"),
        ),
        DemoResult(
            "Heavy ball",
            "synthetic/quadratic",
            _trace(e_fail, np.sqrt(2 * e_fail), 4 * n**2, 1.5e-4),
            DemoStatus("LINESEARCH_FAILED"),
        ),
    ]


def rosenbrock(x: np.ndarray) -> np.ndarray:
    return 100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2


def rosenbrock_grad(x: np.ndarray) -> np.ndarray:
    return np.array(
        [-400.0 * x[0] * (x[1] - x[0] ** 2) - 2.0 * (1.0 - x[0]), 200.0 * (x[1] - x[0] ** 2)]
    )


def rosenbrock_hess(x: np.ndarray) -> np.ndarray:
    return np.array(
        [[1200.0 * x[0] ** 2 - 400.0 * x[1] + 2.0, -400.0 * x[0]], [-400.0 * x[0], 200.0]]
    )


def _backtracking_path(x0: np.ndarray, direction, max_iter: int) -> np.ndarray:
    """Iterate x + alpha d with Armijo backtracking; return the iterates."""
    xs = [x0]
    x = x0
    for _ in range(max_iter):
        g = rosenbrock_grad(x)
        if np.linalg.norm(g) < 1e-8:
            break
        d = direction(x, g)
        alpha, fx = 1.0, rosenbrock(x)
        while rosenbrock(x + alpha * d) > fx + 1e-4 * alpha * g @ d:
            alpha *= 0.5
        x = x + alpha * d
        xs.append(x)
    return np.array(xs)


def _newton_direction(x: np.ndarray, g: np.ndarray) -> np.ndarray:
    d = -np.linalg.solve(rosenbrock_hess(x), g)
    return d if g @ d < 0 else -g


def rosenbrock_results() -> list[DemoResult]:
    x0 = np.array([-1.2, 1.0])
    paths = {
        "Gradient descent": _backtracking_path(x0, lambda x, g: -g, 400),
        "Newton": _backtracking_path(x0, _newton_direction, 100),
    }
    results = []
    for method, xs in paths.items():
        f = np.array([rosenbrock(x) for x in xs])
        g = np.array([np.linalg.norm(rosenbrock_grad(x)) for x in xs])
        trace = _trace(f, g, cost_per_iter=1.0, seconds_per_iter=1e-5)
        trace["x"] = xs
        results.append(
            DemoResult(
                method,
                "mgh/rosenbrock",
                trace,
                DemoStatus("CONVERGED"),
                f_star=0.0,
                x_star=np.array([1.0, 1.0]),
            )
        )
    return results


def main() -> list[Path]:
    use_style()
    # The method registry will do this for registered methods; until it exists,
    # register the demo's names so each gets its own color (no hash collisions).
    default_palette.register("Gradient descent", "Newton", "Heavy ball")
    written: list[Path] = []

    synth = synthetic_convergence()
    fig, _ = convergence_panels(synth)
    written += savefig(fig, OUT / "convergence_panels")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=figsize(0.5))
    convergence(synth, y="grad_norm", x="time", ax=ax)
    written += savefig(fig, OUT / "convergence_grad_norm_time")
    plt.close(fig)

    rosen = rosenbrock_results()
    fig, axes = plt.subplots(1, 2, figsize=figsize(1.0, 0.42))
    contour_path(rosenbrock, rosen, xlim=(-1.6, 1.6), ylim=(-0.6, 1.8), ax=axes[0], vectorized=True)
    convergence(rosen, y="f_gap", x="k", ax=axes[1])
    written += savefig(fig, OUT / "rosenbrock")
    plt.close(fig)
    return written


if __name__ == "__main__":
    for path in main():
        print(path)
