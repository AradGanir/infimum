"""First results: gradient descent (constant step and Armijo) on three problems.

Run with ``uv run python examples/gd_first_results.py``. Prints one summary
row per run; plots come from the report package.

Protocol (D11): the benchmark's Moré–Wild test f − f* ≤ 1e-6 (f(x0) − f*),
measured by an oracle not charged to the method, at most 50 000 iterations
and 200 000 oracle calls, seed 0. Pass ``--gtol`` for the old absolute test
‖∇f‖ ≤ 1e-6 instead, which stalls Armijo at the rounding floor of f when
|f*| is large. The constant step is 1/L: for the quadratics
L = κ (λ_max by construction); for Rosenbrock 1e-3, below 2/λ_max of the
Hessian along the path from x0.
"""

from __future__ import annotations

import sys

from infimum.core import Budget, StoppingTest, Tolerances, run
from infimum.methods import GradientDescent
from infimum.methods.components.stepsize import Armijo, Constant
from infimum.problems import ConvexQuadratic, Rosenbrock

BUDGET = Budget(max_calls=200_000)
TOLERANCES = Tolerances(max_iter=50_000)
STOPPING = StoppingTest("auto", tau=1e-6)
# The pre-D11 protocol, for comparison.
OLD_TOLERANCES = Tolerances(gtol=1e-6, max_iter=50_000)
OLD_STOPPING = StoppingTest("none")


def cases():
    yield Rosenbrock(), 1e-3
    for kappa in (10.0, 100.0, 1000.0):
        yield ConvexQuadratic(n=100, kappa=kappa, seed=0), 1.0 / kappa


def main() -> None:
    old = "--gtol" in sys.argv[1:]
    tolerances, stopping = (OLD_TOLERANCES, OLD_STOPPING) if old else (TOLERANCES, STOPPING)
    header = (
        f"{'problem':<30} {'method':<22} {'status':<17} {'iters':>6} {'f - f*':>9} "
        f"{'|grad f|':>9} {'n_value':>7} {'n_grad':>7} {'cost':>10} {'time s':>7} {'stop':<10}"
    )
    print(header)
    print("-" * len(header))
    for problem, alpha in cases():
        for method in (GradientDescent(Constant(alpha)), GradientDescent(Armijo())):
            r = run(
                method, problem, budget=BUDGET, tolerances=tolerances, stopping=stopping, seed=0
            )
            t = r.trace
            gap = r.f - r.f_star if r.f_star is not None else float("nan")
            print(
                f"{r.problem_id:<30} {r.method:<22} {r.status.name:<17} {r.n_iter:>6} "
                f"{gap:>9.2e} {t['grad_norm'][-1]:>9.2e} {t['n_value'][-1]:>7} "
                f"{t['n_grad'][-1]:>7} {t['cost_total'][-1]:>10.3e} {t['time'][-1]:>7.2f} "
                f"{r.stop_test or '-':<10}"
            )


if __name__ == "__main__":
    main()
