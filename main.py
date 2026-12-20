import numpy as np

from infimum.core.history import History
from infimum.core.objective import check_derivatives_random
from infimum.core.stopping import StoppingRule
from infimum.functions.quadratic import quadratic, spd_matrix
from infimum.functions.rosenbrock import rosenbrock
from infimum.linesearch.directions import Newton, SteepestDescent
from infimum.linesearch.solver import LineSearchSolver
from infimum.linesearch.stepsize import Armijo, Constant, Exact

x0 = np.array([-0.9, 2])
stop = StoppingRule(gtol=1e-8, maxits=50000)

rosenbrockFunction = rosenbrock()

solver = LineSearchSolver(Newton(), Constant(1), stop)
history = History(xhat=[1, 1], verbose=True, print_every=1)
result = solver.solve(rosenbrockFunction, x0, history=history)
print(result.status, result.nit, result.f, result.x)

rosenbrockFunction.reset_counts()
solver = LineSearchSolver(SteepestDescent(), Armijo(1e-4), stop)
history = History(xhat=[1, 1], verbose=True, print_every=1000)
result = solver.solve(rosenbrockFunction, x0, history=history)
print(result.status, result.nit, result.f, result.x)


A = spd_matrix(2, cond=10, rotate=False)
b = np.array([1.0, 1.0])

print(A)

obj = quadratic(A, b)
xhat = np.linalg.solve(A, b)

check_derivatives_random(obj, n=2)
solver = LineSearchSolver(Newton(), Constant(1), stop)
result = solver.solve(obj, x0, history=History(xhat=xhat, verbose=True, print_every=1))
print(result.status, result.nit, result.f, result.x)


print("\n")
print("Steepest Descent on Quadratic Function with Armijo")
print("\n")

solver = LineSearchSolver(SteepestDescent(), Armijo(1e-4), stop)
result = solver.solve(obj, x0, history=History(xhat=xhat, verbose=True, print_every=10))
print(result.status, result.nit, result.f, result.x)

print("\n")
print("Steepest Descent Line Search with Exact Step Distance on a Quadratic Function")
print("\n")

solver = LineSearchSolver(SteepestDescent(), Exact(), stop)
result = solver.solve(obj, x0, history=History(xhat=xhat, verbose=True, print_every=1))
print(result.status, result.nit, result.f, result.x)

print("\n")
print("Newton Line Search with Exact Step Distance on a Quadratic Function")
print("\n")

solver = LineSearchSolver(Newton(), Exact(), stop)
result = solver.solve(obj, x0, history=History(xhat=xhat, verbose=True, print_every=1))
print(result.status, result.nit, result.f, result.x)
