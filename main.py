import numpy as np

from infimum.core.history import History
from infimum.core.stopping import StoppingRule
from infimum.linesearch.directions import Newton, SteepestDescent
from infimum.linesearch.solver import LineSearchSolver
from infimum.linesearch.stepsize import Armijo, Constant
from infimum.functions.rosenbrock import rosenbrockFunction
# from solvers.LineSearch.SteepestDescent import SteepestDescent



x0 = np.array([-0.9, 2])
stop = StoppingRule(gtol=1e-16, maxits=50000)

solver = LineSearchSolver(Newton(), Constant(1), stop)
result = solver.solve(rosenbrockFunction, x0, history=History(xhat=[1,1], verbose=True, print_every=1))
print(result.status, result.nit, result.f, result.x)

rosenbrockFunction.reset_counts()
solver = LineSearchSolver(SteepestDescent(), Armijo(1e-4), stop)
result = solver.solve(rosenbrockFunction, x0, history=History(xhat=[1,1], verbose=True, print_every=1000))
print(result.status, result.nit, result.f, result.x)
