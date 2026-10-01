import numpy as np
from solvers.LineSearch.Newton import Newton
from infimum.functions.rosenbrock import rosenbrockFunction
from functions.Rosenbrock import Rosenbrock
from solvers.LineSearch.SteepestDescent import SteepestDescent



x0 = np.array([-0.9, 2])
Newton(Rosenbrock, x0, 10000, 1e-6, 1e-6, np.array([1,1]))
SteepestDescent(Rosenbrock, x0, 50000, 1e-6, 1e-4, np.array([1,1]))