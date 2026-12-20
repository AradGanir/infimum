"""Framework contracts: problems, oracles, contexts, results and the runner.

The legacy modules ``objective``, ``history``, ``state`` and ``stopping`` in
this package are still used by legacy code and tests; they are not part of
these contracts.
"""

from infimum.core.capability import Capability
from infimum.core.context import Context, Tolerances
from infimum.core.oracle import Budget, BudgetExhausted, MissingCapability, NonFiniteError, Oracle
from infimum.core.problem import Problem
from infimum.core.result import STANDARD_COLUMNS, Result, Status
from infimum.core.run import IncompatibleProblem, run

__all__ = [
    "STANDARD_COLUMNS",
    "Budget",
    "BudgetExhausted",
    "Capability",
    "Context",
    "IncompatibleProblem",
    "MissingCapability",
    "NonFiniteError",
    "Oracle",
    "Problem",
    "Result",
    "Status",
    "Tolerances",
    "run",
]
