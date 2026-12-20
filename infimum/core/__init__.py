"""Framework contracts: problems, oracles, contexts, results and the runner.

The legacy modules ``objective``, ``history``, ``state`` and ``stopping`` in
this package are still used by legacy code and tests; they are not part of
these contracts.
"""

from infimum.core.capability import Capability
from infimum.core.problem import Problem
from infimum.core.result import STANDARD_COLUMNS, Result, Status

__all__ = [
    "STANDARD_COLUMNS",
    "Capability",
    "Problem",
    "Result",
    "Status",
]
