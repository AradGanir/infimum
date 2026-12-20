"""Instrumented numerical operations with long-operation cost accounting (D2).

Costs are counted in long operations (multiplications and divisions), with
square roots apart, by operation type, in the active :class:`Ledger`. With no
active ledger nothing is counted.

Work that does not go through instrumented ops (torch or JAX code, problem
oracles) declares its cost with :func:`record`.
"""

from infimum.ops._ledger import CostSummary, Ledger, current_ledger, record

__all__ = ["CostSummary", "Ledger", "current_ledger", "record"]
