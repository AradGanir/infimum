"""Instrumented numerical operations with long-operation cost accounting (D2).

Every op computes its result in float64 with numpy and records its cost, in
long operations (multiplications and divisions), in the active
:class:`Ledger`. Square roots are counted apart. With no active ledger the
ops still compute and count nothing.

Example:
    >>> import numpy as np
    >>> from infimum import ops
    >>> with ops.Ledger() as ledger:
    ...     y = ops.matvec(np.ones((3, 2)), np.ones(2))
    ...     with ledger.child("inner"):
    ...         s = ops.dot(y, y)
    >>> ledger.total, dict(ledger.long_ops)
    (9, {'matvec': 6, 'dot': 3})

Work that does not go through these ops (torch or JAX code, problem oracles)
declares its cost with :func:`record`.

Inputs are validated (dimensions, compatible shapes, real numeric dtype) and
never modified; finiteness is not checked here.
"""

from infimum.ops._blas import axpy, dot, matmul, matvec, norm, outer, rmatvec
from infimum.ops._dense import LUResult, QRResult, cholesky, lu, qr, solve, solve_triangular
from infimum.ops._ledger import CostSummary, Ledger, current_ledger, record
from infimum.ops._scalar import div, mul

__all__ = [
    "CostSummary",
    "LUResult",
    "Ledger",
    "QRResult",
    "axpy",
    "cholesky",
    "current_ledger",
    "div",
    "dot",
    "lu",
    "matmul",
    "matvec",
    "mul",
    "norm",
    "outer",
    "qr",
    "record",
    "rmatvec",
    "solve",
    "solve_triangular",
]
