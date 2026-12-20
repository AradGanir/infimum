"""Instrumented scalar multiplication and division.

D2 counts every multiplication and division, scalar ones included (e.g. the
step lengths ``alpha`` and ``beta`` in CG), so scalar arithmetic in methods
goes through these ops like vector work does.
"""

from __future__ import annotations

import numpy as np

from infimum.ops._checks import as_float_scalar
from infimum.ops._ledger import _charge

__all__ = ["div", "mul"]


def mul(a: object, b: object) -> np.float64:
    """Scalar product ``a * b``.

    Cost (exact): 1 long operation, recorded as ``"mul"``.

    Raises:
        ValueError: If ``a`` or ``b`` is not a scalar.
    """
    x = np.float64(as_float_scalar(a, "mul", "a"))
    y = np.float64(as_float_scalar(b, "mul", "b"))
    result = x * y
    _charge("mul", 1)
    return result


def div(a: object, b: object) -> np.float64:
    """Scalar quotient ``a / b``, with IEEE semantics (``1 / 0`` is ``inf``).

    Division by zero follows numpy float64 rules (``inf`` or ``nan`` plus a
    ``RuntimeWarning``) rather than raising, like the other ops, which do not
    check finiteness.

    Cost (exact): 1 long operation, recorded as ``"div"``.

    Raises:
        ValueError: If ``a`` or ``b`` is not a scalar.
    """
    x = np.float64(as_float_scalar(a, "div", "a"))
    y = np.float64(as_float_scalar(b, "div", "b"))
    result = x / y
    _charge("div", 1)
    return result
