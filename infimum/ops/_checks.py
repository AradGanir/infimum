"""Input validation shared by the instrumented ops."""

from __future__ import annotations

import numpy as np


def as_float_array(value: object, ndim: int, func: str, name: str) -> np.ndarray:
    """Return ``value`` as a float64 array with ``ndim`` dimensions.

    Real numeric input (bool, int, float) is converted to float64. Complex,
    object and string input is rejected rather than silently cast. The result
    may share memory with ``value``; callers must not write to it.
    """
    arr = np.asarray(value)
    if arr.dtype == np.float64:
        pass
    elif (
        arr.dtype == np.bool_
        or np.issubdtype(arr.dtype, np.integer)
        or np.issubdtype(arr.dtype, np.floating)
    ):
        arr = arr.astype(np.float64)
    else:
        raise TypeError(f"{func}: {name} must be real numeric, got dtype {arr.dtype}")
    if arr.ndim != ndim:
        kind = {0: "a scalar", 1: "a 1-D array", 2: "a 2-D array"}[ndim]
        raise ValueError(f"{func}: {name} must be {kind}, got shape {arr.shape}")
    return arr


def as_float_scalar(value: object, func: str, name: str) -> float:
    """Return ``value`` as a Python float, rejecting arrays and non-real input."""
    return float(as_float_array(value, 0, func, name))


def as_vector(value: object, func: str, name: str) -> np.ndarray:
    return as_float_array(value, 1, func, name)


def as_matrix(value: object, func: str, name: str) -> np.ndarray:
    return as_float_array(value, 2, func, name)


def as_square(value: object, func: str, name: str) -> np.ndarray:
    arr = as_matrix(value, func, name)
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{func}: {name} must be square, got shape {arr.shape}")
    return arr


def as_rhs(value: object, n: int, func: str, name: str) -> np.ndarray:
    """Return a right-hand side with ``n`` rows: a 1-D array or a 2-D matrix."""
    arr = np.asarray(value)
    arr = as_float_array(arr, 1 if arr.ndim <= 1 else 2, func, name)
    if arr.shape[0] != n:
        raise ValueError(
            f"{func}: {name} must have {n} rows to match the matrix, got shape {arr.shape}"
        )
    return arr


def mismatch(func: str, detail: str) -> ValueError:
    return ValueError(f"{func}: incompatible shapes, {detail}")
