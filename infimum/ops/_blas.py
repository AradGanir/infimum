"""Instrumented vector and matrix products.

All counts here are exact: every product in the definition is one long
operation, and additions are free under D2. [golub2013] counts flops, where each
of these kernels does one addition per multiplication, so the long-operation
count is half its flop count (dot product: 2n flops, n long operations).

References:
[golub2013] Golub & Van Loan, Matrix Computations, 4th ed., 2013, §1.1 (work of
dot, saxpy, gaxpy, outer product and matrix multiplication).
[trefethen1997] Trefethen & Bau, Numerical Linear Algebra, 1997, Lecture 1.
"""

from __future__ import annotations

import numpy as np

from infimum.ops._checks import as_float_scalar, as_matrix, as_vector, mismatch
from infimum.ops._ledger import _charge

__all__ = ["axpy", "dot", "matmul", "matvec", "norm", "outer", "rmatvec"]


def dot(x: object, y: object) -> np.float64:
    """Inner product ``xᵀy`` of two vectors of length ``n``.

    Cost (exact, [golub2013] §1.1): ``n`` long operations, recorded as ``"dot"``.

    Raises:
        ValueError: If ``x`` or ``y`` is not 1-D, or their lengths differ.
    """
    x = as_vector(x, "dot", "x")
    y = as_vector(y, "dot", "y")
    if x.shape != y.shape:
        raise mismatch("dot", f"x has shape {x.shape} and y has shape {y.shape}")
    result = np.float64(np.dot(x, y))
    _charge("dot", x.shape[0])
    return result


def norm(x: object) -> np.float64:
    """Euclidean norm ``‖x‖₂`` of a vector of length ``n``.

    Computed as ``numpy.linalg.norm``, i.e. ``sqrt(xᵀx)`` without scaling, so
    it overflows to ``inf`` when ``xᵀx`` exceeds the float64 range (entries
    around 1e154) and loses accuracy when it underflows.

    Cost (exact): ``n`` long operations and 1 square root, recorded as
    ``"norm"``: the inner product of [golub2013] §1.1 plus the root.
    The root of an empty vector is still counted.

    Raises:
        ValueError: If ``x`` is not 1-D.
    """
    x = as_vector(x, "norm", "x")
    result = np.float64(np.linalg.norm(x))
    _charge("norm", x.shape[0], 1)
    return result


def axpy(alpha: object, x: object, y: object) -> np.ndarray:
    """Scaled vector addition ``alpha * x + y`` for vectors of length ``n``.

    Returns a new array; ``y`` is not overwritten (unlike BLAS ``axpy``).

    Cost (exact, [golub2013] §1.1, "saxpy"): ``n`` long operations,
    recorded as ``"axpy"``. Charged for every ``alpha``, including 0 and 1.

    Raises:
        ValueError: If ``alpha`` is not a scalar, ``x`` or ``y`` is not 1-D,
            or their lengths differ.
    """
    a = as_float_scalar(alpha, "axpy", "alpha")
    x = as_vector(x, "axpy", "x")
    y = as_vector(y, "axpy", "y")
    if x.shape != y.shape:
        raise mismatch("axpy", f"x has shape {x.shape} and y has shape {y.shape}")
    result = a * x + y
    _charge("axpy", x.shape[0])
    return result


def outer(x: object, y: object) -> np.ndarray:
    """Outer product ``x yᵀ`` of vectors of lengths ``m`` and ``n``.

    Cost (exact, [golub2013] §1.1, outer product update without the
    addition): ``m*n`` long operations, recorded as ``"outer"``.

    Raises:
        ValueError: If ``x`` or ``y`` is not 1-D.
    """
    x = as_vector(x, "outer", "x")
    y = as_vector(y, "outer", "y")
    result = np.outer(x, y)
    _charge("outer", x.shape[0] * y.shape[0])
    return result


def matvec(a: object, x: object) -> np.ndarray:
    """Matrix-vector product ``A x`` with ``A`` of shape ``(m, n)``.

    Cost (exact, [golub2013] §1.1, "gaxpy"; [trefethen1997] Lecture 1): ``m*n``
    long operations, recorded as ``"matvec"``.

    Raises:
        ValueError: If ``A`` is not 2-D, ``x`` is not 1-D, or ``len(x) != n``.
    """
    a = as_matrix(a, "matvec", "A")
    x = as_vector(x, "matvec", "x")
    if a.shape[1] != x.shape[0]:
        raise mismatch("matvec", f"A has shape {a.shape} and x has shape {x.shape}")
    result = a @ x
    _charge("matvec", a.shape[0] * a.shape[1])
    return result


def rmatvec(a: object, y: object) -> np.ndarray:
    """Transposed matrix-vector product ``Aᵀ y`` with ``A`` of shape ``(m, n)``.

    ``Aᵀ`` is never formed.

    Cost (exact, [golub2013] §1.1): ``m*n`` long operations, recorded as
    ``"rmatvec"``.

    Raises:
        ValueError: If ``A`` is not 2-D, ``y`` is not 1-D, or ``len(y) != m``.
    """
    a = as_matrix(a, "rmatvec", "A")
    y = as_vector(y, "rmatvec", "y")
    if a.shape[0] != y.shape[0]:
        raise mismatch("rmatvec", f"A has shape {a.shape} and y has shape {y.shape}")
    result = a.T @ y
    _charge("rmatvec", a.shape[0] * a.shape[1])
    return result


def matmul(a: object, b: object) -> np.ndarray:
    """Matrix product ``A B`` with ``A`` of shape ``(m, k)`` and ``B`` of shape ``(k, n)``.

    Only 2-D operands: no broadcasting and no promotion of 1-D arrays (use
    :func:`matvec` or :func:`rmatvec` for those).

    Cost (exact for the conventional algorithm, [golub2013] §1.1;
    [trefethen1997] Lecture 1): ``m*k*n`` long operations, recorded as
    ``"matmul"``. Fast (Strassen-type) algorithms are not modelled.

    Raises:
        ValueError: If ``A`` or ``B`` is not 2-D, or the inner dimensions differ.
    """
    a = as_matrix(a, "matmul", "A")
    b = as_matrix(b, "matmul", "B")
    if a.shape[1] != b.shape[0]:
        raise mismatch("matmul", f"A has shape {a.shape} and B has shape {b.shape}")
    result = a @ b
    _charge("matmul", a.shape[0] * a.shape[1] * b.shape[1])
    return result
