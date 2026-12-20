"""Instrumented dense factorizations and linear solves.

Counts are long operations (multiplications and divisions); square roots are
counted apart and additions, subtractions and pivot comparisons are free. A
count is a property of the algorithm and the shape, not of the data: zero
entries or zero pivots do not lower it.

A factorization or solve that fails (``numpy.linalg.LinAlgError``) is still
charged in full before the error propagates: a method that tries Cholesky as
a definiteness test has done that work whether or not it succeeds.

References:
[golub2013] Golub & Van Loan, Matrix Computations, 4th ed., 2013.
[trefethen1997] Trefethen & Bau, Numerical Linear Algebra, 1997.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import scipy.linalg

from infimum.ops._checks import as_matrix, as_rhs, as_square
from infimum.ops._ledger import _charge

__all__ = ["LUResult", "QRResult", "cholesky", "lu", "qr", "solve", "solve_triangular"]


class LUResult(NamedTuple):
    """LU factorization with partial pivoting: ``A[perm] == L @ U``.

    Attributes:
        perm: Row permutation as an integer index array of length ``n``.
        L: Unit lower triangular factor, shape ``(n, n)``.
        U: Upper triangular factor, shape ``(n, n)``.
    """

    perm: np.ndarray
    L: np.ndarray
    U: np.ndarray


class QRResult(NamedTuple):
    """Reduced QR factorization: ``A == Q @ R``.

    Attributes:
        Q: Factor with orthonormal columns, shape ``(m, k)``, ``k = min(m, n)``.
        R: Upper triangular (trapezoidal if ``m < n``) factor, shape ``(k, n)``.
    """

    Q: np.ndarray
    R: np.ndarray


def cholesky(a: object) -> np.ndarray:
    """Cholesky factor ``L`` (lower triangular) with ``A = L Lᵀ``, for SPD ``A`` of order ``n``.

    Computed by ``numpy.linalg.cholesky``. As in LAPACK, only the lower
    triangle and diagonal of ``A`` are read: symmetry is assumed, not checked.

    Cost (exact for the outer-product Cholesky algorithm, [golub2013] Alg. 4.2.2,
    whose leading term is n³/3 flops, i.e. n³/6 long operations):
    ``n(n-1)/2`` divisions plus ``(n³-n)/6`` multiplications, i.e.
    ``(n³ + 3n² - 4n)/6`` long operations, and ``n`` square roots, recorded
    as ``"cholesky"``.

    Raises:
        ValueError: If ``A`` is not a square 2-D array.
        numpy.linalg.LinAlgError: If ``A`` is not positive definite.
    """
    a = as_square(a, "cholesky", "A")
    n = a.shape[0]
    try:
        factor = np.linalg.cholesky(a)
    finally:
        _charge("cholesky", (n**3 + 3 * n**2 - 4 * n) // 6, n)
    return factor


def lu(a: object) -> LUResult:
    """LU factorization with partial pivoting of a square matrix of order ``n``.

    Computed by ``scipy.linalg.lu`` (LAPACK ``getrf``; numpy has no LU). It
    exists for every square matrix: a singular ``A`` gives a zero on the
    diagonal of ``U`` and no error is raised. Use :func:`solve_triangular` on
    ``U`` to detect singularity when solving.

    Cost (exact for Gaussian elimination with partial pivoting, [golub2013]
    Alg. 3.4.1; §3.4 gives the leading term 2n³/3 flops, i.e. n³/3 long
    operations): ``n(n-1)/2`` divisions plus ``(n-1)n(2n-1)/6``
    multiplications, i.e. ``(n³ - n)/3`` long operations, recorded as
    ``"lu"``.

    Raises:
        ValueError: If ``A`` is not a square 2-D array.
    """
    a = as_square(a, "lu", "A")
    n = a.shape[0]
    # scipy returns p with A == L[p] @ U; its inverse permutes the rows of A.
    p, lower, upper = scipy.linalg.lu(a, p_indices=True, check_finite=False)
    _charge("lu", (n**3 - n) // 3)
    return LUResult(np.argsort(p).astype(np.intp), lower, upper)


def qr(a: object) -> QRResult:
    """Reduced QR factorization of an ``(m, n)`` matrix, with ``k = min(m, n)``.

    Computed by ``numpy.linalg.qr(A, mode="reduced")`` (LAPACK Householder QR
    followed by explicit formation of ``Q``).

    Cost (leading order, rounded to the nearest integer): Householder QR,
    [golub2013] Alg. 5.2.1 and §5.2.2, plus backward accumulation of the thin
    ``Q``, [golub2013] §5.1.6. Applying the reflector of step ``j`` to an
    ``m' x n'`` block costs ``2 m' n'`` long operations; summing over the
    steps gives ``2mnk - (m+n)k² + 2k³/3`` for ``R`` and ``mk² - k³/3`` for
    ``Q``, together ``(6mnk - 3nk² + k³)/3`` long operations. For ``m >= n``
    this is ``2mn² - 2n³/3`` (half of the ``R`` part is the 2n²(m - n/3)
    flops of [golub2013] §5.2.2). Plus ``k`` square roots, one per Householder
    vector. Recorded as ``"qr"``.

    Raises:
        ValueError: If ``A`` is not 2-D.
    """
    a = as_matrix(a, "qr", "A")
    m, n = a.shape
    k = min(m, n)
    q, r = np.linalg.qr(a, mode="reduced")
    _charge("qr", (6 * m * n * k - 3 * n * k**2 + k**3 + 1) // 3, k)
    return QRResult(q, r)


def solve_triangular(
    t: object, b: object, *, lower: bool, unit_diagonal: bool = False
) -> np.ndarray:
    """Solve ``T x = b`` for triangular ``T`` of order ``n`` by substitution.

    Computed by ``scipy.linalg.solve_triangular`` (LAPACK ``trtrs``; numpy
    has no triangular solve). Only the triangle selected by ``lower`` is
    read, plus the diagonal unless ``unit_diagonal`` is set, in which case
    it is taken to be all ones.

    ``b`` is a vector of length ``n`` or an ``(n, r)`` matrix of ``r``
    right-hand sides; ``x`` has the same shape.

    Cost (exact for forward or back substitution, [golub2013] Alg. 3.1.1 and
    3.1.2, §3.1.1 gives n² flops per right-hand side; [trefethen1997] Lecture 17):
    ``r * n(n+1)/2`` long operations (``n(n-1)/2`` multiplications and ``n``
    divisions per right-hand side), or ``r * n(n-1)/2`` with
    ``unit_diagonal``. ``r = 1`` for a vector ``b``. Recorded as
    ``"solve_triangular"``.

    Raises:
        ValueError: If ``T`` is not square 2-D or ``b`` has the wrong shape.
        numpy.linalg.LinAlgError: If a diagonal entry of ``T`` is zero (and
            ``unit_diagonal`` is not set). Raised before any arithmetic, so
            nothing is charged.
    """
    t = as_square(t, "solve_triangular", "T")
    n = t.shape[0]
    b = as_rhs(b, n, "solve_triangular", "b")
    r = 1 if b.ndim == 1 else b.shape[1]
    if not unit_diagonal:
        zeros = np.flatnonzero(np.diag(t) == 0.0)
        if zeros.size:
            raise np.linalg.LinAlgError(
                f"solve_triangular: T is singular (zero diagonal entry at index {zeros[0]})"
            )
    if n == 0:
        # Older scipy (1.13, the last for Python 3.9) rejects empty input.
        x = np.array(b, dtype=np.float64, copy=True)
    else:
        x = scipy.linalg.solve_triangular(
            t, b, lower=lower, unit_diagonal=unit_diagonal, check_finite=False
        )
    per_rhs = n * (n - 1) // 2 + (0 if unit_diagonal else n)
    _charge("solve_triangular", r * per_rhs)
    return x


def solve(a: object, b: object) -> np.ndarray:
    """Solve ``A x = b`` for a general square ``A`` of order ``n``.

    Computed by ``numpy.linalg.solve`` (LAPACK ``gesv``: LU with partial
    pivoting, then forward and back substitution). ``b`` is a vector of
    length ``n`` or an ``(n, r)`` matrix of ``r`` right-hand sides.

    Cost (exact for that algorithm, [golub2013] §3.4 and §3.1; leading term
    n³/3 long operations): ``(n³ - n)/3`` for the LU factorization (as in
    :func:`lu`) plus ``n²`` per right-hand side (``n(n-1)/2`` for the unit
    lower solve and ``n(n+1)/2`` for the upper solve), i.e.
    ``(n³ - n)/3 + r n²`` long operations, recorded as ``"solve"``.

    Raises:
        ValueError: If ``A`` is not square 2-D or ``b`` has the wrong shape.
        numpy.linalg.LinAlgError: If ``A`` is exactly singular.
    """
    a = as_square(a, "solve", "A")
    n = a.shape[0]
    b = as_rhs(b, n, "solve", "b")
    r = 1 if b.ndim == 1 else b.shape[1]
    try:
        x = np.linalg.solve(a, b)
    finally:
        _charge("solve", (n**3 - n) // 3 + r * n**2)
    return x
