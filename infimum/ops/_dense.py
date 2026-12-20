"""Instrumented dense factorizations and linear solves.

Counts are long operations (multiplications and divisions); square roots are
counted apart and additions, subtractions and pivot comparisons are free. A
count is a property of the algorithm and the shape, not of the data: zero
entries or zero pivots do not lower it.

A factorization or solve that fails (``numpy.linalg.LinAlgError``) is still
charged in full before the error propagates: a method that tries Cholesky as
a definiteness test has done that work whether or not it succeeds.

References:
[GVL13] Golub & Van Loan, Matrix Computations, 4th ed., 2013.
[TB97] Trefethen & Bau, Numerical Linear Algebra, 1997.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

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

    Cost (exact for the outer-product Cholesky algorithm, [GVL13] Alg. 4.2.2,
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

    Gaussian elimination with partial pivoting, [GVL13] Alg. 3.4.1, written
    with numpy rank-1 updates (numpy has no LU). It exists for every square
    matrix: a column with no nonzero pivot candidate is skipped, leaving a
    zero on the diagonal of ``U``, and no error is raised. Use
    :func:`solve_triangular` on ``U`` to detect singularity when solving.

    Cost (exact for that algorithm; [GVL13] §3.4 gives the leading term
    2n³/3 flops, i.e. n³/3 long operations): ``n(n-1)/2`` divisions plus
    ``(n-1)n(2n-1)/6`` multiplications, i.e. ``(n³ - n)/3`` long operations,
    recorded as ``"lu"``.

    Raises:
        ValueError: If ``A`` is not a square 2-D array.
    """
    a = as_square(a, "lu", "A")
    n = a.shape[0]
    u = a.copy()
    lower = np.eye(n)
    perm = np.arange(n)
    for k in range(n):
        p = k + int(np.argmax(np.abs(u[k:, k])))
        if p != k:
            u[[k, p], k:] = u[[p, k], k:]
            lower[[k, p], :k] = lower[[p, k], :k]
            perm[[k, p]] = perm[[p, k]]
        pivot = u[k, k]
        if pivot == 0.0 or k == n - 1:
            continue
        multipliers = u[k + 1 :, k] / pivot
        u[k + 1 :, k + 1 :] -= np.outer(multipliers, u[k, k + 1 :])
        lower[k + 1 :, k] = multipliers
        u[k + 1 :, k] = 0.0
    _charge("lu", (n**3 - n) // 3)
    return LUResult(perm, lower, u)


def qr(a: object) -> QRResult:
    """Reduced QR factorization of an ``(m, n)`` matrix, with ``k = min(m, n)``.

    Computed by ``numpy.linalg.qr(A, mode="reduced")`` (LAPACK Householder QR
    followed by explicit formation of ``Q``).

    Cost (leading order, rounded to the nearest integer): Householder QR,
    [GVL13] Alg. 5.2.1 and §5.2.2, plus backward accumulation of the thin
    ``Q``, [GVL13] §5.1.6. Applying the reflector of step ``j`` to an
    ``m' x n'`` block costs ``2 m' n'`` long operations; summing over the
    steps gives ``2mnk - (m+n)k² + 2k³/3`` for ``R`` and ``mk² - k³/3`` for
    ``Q``, together ``(6mnk - 3nk² + k³)/3`` long operations. For ``m >= n``
    this is ``2mn² - 2n³/3`` (half of the ``R`` part is the 2n²(m - n/3)
    flops of [GVL13] §5.2.2). Plus ``k`` square roots, one per Householder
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

    Row-oriented forward (``lower=True``) or back substitution, [GVL13]
    Alg. 3.1.1 and 3.1.2; [TB97] Lecture 17. Only the triangle selected by
    ``lower`` is read, plus the diagonal unless ``unit_diagonal`` is set, in
    which case it is taken to be all ones.

    ``b`` is a vector of length ``n`` or an ``(n, r)`` matrix of ``r``
    right-hand sides; ``x`` has the same shape.

    Cost (exact; [GVL13] §3.1.1 gives n² flops per right-hand side):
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
    x = np.array(b, dtype=np.float64, copy=True)
    rows = range(n) if lower else range(n - 1, -1, -1)
    for i in rows:
        known = slice(0, i) if lower else slice(i + 1, n)
        x[i] -= t[i, known] @ x[known]
        if not unit_diagonal:
            x[i] /= t[i, i]
    per_rhs = n * (n - 1) // 2 + (0 if unit_diagonal else n)
    _charge("solve_triangular", r * per_rhs)
    return x


def solve(a: object, b: object) -> np.ndarray:
    """Solve ``A x = b`` for a general square ``A`` of order ``n``.

    Computed by ``numpy.linalg.solve`` (LAPACK ``gesv``: LU with partial
    pivoting, then forward and back substitution). ``b`` is a vector of
    length ``n`` or an ``(n, r)`` matrix of ``r`` right-hand sides.

    Cost (exact for that algorithm, [GVL13] §3.4 and §3.1; leading term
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
