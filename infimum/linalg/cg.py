"""Conjugate gradient method for symmetric positive definite linear systems.

Name and summary
----------------
(Preconditioned) linear conjugate gradient, CG. Solves ``A x = b`` for a symmetric
positive definite ``A`` using only products ``v -> A v`` and, optionally, products
``r -> M^{-1} r`` with a symmetric positive definite preconditioner ``M``.

Reference
---------
- ``hestenes1952``: Hestenes and Stiefel, the original method.
- ``nocedal2006``: Nocedal and Wright, *Numerical Optimization*, 2nd ed.,
  Algorithm 5.2 (CG) and Algorithm 5.3 (preconditioned CG).

Problem class and requirements
------------------------------
``A`` must be symmetric positive definite (SPD) and ``M`` SPD. ``A`` is a dense
``(n, n)`` array or a callable linear operator ``v -> A v``; the preconditioner is a
dense ``(n, n)`` array holding ``M^{-1}`` or a callable ``r -> M^{-1} r``. Dense
arrays are checked for shape, finiteness and symmetry; callables cannot be checked,
so their symmetry is the caller's responsibility.

Positive definiteness is not checked up front (that would cost a factorization).
It is monitored instead: if a search direction with ``p^T A p <= 0`` appears, the
solver stops and reports :attr:`CGStatus.NONPOSITIVE_CURVATURE` together with that
direction. Newton-CG and Steihaug-type trust-region methods use this information,
so it is a status, not an exception.

Algorithm (Nocedal and Wright, Algorithm 5.3, with ``r = b - A x``)
-------------------------------------------------------------------
Nocedal and Wright write the residual as ``A x - b``; here ``r = b - A x``, so the
signs of the ``x`` and ``r`` updates are swapped. Variable names match the code::

    r = b - A x0;  z = M^{-1} r;  p = z;  rz = r^T z;  k = 0
    while ||r|| > tol:
        if k == max_iter:            stop: MAX_ITER
        Ap = A p;  pAp = p^T Ap
        if pAp <= 0:                 stop: NONPOSITIVE_CURVATURE (direction p)
        alpha = rz / pAp
        x = x + alpha p
        r = r - alpha Ap
        k = k + 1
        z = M^{-1} r;  rz_new = r^T z
        if rz_new <= 0:              stop: PRECONDITIONER_NOT_SPD
        beta = rz_new / rz;  rz = rz_new
        p = z + beta p

with ``tol = max(rtol * ||b||, atol)`` and ``||.||`` the Euclidean norm.

Hyperparameters
---------------
- ``rtol = 1e-10``, ``atol = 0.0``: stop once ``||b - A x||_2 <= max(rtol ||b||_2,
  atol)``. ``rtol`` is relative to ``||b||`` (not to the initial residual), so the
  test does not depend on ``x0``. The default ``rtol`` is chosen for accuracy, not
  speed. It is reachable when ``rtol`` is well above the attainable accuracy,
  about ``n * eps * ||A|| ||x|| / ||b||``.
- ``max_iter = 10 n``: in exact arithmetic CG needs at most ``n`` iterations, but
  rounding destroys the conjugacy of the directions and in practice more may be
  needed for ill-conditioned ``A``.

Convergence claims (exact arithmetic)
-------------------------------------
With ``x*`` the solution and ``kappa`` the spectral condition number of ``A`` (of
``M^{-1/2} A M^{-1/2}`` when preconditioned):

- A-norm bound (Nocedal and Wright, eq. (5.36))::

      ||x_k - x*||_A <= 2 ((sqrt(kappa) - 1) / (sqrt(kappa) + 1))^k ||x_0 - x*||_A

- Finite termination (Nocedal and Wright, Theorem 5.4): if ``A`` has ``r`` distinct
  eigenvalues, CG reaches ``x*`` in at most ``r`` iterations; in particular in at
  most ``n``.
- The A-norm error ``||x_k - x*||_A`` decreases monotonically; the residual norm
  need not.

Deviations from the reference
-----------------------------
- Residual check. The recursively updated residual ``r`` drifts away from the true
  residual ``b - A x`` in floating point. When ``||r||`` meets the tolerance, the
  true residual is computed once with an extra operator application (not counted
  as an iteration). If the true residual also meets the tolerance the solver stops
  with :attr:`CGStatus.CONVERGED`; otherwise ``r`` is replaced by the true residual,
  the direction is restarted (``p = M^{-1} r``) and the iteration continues. The
  reported ``residual_norm`` is therefore always the norm of a true residual, never
  of the recursive one, so convergence is never claimed falsely.
- Additional stopping states, so that nothing is returned silently: non-finite
  values (:attr:`CGStatus.NON_FINITE`) and ``r^T M^{-1} r <= 0`` for nonzero ``r``
  (:attr:`CGStatus.PRECONDITIONER_NOT_SPD`).

Cost (D2)
---------
All vector work goes through :mod:`infimum.ops` and is recorded in the active
:class:`~infimum.ops.Ledger`; with no active ledger nothing is counted. A dense ``A``
or dense preconditioner is applied with :func:`infimum.ops.matvec` (``n^2`` long
operations, recorded as ``"matvec"``). A **callable** operator or preconditioner owns
its cost: CG records nothing for calling it, so the callable must charge its own work
(through ``infimum.ops`` or :func:`infimum.ops.record`) if it is to be counted.

Per iteration, with ``c_A`` and ``c_M`` the cost of one application of ``A`` and of
``M^{-1}`` (``n^2`` each when dense, 0 when there is no preconditioner, the
callable's own charge otherwise)::

    Ap = A p                      c_A                 matvec
    pAp = p^T Ap                  n                   dot
    alpha = rz / pAp              1                   div
    x = x + alpha p               n                   axpy
    r = r - alpha Ap              n                   axpy
    ||r||                         n  (+ 1 sqrt)       norm
    z = M^{-1} r                  c_M                 matvec
    rz_new = r^T z                n                   dot
    beta = rz_new / rz            1                   div
    p = z + beta p                n                   axpy

that is ``c_A + c_M + 6 n + 2`` long operations and one square root. Setup costs
``||b||`` (``n`` + 1 sqrt), ``rtol * ||b||`` (1, ``"mul"``), ``r^T z`` (``n``) and
``c_M``, plus ``c_A`` and one more norm when ``x0`` is given. Each true-residual
check (see "Residual check") costs ``c_A`` and one norm; when it does not converge,
the restart costs ``c_M`` and one dot instead of the last ``c_M``, dot, ``beta``
division and axpy of that iteration. The last iteration of a converged run stops
before ``z``, so it does no ``beta`` division either. A recursive residual that is
returned without a check (MAX_ITER and the breakdown statuses) is replaced by a true
one at cost ``c_A`` and one norm.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Union

import numpy as np

from infimum import ops

__all__ = ["CGResult", "CGStatus", "cg"]

Operator = Union[np.ndarray, Callable[[np.ndarray], np.ndarray]]

_EPS = np.finfo(np.float64).eps


class CGStatus(Enum):
    """Why :func:`cg` stopped."""

    CONVERGED = "converged"
    """The true residual satisfies ``||b - A x|| <= max(rtol ||b||, atol)``."""

    MAX_ITER = "max_iter"
    """``max_iter`` iterations were done without meeting the tolerance."""

    NONPOSITIVE_CURVATURE = "nonpositive_curvature"
    """A direction with ``p^T A p <= 0`` was found: ``A`` is not positive definite
    (it is indefinite, or singular with ``b`` outside its range).
    ``CGResult.direction`` holds that direction and ``x`` the last iterate."""

    PRECONDITIONER_NOT_SPD = "preconditioner_not_spd"
    """``r^T M^{-1} r <= 0`` for a nonzero residual: the preconditioner is not
    positive definite."""

    NON_FINITE = "non_finite"
    """An operator, preconditioner or scalar produced a NaN or infinity. ``x`` is
    the last finite iterate."""


@dataclass(frozen=True, eq=False)
class CGResult:
    """Outcome of :func:`cg`.

    Attributes
    ----------
    x
        Last iterate, a new float64 array (never an input array).
    status
        Why the solver stopped.
    iterations
        Number of CG iterations, i.e. updates of ``x``. Operator applications for
        the initial and the checked residuals are not iterations.
    residual_norm
        ``||b - A x||_2`` of a true residual for the returned ``x``, computed
        explicitly where the recursive residual could differ from it. NaN only
        when the status is :attr:`CGStatus.NON_FINITE` and no finite residual of
        ``x`` is available.
    residual_history
        Norms of the (recursively updated) residuals ``r_0, ..., r_k``, one per
        iteration plus the initial one.
    direction
        The direction ``p`` with ``p^T A p <= 0`` when the status is
        :attr:`CGStatus.NONPOSITIVE_CURVATURE`, otherwise ``None``.
    """

    x: np.ndarray
    status: CGStatus
    iterations: int
    residual_norm: float
    residual_history: tuple[float, ...]
    direction: np.ndarray | None = None

    @property
    def converged(self) -> bool:
        return self.status is CGStatus.CONVERGED


# --- numerical primitives ------------------------------------------------------------
# Thin wrappers over infimum.ops, which records their cost. Over- and underflow inside
# them are not warnings: the solver checks every result for finiteness and reports
# NON_FINITE.


def _dot(u: np.ndarray, v: np.ndarray) -> float:
    with np.errstate(over="ignore", invalid="ignore"):
        return float(ops.dot(u, v))


def _axpy(alpha: float, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return ``alpha * x + y`` as a new array."""
    with np.errstate(over="ignore", invalid="ignore"):
        return ops.axpy(alpha, x, y)


def _norm(v: np.ndarray) -> float:
    with np.errstate(over="ignore", invalid="ignore"):
        return float(ops.norm(v))


def _mul(a: float, b: float) -> float:
    with np.errstate(over="ignore", invalid="ignore"):
        return float(ops.mul(a, b))


def _div(a: float, b: float) -> float:
    # Callers only divide by positive numbers; overflow is caught by the
    # finiteness checks.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return float(ops.div(a, b))


def _apply(op: Callable[[np.ndarray], np.ndarray], v: np.ndarray) -> np.ndarray:
    """Apply a validated linear operator (dense ``ops.matvec`` or callable)."""
    return op(v)


# --- input validation ----------------------------------------------------------------


def _as_float_array(a, name: str) -> np.ndarray:
    arr = np.asarray(a)
    if np.iscomplexobj(arr):
        raise TypeError(f"{name} must be real, got dtype {arr.dtype}")
    if not (np.issubdtype(arr.dtype, np.number) or arr.dtype == np.bool_):
        raise TypeError(f"{name} must be numeric, got dtype {arr.dtype}")
    return arr.astype(np.float64, copy=False)


def _as_vector(v, n: int | None, name: str) -> np.ndarray:
    arr = _as_float_array(v, name)
    if arr.ndim != 1 or (n is not None and arr.shape[0] != n):
        expected = "(n,)" if n is None else f"({n},)"
        raise ValueError(f"{name} must have shape {expected}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _as_operator(op, n: int, name: str) -> Callable[[np.ndarray], np.ndarray]:
    if callable(op):

        def apply(v: np.ndarray) -> np.ndarray:
            out = np.asarray(op(v.copy()))
            if np.iscomplexobj(out):
                raise TypeError(f"{name}(v) must be real, got dtype {out.dtype}")
            if out.shape != (n,):
                raise ValueError(f"{name}(v) must have shape ({n},), got {out.shape}")
            return out.astype(np.float64, copy=False)

        return apply

    mat = _as_float_array(op, name)
    if mat.shape != (n, n):
        raise ValueError(f"{name} must have shape ({n}, {n}), got {mat.shape}")
    if not np.all(np.isfinite(mat)):
        raise ValueError(f"{name} must be finite")
    # A symmetrized product Q D Q^T can be off by a few ulps; a genuinely nonsymmetric
    # matrix is off by far more than 2 n eps ||A||_F.
    asym = np.linalg.norm(mat - mat.T)
    if asym > 2 * n * _EPS * np.linalg.norm(mat):
        raise ValueError(f"{name} must be symmetric (||{name} - {name}^T||_F = {asym:.3e})")

    def apply_dense(v: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore"):
            return ops.matvec(mat, v)

    return apply_dense


def _check_tolerance(value: float, name: str) -> float:
    value = float(value)
    if not (np.isfinite(value) and value >= 0):
        raise ValueError(f"{name} must be finite and >= 0, got {value}")
    return value


# --- solver --------------------------------------------------------------------------


def cg(
    A: Operator,
    b,
    *,
    x0=None,
    rtol: float = 1e-10,
    atol: float = 0.0,
    max_iter: int | None = None,
    preconditioner: Operator | None = None,
) -> CGResult:
    """Solve ``A x = b`` for symmetric positive definite ``A`` by (preconditioned) CG.

    Parameters
    ----------
    A
        SPD matrix, as a dense ``(n, n)`` array or a callable ``v -> A v`` returning
        shape ``(n,)``.
    b
        Right-hand side, shape ``(n,)``.
    x0
        Starting point, shape ``(n,)``; zero if omitted.
    rtol, atol
        Stop once ``||b - A x||_2 <= max(rtol * ||b||_2, atol)``; both must be >= 0.
    max_iter
        Maximum number of iterations, ``10 n`` if omitted.
    preconditioner
        Applies ``M^{-1}`` for an SPD preconditioner ``M``: a dense ``(n, n)`` array
        holding ``M^{-1}`` or a callable ``r -> M^{-1} r``. No preconditioning if
        omitted.

    Returns
    -------
    CGResult
        Never raises for numerical breakdown; the status says why the solver stopped.

    Raises
    ------
    ValueError
        On wrong shapes, non-finite dense input, a nonsymmetric dense ``A`` or
        preconditioner, or invalid tolerances or ``max_iter``.
    TypeError
        On complex or non-numeric input.
    """
    b = _as_vector(b, None, "b")
    n = b.shape[0]
    apply_A = _as_operator(A, n, "A")
    apply_M = None if preconditioner is None else _as_operator(preconditioner, n, "preconditioner")
    rtol = _check_tolerance(rtol, "rtol")
    atol = _check_tolerance(atol, "atol")
    if max_iter is None:
        max_iter = 10 * n
    if isinstance(max_iter, bool) or int(max_iter) != max_iter or max_iter < 0:
        raise ValueError(f"max_iter must be a non-negative integer, got {max_iter!r}")
    max_iter = int(max_iter)

    b_norm = _norm(b)
    tol = max(_mul(rtol, b_norm), atol)

    def precondition(r: np.ndarray) -> np.ndarray:
        return r if apply_M is None else _apply(apply_M, r)

    def true_residual(x: np.ndarray) -> tuple[np.ndarray, float]:
        """Return ``b - A x`` and its norm; the norm is NaN if it is not finite."""
        Ax = _apply(apply_A, x)
        if not np.all(np.isfinite(Ax)):
            return Ax, float("nan")
        r = b - Ax
        return r, _norm(r)

    def finish(status, x, k, history, r_true_norm, direction=None) -> CGResult:
        # The reported residual must belong to the returned x: recompute it whenever
        # r was updated recursively (r_true_norm is None).
        residual_norm = true_residual(x)[1] if r_true_norm is None else r_true_norm
        return CGResult(
            x=x,
            status=status,
            iterations=k,
            residual_norm=residual_norm,
            residual_history=tuple(history),
            direction=direction,
        )

    def start_direction(r: np.ndarray):
        """Return ``z = M^{-1} r``, ``r^T z`` and a status if they are unusable."""
        z = precondition(r)
        rz = _dot(r, z)
        if not (np.all(np.isfinite(z)) and np.isfinite(rz)):
            return z, rz, CGStatus.NON_FINITE
        if rz <= 0:
            return z, rz, CGStatus.PRECONDITIONER_NOT_SPD
        return z, rz, None

    k = 0
    history: list[float] = []
    if x0 is None:
        x = np.zeros(n)
        r = b.copy()
        r_norm = b_norm
    else:
        x = _as_vector(x0, n, "x0").copy()
        r, r_norm = true_residual(x)
        if not np.isfinite(r_norm):
            return CGResult(x, CGStatus.NON_FINITE, 0, float("nan"), ())
    history.append(r_norm)
    # ||r|| while r was computed as b - A x; None once r is updated recursively.
    r_true_norm: float | None = r_norm

    if r_norm <= tol:
        return finish(CGStatus.CONVERGED, x, k, history, r_true_norm)
    z, rz, bad = start_direction(r)
    if bad is not None:
        return finish(bad, x, k, history, r_true_norm)
    p = z

    while True:
        if k == max_iter:
            return finish(CGStatus.MAX_ITER, x, k, history, r_true_norm)

        Ap = _apply(apply_A, p)
        pAp = _dot(p, Ap)
        if not (np.all(np.isfinite(Ap)) and np.isfinite(pAp)):
            return finish(CGStatus.NON_FINITE, x, k, history, r_true_norm)
        if pAp <= 0:
            return finish(
                CGStatus.NONPOSITIVE_CURVATURE, x, k, history, r_true_norm, direction=p.copy()
            )

        alpha = _div(rz, pAp)
        x_new = _axpy(alpha, p, x)
        r_new = _axpy(-alpha, Ap, r)
        r_norm = _norm(r_new)
        if not (np.isfinite(alpha) and np.all(np.isfinite(x_new)) and np.isfinite(r_norm)):
            return finish(CGStatus.NON_FINITE, x, k, history, r_true_norm)
        x, r, r_true_norm = x_new, r_new, None
        k += 1
        history.append(r_norm)

        if r_norm <= tol:
            r_check, r_check_norm = true_residual(x)
            if not np.isfinite(r_check_norm):
                return CGResult(x, CGStatus.NON_FINITE, k, float("nan"), tuple(history))
            r, r_true_norm = r_check, r_check_norm
            if r_check_norm <= tol:
                return finish(CGStatus.CONVERGED, x, k, history, r_true_norm)
            # The recursive residual drifted from the true one: continue from the true
            # residual with a restarted direction.
            z, rz, bad = start_direction(r)
            if bad is not None:
                return finish(bad, x, k, history, r_true_norm)
            p = z
            continue

        z, rz_new, bad = start_direction(r)
        if bad is not None:
            return finish(bad, x, k, history, r_true_norm)
        beta = _div(rz_new, rz)
        rz = rz_new
        p = _axpy(beta, p, z)
