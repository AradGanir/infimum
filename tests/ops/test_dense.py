import numpy as np
import pytest
import scipy.linalg
from hypothesis import given
from hypothesis import strategies as st

from infimum import ops
from tests.ops.strategies import dims, matrices

EPS = np.finfo(np.float64).eps
UNIT_ROUNDOFF = EPS / 2
TINY = np.finfo(np.float64).smallest_subnormal


def gamma(n):
    """Higham's gamma_n = n u / (1 - n u), the constant of the standard error bounds."""
    return n * UNIT_ROUNDOFF / (1 - n * UNIT_ROUNDOFF)


def cost(func, *args, **kwargs):
    with ops.Ledger() as ledger:
        result = func(*args, **kwargs)
    return result, ledger


def spd(b):
    """A symmetric positive definite matrix built from an arbitrary square b."""
    return b @ b.T + np.eye(b.shape[0])


def diagonally_dominant(b):
    return b + (np.abs(b).sum() + 1.0) * np.eye(b.shape[0])


def triangular(t, lower):
    """A triangular matrix with diagonal entries of magnitude at least 1."""
    t = np.tril(t) if lower else np.triu(t)
    d = np.diag(t)
    np.fill_diagonal(t, np.where(d < 0, d - 1.0, d + 1.0))
    return t


# -- counts against hand-computed values --------------------------------------


@pytest.mark.parametrize(("n", "long_ops"), [(0, 0), (1, 0), (2, 2), (3, 7), (4, 16), (10, 210)])
def test_cholesky_cost(n, long_ops):
    _, ledger = cost(ops.cholesky, spd(np.ones((n, n))))
    assert dict(ledger.long_ops) == {"cholesky": long_ops}
    assert ledger.total_sqrts == n


@pytest.mark.parametrize(("n", "long_ops"), [(0, 0), (1, 0), (2, 2), (3, 8), (4, 20), (10, 330)])
def test_lu_cost(n, long_ops):
    _, ledger = cost(ops.lu, np.eye(n))
    assert dict(ledger.long_ops) == {"lu": long_ops}
    assert ledger.total_sqrts == 0


@pytest.mark.parametrize(
    ("m", "n", "long_ops", "sqrts"),
    # (6mnk - 3nk^2 + k^3) / 3 rounded, k = min(m, n):
    # 4/3 -> 1, 56/3 -> 19, 44/3 -> 15, 108/3 = 36.
    [(0, 3, 0, 0), (3, 0, 0, 0), (1, 1, 1, 1), (3, 2, 19, 2), (2, 3, 15, 2), (3, 3, 36, 3)],
)
def test_qr_cost(m, n, long_ops, sqrts):
    _, ledger = cost(ops.qr, np.ones((m, n)))
    assert dict(ledger.long_ops) == {"qr": long_ops}
    assert ledger.total_sqrts == sqrts


@pytest.mark.parametrize(
    ("n", "rhs_shape", "unit", "long_ops"),
    [
        (0, (0,), False, 0),
        (1, (1,), False, 1),
        (3, (3,), False, 6),
        (3, (3,), True, 3),
        (3, (3, 2), False, 12),
        (4, (4, 3), True, 18),
    ],
)
@pytest.mark.parametrize("lower", [True, False])
def test_solve_triangular_cost(n, rhs_shape, unit, long_ops, lower):
    _, ledger = cost(
        ops.solve_triangular, np.eye(n), np.ones(rhs_shape), lower=lower, unit_diagonal=unit
    )
    assert dict(ledger.long_ops) == {"solve_triangular": long_ops}


@pytest.mark.parametrize(
    ("n", "rhs_shape", "long_ops"),
    [(0, (0,), 0), (1, (1,), 1), (3, (3,), 17), (3, (3, 2), 26), (4, (4, 1), 36)],
)
def test_solve_cost(n, rhs_shape, long_ops):
    _, ledger = cost(ops.solve, np.eye(n), np.ones(rhs_shape))
    assert dict(ledger.long_ops) == {"solve": long_ops}


def test_failed_cholesky_is_charged_in_full():
    with ops.Ledger() as ledger, pytest.raises(np.linalg.LinAlgError):
        ops.cholesky(-np.eye(3))
    assert dict(ledger.long_ops) == {"cholesky": 7}
    assert ledger.total_sqrts == 3


def test_failed_solve_is_charged_in_full():
    with ops.Ledger() as ledger, pytest.raises(np.linalg.LinAlgError):
        ops.solve(np.zeros((2, 2)), np.ones(2))
    assert dict(ledger.long_ops) == {"solve": 6}


def test_zero_diagonal_triangular_solve_raises_and_charges_nothing():
    t = np.array([[1.0, 0.0], [2.0, 0.0]])
    with ops.Ledger() as ledger, pytest.raises(np.linalg.LinAlgError, match="index 1"):
        ops.solve_triangular(t, np.ones(2), lower=True)
    assert ledger.total == 0


def test_dense_ops_count_nothing_when_inactive():
    ledger = ops.Ledger()
    ops.cholesky(np.eye(3))
    ops.lu(np.eye(3))
    ops.qr(np.eye(3))
    ops.solve(np.eye(3), np.ones(3))
    ops.solve_triangular(np.eye(3), np.ones(3), lower=True)
    assert ledger.total == 0


# -- results: equal to numpy's, or within the standard error bounds ----------


@given(st.data(), dims)
def test_cholesky_matches_numpy(data, n):
    a = spd(data.draw(matrices(n, n)))
    a0 = a.copy()
    np.testing.assert_array_equal(ops.cholesky(a), np.linalg.cholesky(a))
    np.testing.assert_array_equal(a, a0)


def test_cholesky_reads_only_the_lower_triangle():
    a = spd(np.arange(9.0).reshape(3, 3))
    junk = a + np.triu(np.full((3, 3), 7.0), 1)
    np.testing.assert_array_equal(ops.cholesky(junk), ops.cholesky(a))


@given(st.data(), dims, dims)
def test_qr_matches_numpy(data, m, n):
    a = data.draw(matrices(m, n))
    a0 = a.copy()
    q, r = ops.qr(a)
    q_ref, r_ref = np.linalg.qr(a, mode="reduced")
    np.testing.assert_array_equal(q, q_ref)
    np.testing.assert_array_equal(r, r_ref)
    assert q.shape == (m, min(m, n)) and r.shape == (min(m, n), n)
    np.testing.assert_array_equal(a, a0)


@given(st.data(), dims, st.integers(0, 3), st.booleans())
def test_solve_matches_numpy(data, n, r, vector_rhs):
    a = diagonally_dominant(data.draw(matrices(n, n)))
    b = data.draw(matrices(n, 1 if vector_rhs else r))
    if vector_rhs:
        b = b[:, 0]
    a0, b0 = a.copy(), b.copy()
    x = ops.solve(a, b)
    np.testing.assert_array_equal(x, np.linalg.solve(a, b))
    assert x.shape == b.shape
    np.testing.assert_array_equal(a, a0)
    np.testing.assert_array_equal(b, b0)


@given(st.data(), dims)
def test_lu_backward_error_and_structure(data, n):
    # Higham (2002), Thm. 9.3: L U = A[perm] + dA with |dA| <= gamma_n |L| |U|;
    # forming L @ U in floating point adds at most another gamma_n |L| |U|.
    a = data.draw(matrices(n, n))
    a0 = a.copy()
    perm, lower, upper = ops.lu(a)

    np.testing.assert_array_equal(np.sort(perm), np.arange(n))
    np.testing.assert_array_equal(np.diag(lower), np.ones(n))
    np.testing.assert_array_equal(lower, np.tril(lower))
    np.testing.assert_array_equal(upper, np.triu(upper))
    assert np.all(np.abs(lower) <= 1.0)
    # Elimination can still cancel down to subnormal numbers; each long
    # operation then adds an absolute error of at most TINY (Higham 2002,
    # eq. (2.8)), carried through at most n products with entries of U.
    underflow = 4 * n * TINY * (1.0 + np.abs(upper).max(initial=0.0))
    bound = 2 * gamma(n) * (np.abs(lower) @ np.abs(upper)) + underflow
    assert np.all(np.abs(a[perm] - lower @ upper) <= bound)
    np.testing.assert_array_equal(a, a0)


@given(st.data(), dims)
def test_lu_matches_scipy(data, n):
    a = data.draw(matrices(n, n))
    perm, lower, upper = ops.lu(a)
    p, lower_ref, upper_ref = scipy.linalg.lu(a, p_indices=True)
    np.testing.assert_array_equal(lower, lower_ref)
    np.testing.assert_array_equal(upper, upper_ref)
    # scipy's p satisfies A == L[p] @ U; ops' perm is its inverse.
    np.testing.assert_array_equal(perm[p], np.arange(n))


def test_lu_of_singular_matrix_leaves_zero_pivot():
    a = np.array([[0.0, 1.0], [0.0, 2.0]])
    perm, lower, upper = ops.lu(a)
    np.testing.assert_array_equal(a[perm], lower @ upper)
    assert upper[1, 1] == 0.0 or upper[0, 0] == 0.0


def test_lu_pivots_on_largest_entry():
    perm, lower, upper = ops.lu(np.array([[1.0, 2.0], [4.0, 3.0]]))
    np.testing.assert_array_equal(perm, [1, 0])
    np.testing.assert_array_equal(lower, [[1.0, 0.0], [0.25, 1.0]])
    np.testing.assert_array_equal(upper, [[4.0, 3.0], [0.0, 1.25]])


@given(st.data(), dims, st.integers(0, 3), st.booleans(), st.booleans())
def test_solve_triangular_backward_error(data, n, r, lower, vector_rhs):
    # Higham (2002), Thm. 8.5: (T + dT) x = b with |dT| <= gamma_n |T|, so the
    # residual is at most gamma_n |T| |x|; computing it adds gamma_{n+1} terms.
    t = triangular(data.draw(matrices(n, n)), lower)
    b = data.draw(matrices(n, 1 if vector_rhs else r))
    if vector_rhs:
        b = b[:, 0]
    t0, b0 = t.copy(), b.copy()
    x = ops.solve_triangular(t, b, lower=lower)

    assert x.shape == b.shape and x.dtype == np.float64
    bound = 2 * gamma(n + 1) * (np.abs(t) @ np.abs(x) + np.abs(b))
    assert np.all(np.abs(b - t @ x) <= bound)
    np.testing.assert_array_equal(t, t0)
    np.testing.assert_array_equal(b, b0)


@given(st.data(), dims, st.integers(0, 3), st.booleans(), st.booleans(), st.booleans())
def test_solve_triangular_matches_scipy(data, n, r, lower, unit, vector_rhs):
    t = triangular(data.draw(matrices(n, n)), lower)
    b = data.draw(matrices(n, 1 if vector_rhs else r))
    if vector_rhs:
        b = b[:, 0]
    x = ops.solve_triangular(t, b, lower=lower, unit_diagonal=unit)
    if n:  # scipy 1.13 (Python 3.9) rejects empty input
        ref = scipy.linalg.solve_triangular(t, b, lower=lower, unit_diagonal=unit)
        np.testing.assert_array_equal(x, ref)
    else:
        assert x.shape == b.shape


@given(st.data(), dims, st.booleans())
def test_solve_triangular_reads_only_its_triangle(data, n, lower):
    t = triangular(data.draw(matrices(n, n)), lower)
    junk = data.draw(matrices(n, n))
    b = np.ones(n)
    other = np.triu(junk, 1) if lower else np.tril(junk, -1)
    x = ops.solve_triangular(t, b, lower=lower)
    np.testing.assert_array_equal(ops.solve_triangular(t + other, b, lower=lower), x)

    # unit_diagonal ignores the stored diagonal and acts as if it were all ones.
    unit = t - np.diag(np.diag(t)) + np.eye(n)
    np.testing.assert_array_equal(
        ops.solve_triangular(t, b, lower=lower, unit_diagonal=True),
        ops.solve_triangular(unit, b, lower=lower),
    )


def test_integer_input_gives_float64_results():
    assert ops.cholesky([[4, 2], [2, 2]]).dtype == np.float64
    assert ops.lu([[1, 2], [3, 4]]).U.dtype == np.float64
    assert ops.qr([[1, 2], [3, 4]]).Q.dtype == np.float64
    np.testing.assert_array_equal(ops.solve([[2, 0], [0, 4]], [2, 4]), [1.0, 1.0])
    np.testing.assert_array_equal(
        ops.solve_triangular([[2, 0], [1, 1]], [2, 2], lower=True), [1.0, 1.0]
    )


def test_non_contiguous_input():
    big = spd(np.arange(36.0).reshape(6, 6) / 10)
    a = big[::2, ::2]
    np.testing.assert_array_equal(ops.cholesky(a), np.linalg.cholesky(a))
    perm, lower, upper = ops.lu(a)
    np.testing.assert_allclose(a[perm], lower @ upper, rtol=0, atol=10 * EPS * np.abs(a).max())


# -- shape errors -------------------------------------------------------------


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: ops.cholesky(np.ones((2, 3))), "cholesky: A must be square"),
        (lambda: ops.cholesky(np.ones(3)), "cholesky: A must be a 2-D array"),
        (lambda: ops.lu(np.ones((3, 2))), "lu: A must be square"),
        (lambda: ops.qr(np.ones(3)), "qr: A must be a 2-D array"),
        (lambda: ops.solve(np.ones((2, 3)), np.ones(2)), "solve: A must be square"),
        (lambda: ops.solve(np.eye(2), np.ones(3)), "solve: b must have 2 rows"),
        (lambda: ops.solve(np.eye(2), np.ones((3, 1))), "solve: b must have 2 rows"),
        (lambda: ops.solve(np.eye(2), 1.0), "solve: b must be a 1-D array"),
        (lambda: ops.solve(np.eye(2), np.ones((2, 1, 1))), "solve: b must be a 2-D array"),
        (
            lambda: ops.solve_triangular(np.ones((2, 3)), np.ones(2), lower=True),
            "solve_triangular: T must be square",
        ),
        (
            lambda: ops.solve_triangular(np.eye(2), np.ones(3), lower=False),
            "solve_triangular: b must have 2 rows",
        ),
    ],
)
def test_shape_errors(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_lower_must_be_given_explicitly():
    with pytest.raises(TypeError):
        ops.solve_triangular(np.eye(2), np.ones(2))
