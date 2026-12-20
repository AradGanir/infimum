import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from infimum import ops
from tests.ops.strategies import dims, elements, matrices, vectors


def cost(func, *args):
    """Run func under a fresh ledger and return (result, ledger)."""
    with ops.Ledger() as ledger:
        result = func(*args)
    return result, ledger


# -- counts against hand-computed values --------------------------------------


@pytest.mark.parametrize("n", [0, 1, 4])
def test_dot_cost(n):
    _, ledger = cost(ops.dot, np.ones(n), np.ones(n))
    assert dict(ledger.long_ops) == {"dot": n}
    assert ledger.total_sqrts == 0


@pytest.mark.parametrize("n", [0, 1, 4])
def test_norm_cost(n):
    _, ledger = cost(ops.norm, np.ones(n))
    assert dict(ledger.long_ops) == {"norm": n}
    assert dict(ledger.sqrts) == {"norm": 1}


@pytest.mark.parametrize("alpha", [0.0, 1.0, -2.5])
def test_axpy_cost_does_not_depend_on_alpha(alpha):
    _, ledger = cost(ops.axpy, alpha, np.ones(5), np.ones(5))
    assert dict(ledger.long_ops) == {"axpy": 5}


@pytest.mark.parametrize(("m", "n", "expected"), [(0, 3, 0), (1, 1, 1), (2, 3, 6), (4, 1, 4)])
def test_outer_cost(m, n, expected):
    _, ledger = cost(ops.outer, np.ones(m), np.ones(n))
    assert dict(ledger.long_ops) == {"outer": expected}


@pytest.mark.parametrize(("m", "n", "expected"), [(0, 3, 0), (3, 0, 0), (1, 1, 1), (2, 5, 10)])
def test_matvec_and_rmatvec_cost(m, n, expected):
    a = np.ones((m, n))
    _, ledger = cost(ops.matvec, a, np.ones(n))
    assert dict(ledger.long_ops) == {"matvec": expected}
    _, ledger = cost(ops.rmatvec, a, np.ones(m))
    assert dict(ledger.long_ops) == {"rmatvec": expected}


@pytest.mark.parametrize(
    ("m", "k", "n", "expected"),
    [(0, 2, 3, 0), (2, 0, 3, 0), (1, 1, 1, 1), (2, 3, 4, 24), (5, 1, 2, 10)],
)
def test_matmul_cost(m, k, n, expected):
    _, ledger = cost(ops.matmul, np.ones((m, k)), np.ones((k, n)))
    assert dict(ledger.long_ops) == {"matmul": expected}


def test_costs_accumulate_by_type():
    a = np.ones((3, 2))
    with ops.Ledger() as ledger:
        y = ops.matvec(a, np.ones(2))
        ops.dot(y, y)
        ops.dot(y, y)
        ops.norm(y)
    assert dict(ledger.long_ops) == {"matvec": 6, "dot": 6, "norm": 3}
    assert dict(ledger.calls) == {"matvec": 1, "dot": 2, "norm": 1}
    assert ledger.total == 15
    assert ledger.total_sqrts == 1


def test_ops_count_nothing_when_inactive():
    ledger = ops.Ledger()
    assert ops.dot([1.0, 2.0], [3.0, 4.0]) == 11.0
    np.testing.assert_array_equal(ops.matmul(np.eye(2), np.eye(2)), np.eye(2))
    assert ledger.total == 0


# -- results equal numpy's ----------------------------------------------------


@given(st.data(), dims)
def test_dot_norm_axpy_match_numpy(data, n):
    x = data.draw(vectors(n))
    y = data.draw(vectors(n))
    alpha = data.draw(elements)
    x0, y0 = x.copy(), y.copy()

    assert ops.dot(x, y) == np.dot(x, y)
    assert ops.norm(x) == np.linalg.norm(x)
    np.testing.assert_array_equal(ops.axpy(alpha, x, y), alpha * x + y)
    np.testing.assert_array_equal(x, x0)
    np.testing.assert_array_equal(y, y0)


@given(st.data(), dims, dims, dims)
def test_products_match_numpy(data, m, k, n):
    a = data.draw(matrices(m, k))
    b = data.draw(matrices(k, n))
    x = data.draw(vectors(k))
    y = data.draw(vectors(m))
    copies = [v.copy() for v in (a, b, x, y)]

    np.testing.assert_array_equal(ops.outer(y, x), np.outer(y, x))
    np.testing.assert_array_equal(ops.matvec(a, x), a @ x)
    np.testing.assert_array_equal(ops.rmatvec(a, y), a.T @ y)
    np.testing.assert_array_equal(ops.matmul(a, b), a @ b)
    for original, copy in zip((a, b, x, y), copies):
        np.testing.assert_array_equal(original, copy)


@given(st.data(), dims, dims)
def test_products_on_non_contiguous_views(data, m, n):
    big = data.draw(matrices(2 * m, 2 * n))
    a = big[::2, ::-2]
    x = big[0, ::2] if m else np.zeros(n)
    assert not a.flags.c_contiguous or a.size <= 1
    np.testing.assert_array_equal(ops.matvec(a, x), a @ x)
    np.testing.assert_array_equal(ops.matmul(a, a.T), a @ a.T)


def test_results_are_float64_for_integer_and_float32_input():
    assert ops.dot([1, 2], [3, 4]).dtype == np.float64
    assert ops.norm(np.array([3, 4], dtype=np.int32)) == 5.0
    assert ops.matvec(np.eye(2, dtype=np.float32), [1, 2]).dtype == np.float64
    assert ops.matmul([[1, 2]], [[3], [4]]).dtype == np.float64
    assert ops.axpy(2, [True, False], [1, 1]).dtype == np.float64
    assert ops.outer([1], [2]).dtype == np.float64


# -- shape and type errors ----------------------------------------------------


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: ops.dot(np.ones(3), np.ones(4)), "dot: incompatible shapes"),
        (lambda: ops.dot(np.ones((2, 2)), np.ones(4)), "dot: x must be a 1-D array"),
        (lambda: ops.dot(1.0, 2.0), "dot: x must be a 1-D array"),
        (lambda: ops.norm(np.ones((2, 2))), "norm: x must be a 1-D array"),
        (lambda: ops.axpy(np.ones(2), np.ones(2), np.ones(2)), "axpy: alpha must be a scalar"),
        (lambda: ops.axpy(1.0, np.ones(2), np.ones(3)), "axpy: incompatible shapes"),
        (lambda: ops.outer(np.ones((2, 1)), np.ones(2)), "outer: x must be a 1-D array"),
        (lambda: ops.matvec(np.ones((2, 3)), np.ones(2)), "matvec: incompatible shapes"),
        (lambda: ops.matvec(np.ones(3), np.ones(3)), "matvec: A must be a 2-D array"),
        (lambda: ops.matvec(np.ones((2, 3)), np.ones((3, 1))), "matvec: x must be a 1-D"),
        (lambda: ops.rmatvec(np.ones((2, 3)), np.ones(3)), "rmatvec: incompatible shapes"),
        (lambda: ops.matmul(np.ones((2, 3)), np.ones((2, 3))), "matmul: incompatible shapes"),
        (lambda: ops.matmul(np.ones((2, 3)), np.ones(3)), "matmul: B must be a 2-D array"),
        (lambda: ops.matmul(np.ones((1, 2, 3)), np.ones((3, 1))), "matmul: A must be a 2-D"),
    ],
)
def test_shape_errors(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_failed_call_records_nothing():
    with ops.Ledger() as ledger, pytest.raises(ValueError):
        ops.dot(np.ones(3), np.ones(4))
    assert ledger.total == 0
    assert dict(ledger.calls) == {}


@pytest.mark.parametrize(
    "bad", [np.ones(2, dtype=complex), np.array(["a", "b"]), np.array([1, None], dtype=object)]
)
def test_non_real_input_is_rejected(bad):
    with pytest.raises(TypeError, match="dot: x must be real numeric"):
        ops.dot(bad, np.ones(2))
