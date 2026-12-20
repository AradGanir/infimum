"""Tier 1 tests for the conjugate gradient solver (infimum.linalg.cg).

Every numerical assertion is an error bound with a stated constant, not a tuned
tolerance. Notation: eps = machine epsilon of float64, n = dimension,
kappa = ||A||_2 ||A^{-1}||_2, gamma(m) = m eps / (1 - m eps) (Higham, "Accuracy and
Stability of Numerical Algorithms", 2nd ed., section 3.1). numpy is used as an
oracle only (eigenvalues, matrix products in float64).
"""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from infimum import ops
from infimum.linalg import CGResult, CGStatus, cg

EPS = np.finfo(np.float64).eps


def gamma(m):
    return m * EPS / (1 - m * EPS)


def spd_with_eigenvalues(eigvals, seed=0):
    """Return Q diag(eigvals) Q^T, symmetrized, for a random orthogonal Q."""
    eigvals = np.asarray(eigvals, dtype=np.float64)
    n = eigvals.size
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = (Q * eigvals) @ Q.T
    return (A + A.T) / 2


def spd_with_condition(n, kappa, seed=0):
    """SPD matrix with eigenvalues log-spaced in [1, kappa]."""
    return spd_with_eigenvalues(np.geomspace(1.0, kappa, n), seed)


def lambda_bounds(A):
    """Extreme eigenvalues of the stored matrix A, with a guaranteed enclosure.

    eigvalsh is backward stable: its eigenvalues are exact for A + E with
    ||E||_2 <= c n eps ||A||_2 (Weyl), so each computed eigenvalue is within that of the
    true one. c = 10 covers the constant of LAPACK's symmetric eigensolver with margin.
    """
    lam = np.linalg.eigvalsh(A)
    slack = 10 * A.shape[0] * EPS * np.max(np.abs(lam))
    return lam[0] - slack, lam[-1] + slack


def forward_error_bound(A, x, x_star, b, residual_norm):
    """Rigorous bound on ||x - x*||_2 for b = fl(A x*) and a computed x.

    With b = A x* + f, ||f|| <= gamma(n) ||A|| ||x*|| (rounding of the product), and the
    computed residual r_hat = fl(b - A x) = b - A x + g, ||g|| <= gamma(n+1)(||A|| ||x||
    + ||b||):

        ||x - x*|| = ||A^{-1}(f - (b - A x))||
                   <= ||A^{-1}|| (||r_hat|| + gamma(n+1)(||A|| ||x|| + ||b||)
                                  + gamma(n) ||A|| ||x*||).

    The products in the right-hand side use 2-norms of matrices bounded by the
    eigenvalue enclosure, so this is about kappa * (relative residual + n eps).
    """
    n = A.shape[0]
    lam_min, lam_max = lambda_bounds(A)
    assert lam_min > 0
    norm_A = lam_max
    rounding = gamma(n + 1) * (norm_A * np.linalg.norm(x) + np.linalg.norm(b)) + gamma(
        n
    ) * norm_A * np.linalg.norm(x_star)
    return (residual_norm + rounding) / lam_min


def a_norm(A, v):
    return float(np.sqrt(max(v @ A @ v, 0.0)))


def assert_honest_result(res, A, b, *, rtol, atol=0.0):
    """Status, residual and history must describe the returned x truthfully."""
    assert isinstance(res, CGResult)
    assert res.x.dtype == np.float64
    assert np.all(np.isfinite(res.x))
    assert len(res.residual_history) == res.iterations + 1
    true_res = np.linalg.norm(b - A @ res.x)
    # residual_norm is the norm of a true residual: equal to an independent recomputation
    # up to the rounding of b - A x, gamma(n+1)(||A|| ||x|| + ||b||).
    n = b.size
    slack = gamma(n + 1) * (np.linalg.norm(A, 2) * np.linalg.norm(res.x) + np.linalg.norm(b))
    assert abs(res.residual_norm - true_res) <= slack
    if res.status is CGStatus.CONVERGED:
        assert res.residual_norm <= max(rtol * np.linalg.norm(b), atol)


# --- error bounds ---------------------------------------------------------------------


@pytest.mark.parametrize("kappa", [1e1, 1e3, 1e5])
def test_a_norm_error_obeys_kappa_bound(kappa):
    """||x_k - x*||_A <= 2 rho^k ||x_0 - x*||_A + floor, rho = (sqrt k - 1)/(sqrt k + 1).

    The bound (Nocedal and Wright, eq. (5.36)) holds in exact arithmetic. In floating
    point the error stops decreasing at the attainable accuracy; the floor is that level,
    ||e||_A <= ||A^{-1}||^{1/2} ||r|| with ||r|| at most c k eps ||A|| max_j ||x_j|| for
    the gap between recursive and true residuals after k steps (here c = 10 n). The
    iterates x_k are obtained by stopping the solver after k iterations, which runs the
    identical arithmetic.
    """
    n = 40
    A = spd_with_condition(n, kappa, seed=1)
    rng = np.random.default_rng(2)
    x_star = rng.standard_normal(n)
    b = A @ x_star
    lam_min, lam_max = lambda_bounds(A)
    kappa_hat = lam_max / lam_min
    rho = (np.sqrt(kappa_hat) - 1) / (np.sqrt(kappa_hat) + 1)
    e0 = a_norm(A, x_star)
    xmax = np.linalg.norm(x_star)
    for k in range(0, 3 * n):
        res = cg(A, b, rtol=0.0, max_iter=k)
        assert res.iterations <= k
        xmax = max(xmax, np.linalg.norm(res.x))
        floor = 10 * n * (k + 1) * EPS * lam_max * xmax / np.sqrt(lam_min)
        assert a_norm(A, res.x - x_star) <= 2 * rho**k * e0 + floor
        if res.status is not CGStatus.MAX_ITER:
            break


@pytest.mark.parametrize("kappa", [1.0, 1e2, 1e4, 1e6, 1e8])
@pytest.mark.parametrize("n", [1, 2, 10, 50])
def test_converged_solution_meets_forward_and_backward_error_bounds(n, kappa):
    A = spd_with_condition(n, kappa, seed=n)
    rng = np.random.default_rng(n + 1)
    x_star = rng.standard_normal(n)
    b = A @ x_star
    rtol = 1e-10
    res = cg(A, b, rtol=rtol, max_iter=100 * n)

    assert res.status is CGStatus.CONVERGED
    assert_honest_result(res, A, b, rtol=rtol)
    # Normwise backward error (Rigal and Gaches): eta = ||r|| / (||A|| ||x|| + ||b||).
    eta = res.residual_norm / (np.linalg.norm(A, 2) * np.linalg.norm(res.x) + np.linalg.norm(b))
    assert eta <= rtol
    err = np.linalg.norm(res.x - x_star)
    assert err <= forward_error_bound(A, res.x, x_star, b, res.residual_norm)


def test_forward_error_matches_numpy_oracle_within_bound():
    n, kappa = 30, 1e6
    A = spd_with_condition(n, kappa, seed=7)
    x_star = np.random.default_rng(8).standard_normal(n)
    b = A @ x_star
    res = cg(A, b, rtol=1e-12, max_iter=50 * n)
    assert res.status is CGStatus.CONVERGED
    x_ref = np.linalg.solve(A, b)
    bound_cg = forward_error_bound(A, res.x, x_star, b, res.residual_norm)
    # LU with partial pivoting: ||b - A x_ref|| <= c n eps ||A|| ||x_ref||; c = 10 n
    # covers the growth factor for an SPD matrix (no growth) and the solve's constant.
    r_ref = 10 * n * EPS * np.linalg.norm(A, 2) * np.linalg.norm(x_ref)
    bound_ref = forward_error_bound(A, x_ref, x_star, b, r_ref)
    assert np.linalg.norm(res.x - x_ref) <= bound_cg + bound_ref


# --- finite termination ---------------------------------------------------------------


@pytest.mark.parametrize(
    "distinct",
    [[1.0], [1.0, 3.0], [1.0, 2.0, 5.0], [0.5, 1.0, 4.0, 9.0, 10.0]],
)
def test_terminates_in_number_of_distinct_eigenvalues(distinct):
    """Theorem 5.4: r distinct eigenvalues -> at most r iterations (exact arithmetic).

    With r small, the r-step residual is at rounding level, about r n eps kappa ||b||,
    far below the tolerance 1e3 n eps kappa ||b|| used here.
    """
    n = 30
    eig = np.resize(np.asarray(distinct), n)
    A = spd_with_eigenvalues(eig, seed=len(distinct))
    b = np.random.default_rng(3).standard_normal(n)
    kappa = max(distinct) / min(distinct)
    rtol = 1e3 * n * EPS * kappa
    res = cg(A, b, rtol=rtol)
    assert res.status is CGStatus.CONVERGED
    assert res.iterations <= len(distinct)
    assert_honest_result(res, A, b, rtol=rtol)


@pytest.mark.parametrize("width", [1e-12, 1e-9])
def test_tight_clusters_terminate_in_number_of_clusters(width):
    """Eigenvalues in r clusters of relative width w: after r steps the residual is
    O(w) relative (Nocedal and Wright, sec. 5.1, clustered eigenvalues), so with tolerance
    1e3 w the solver stops within r iterations.
    """
    n, centers = 30, np.array([1.0, 4.0, 10.0])
    rng = np.random.default_rng(4)
    eig = np.resize(centers, n) * (1 + width * rng.uniform(-1, 1, n))
    A = spd_with_eigenvalues(eig, seed=5)
    b = rng.standard_normal(n)
    rtol = 1e3 * width
    res = cg(A, b, rtol=rtol)
    assert res.status is CGStatus.CONVERGED
    assert res.iterations <= centers.size
    assert_honest_result(res, A, b, rtol=rtol)


# --- preconditioning ------------------------------------------------------------------


def test_exact_preconditioner_converges_in_one_iteration():
    """With M = A, z_0 = x* and alpha_0 = 1, so x_1 = x* up to rounding."""
    n, kappa = 25, 1e4
    A = spd_with_condition(n, kappa, seed=9)
    b = np.random.default_rng(10).standard_normal(n)
    A_inv = np.linalg.inv(A)
    A_inv = (A_inv + A_inv.T) / 2
    rtol = 1e3 * n * EPS * kappa
    res = cg(A, b, rtol=rtol, preconditioner=A_inv)
    assert res.status is CGStatus.CONVERGED
    assert res.iterations == 1
    assert_honest_result(res, A, b, rtol=rtol)


def test_jacobi_preconditioner_fixes_bad_scaling():
    """A = D S D with S well conditioned: Jacobi preconditioning removes D, so PCG
    needs about as many iterations as CG on S, while plain CG needs many more."""
    n = 40
    S = spd_with_condition(n, 10.0, seed=11)
    d = np.geomspace(1.0, 1e3, n)
    A = d[:, None] * S * d[None, :]
    A = (A + A.T) / 2
    b = np.random.default_rng(12).standard_normal(n)
    rtol = 1e-10
    plain = cg(A, b, rtol=rtol, max_iter=100 * n)
    pre = cg(A, b, rtol=rtol, preconditioner=lambda r: r / np.diag(A))
    on_s = cg(S, b, rtol=rtol)
    assert pre.status is CGStatus.CONVERGED
    assert_honest_result(pre, A, b, rtol=rtol)
    assert pre.iterations <= 2 * on_s.iterations
    assert plain.iterations > 2 * pre.iterations


def test_callable_and_dense_operators_give_identical_iterates():
    n = 20
    A = spd_with_condition(n, 1e3, seed=13)
    M = np.diag(1 / np.diag(A))
    b = np.random.default_rng(14).standard_normal(n)
    dense = cg(A, b, preconditioner=M)
    func = cg(lambda v: A @ v, b, preconditioner=lambda r: M @ r)
    np.testing.assert_array_equal(dense.x, func.x)
    assert dense.residual_history == func.residual_history
    assert dense.iterations == func.iterations


def test_x0_at_solution_returns_immediately():
    A = spd_with_condition(5, 10.0)
    x_star = np.arange(1.0, 6.0)
    b = A @ x_star
    res = cg(A, b, x0=x_star, rtol=1e-12)
    # b - A x_star is the rounding error of fl(A x_star), below 1e-12 ||b|| here.
    assert res.status is CGStatus.CONVERGED
    assert res.iterations == 0
    np.testing.assert_array_equal(res.x, x_star)
    assert not np.shares_memory(res.x, x_star)


# --- property-based -------------------------------------------------------------------


@settings(deadline=None, max_examples=60)
@given(
    n=st.integers(1, 30),
    log_kappa=st.floats(0.0, 8.0),
    seed=st.integers(0, 2**32 - 1),
    use_x0=st.booleans(),
)
def test_property_converges_with_honest_bounds(n, log_kappa, seed, use_x0):
    kappa = 10.0**log_kappa
    A = spd_with_condition(n, kappa, seed=seed)
    rng = np.random.default_rng(seed)
    x_star = rng.standard_normal(n)
    b = A @ x_star
    x0 = rng.standard_normal(n) if use_x0 else None
    rtol = 1e-10
    res = cg(A, b, x0=x0, rtol=rtol, max_iter=100 * n)
    assert res.status is CGStatus.CONVERGED
    assert_honest_result(res, A, b, rtol=rtol)
    assert np.linalg.norm(res.x - x_star) <= forward_error_bound(
        A, res.x, x_star, b, res.residual_norm
    )


@settings(deadline=None, max_examples=60)
@given(
    n=st.integers(1, 30),
    log_kappa=st.floats(0.0, 6.0),
    seed=st.integers(0, 2**32 - 1),
)
def test_property_jacobi_preconditioned_converges(n, log_kappa, seed):
    A = spd_with_condition(n, 10.0**log_kappa, seed=seed)
    b = np.random.default_rng(seed).standard_normal(n)
    rtol = 1e-10
    res = cg(A, b, rtol=rtol, max_iter=100 * n, preconditioner=lambda r: r / np.diag(A))
    assert res.status is CGStatus.CONVERGED
    assert_honest_result(res, A, b, rtol=rtol)


@settings(deadline=None, max_examples=60)
@given(
    n=st.integers(2, 20),
    n_neg=st.integers(1, 20),
    seed=st.integers(0, 2**32 - 1),
)
def test_property_indefinite_reports_nonpositive_curvature(n, n_neg, seed):
    """If CG ran to completion with p_j^T A p_j > 0 for an A-conjugate basis, A would be
    positive definite on the Krylov space; for generic b that space is R^n, so an
    indefinite A must produce a nonpositive-curvature direction before convergence.
    """
    n_neg = min(n_neg, n)
    rng = np.random.default_rng(seed)
    eig = rng.uniform(1.0, 10.0, n)
    eig[:n_neg] *= -1
    A = spd_with_eigenvalues(eig, seed=seed)
    b = rng.standard_normal(n)
    res = cg(A, b, rtol=0.0, max_iter=10 * n)
    assert res.status is CGStatus.NONPOSITIVE_CURVATURE
    assert_honest_result(res, A, b, rtol=0.0)
    d = res.direction
    assert d is not None and d.shape == (n,)
    # The solver computed d^T fl(A d) <= 0; an independent evaluation differs by at most
    # gamma(n) ||A|| ||d||^2.
    assert d @ A @ d <= gamma(n) * np.linalg.norm(A, 2) * (d @ d)


# --- adversarial ------------------------------------------------------------------------


def test_hilbert_matrix_never_claims_false_convergence():
    """Hilbert(10) has kappa ~ 1.6e13: the solver may or may not reach the tolerance,
    but its status and residual must be truthful, and a converged x obeys the bound."""
    n = 10
    i = np.arange(n)
    H = 1.0 / (i[:, None] + i[None, :] + 1)
    x_star = np.ones(n)
    b = H @ x_star
    rtol = 1e-12
    res = cg(H, b, rtol=rtol, max_iter=1000)
    assert res.status in (CGStatus.CONVERGED, CGStatus.MAX_ITER)
    assert_honest_result(res, H, b, rtol=rtol)
    if res.status is CGStatus.CONVERGED:
        assert np.linalg.norm(res.x - x_star) <= forward_error_bound(
            H, res.x, x_star, b, res.residual_norm
        )


def test_reported_residual_is_true_residual_after_drift():
    """Run past convergence with rtol = 0: the recursive residual keeps shrinking
    geometrically while the true residual stagnates at the attainable accuracy, about
    n eps ||A|| ||x||. The reported residual must be the true one."""
    n = 30
    A = spd_with_condition(n, 100.0, seed=3)
    b = np.random.default_rng(0).standard_normal(n)
    res = cg(A, b, rtol=0.0, max_iter=100)
    assert res.status is CGStatus.MAX_ITER
    assert res.residual_history[-1] < 1e-10 * res.residual_norm  # the drift is real
    assert_honest_result(res, A, b, rtol=0.0)


def test_residual_replacement_recovers_from_drift():
    """Make the recursive residual drift deterministically: the operator is wrong by a
    relative 1e-6 on its first application only, so r_k - (b - A x_k) stays at about
    1e-6 ||b|| while r_k itself goes to zero. The solver must notice at the convergence
    check, continue from the true residual, and converge on the true residual."""
    n = 20
    A = spd_with_condition(n, 10.0, seed=27)
    b = np.random.default_rng(28).standard_normal(n)
    delta = 1e-6 * np.random.default_rng(29).standard_normal(n)
    calls = []

    def first_call_wrong(v):
        calls.append(1)
        out = A @ v
        return out + delta * np.linalg.norm(out) if len(calls) == 1 else out

    rtol = 1e-12
    res = cg(first_call_wrong, b, rtol=rtol)
    assert res.status is CGStatus.CONVERGED
    assert_honest_result(res, A, b, rtol=rtol)
    true_residual_checks = len(calls) - res.iterations
    assert true_residual_checks >= 2  # at least one check failed and was recovered from


def test_overflowing_step_reports_status_and_keeps_last_iterate():
    # alpha = r^T r / p^T A p = 1e20 / 1e-280 = 1e300, so alpha p = 1e310 overflows;
    # the true solution 1e310 is not representable.
    res = cg(np.array([[1e-300]]), np.array([1e10]), rtol=0.0)
    assert res.status is CGStatus.NON_FINITE
    assert res.iterations == 0
    np.testing.assert_array_equal(res.x, [0.0])
    assert res.residual_norm == 1e10


def test_indefinite_reports_curvature_at_first_step():
    A = np.diag([1.0, -1.0])
    res = cg(A, np.array([0.0, 1.0]))
    assert res.status is CGStatus.NONPOSITIVE_CURVATURE
    assert res.iterations == 0
    np.testing.assert_array_equal(res.x, [0.0, 0.0])
    np.testing.assert_array_equal(res.direction, [0.0, 1.0])
    assert res.residual_norm == 1.0


@pytest.mark.parametrize("A", [-np.eye(3), np.zeros((3, 3))])
def test_negative_definite_and_zero_matrix_report_curvature(A):
    res = cg(A, np.ones(3))
    assert res.status is CGStatus.NONPOSITIVE_CURVATURE
    assert res.iterations == 0
    np.testing.assert_array_equal(res.direction, np.ones(3))


def test_singular_inconsistent_reports_curvature():
    # Hand-computed: p0 = (1, 1), alpha = 2, x1 = (2, 2), r1 = (-1, 1), p1 = (0, 2),
    # p1^T A p1 = 0, all exact in floating point.
    A = np.diag([1.0, 0.0])
    res = cg(A, np.array([1.0, 1.0]))
    assert res.status is CGStatus.NONPOSITIVE_CURVATURE
    assert res.iterations == 1
    np.testing.assert_array_equal(res.x, [2.0, 2.0])
    np.testing.assert_array_equal(res.direction, [0.0, 2.0])


def test_singular_consistent_system_converges():
    """b in range(A): CG stays in range(A), where A is positive definite."""
    A = np.diag([2.0, 0.0])
    res = cg(A, np.array([1.0, 0.0]))
    assert res.status is CGStatus.CONVERGED
    np.testing.assert_array_equal(res.x, [0.5, 0.0])


def test_nearly_singular_spd_stays_honest():
    n = 20
    A = spd_with_eigenvalues(np.r_[1e-14, np.linspace(1.0, 2.0, n - 1)], seed=15)
    b = np.random.default_rng(16).standard_normal(n)
    rtol = 1e-10
    res = cg(A, b, rtol=rtol, max_iter=100 * n)
    assert res.status in (
        CGStatus.CONVERGED,
        CGStatus.MAX_ITER,
        CGStatus.NONPOSITIVE_CURVATURE,
    )
    assert_honest_result(res, A, b, rtol=rtol)


def test_zero_rhs_returns_zero_immediately():
    A = spd_with_condition(4, 10.0)
    res = cg(A, np.zeros(4))
    assert res.status is CGStatus.CONVERGED
    assert res.iterations == 0
    np.testing.assert_array_equal(res.x, np.zeros(4))
    assert res.residual_norm == 0.0


def test_empty_system():
    res = cg(np.zeros((0, 0)), np.zeros(0))
    assert res.status is CGStatus.CONVERGED
    assert res.iterations == 0
    assert res.x.shape == (0,)
    assert res.residual_norm == 0.0


def test_empty_system_with_callable_operator():
    def never(v):
        raise AssertionError("operator must not be applied")

    res = cg(never, np.zeros(0))
    assert res.status is CGStatus.CONVERGED
    assert res.x.shape == (0,)


def test_one_by_one():
    res = cg(np.array([[4.0]]), np.array([2.0]))
    assert res.status is CGStatus.CONVERGED
    assert res.iterations == 1
    assert res.x[0] == 0.5


def test_one_by_one_negative():
    res = cg(np.array([[-4.0]]), np.array([2.0]))
    assert res.status is CGStatus.NONPOSITIVE_CURVATURE


def test_integer_input():
    # 2 distinct eigenvalues, so at most 2 iterations; exact solution (1/11, 7/11).
    res = cg(np.array([[4, 1], [1, 3]]), np.array([1, 2]), x0=np.array([0, 0]))
    assert res.status is CGStatus.CONVERGED
    assert res.iterations <= 2
    assert res.x.dtype == np.float64
    x_star = np.array([1 / 11, 7 / 11])
    A = np.array([[4.0, 1.0], [1.0, 3.0]])
    b = np.array([1.0, 2.0])
    assert np.linalg.norm(res.x - x_star) <= forward_error_bound(
        A, res.x, x_star, b, res.residual_norm
    )


def test_float32_input_is_solved_in_float64():
    A = spd_with_condition(6, 100.0).astype(np.float32)
    b = np.ones(6, dtype=np.float32)
    res = cg(A, b)
    assert res.x.dtype == np.float64
    A64, b64 = A.astype(np.float64), b.astype(np.float64)
    assert_honest_result(res, A64, b64, rtol=1e-10)


def test_noncontiguous_and_transposed_views():
    big = spd_with_condition(40, 1e3, seed=17)
    A = big[::2, ::2]  # a principal submatrix of an SPD matrix is SPD
    assert not A.flags.c_contiguous
    b = np.random.default_rng(18).standard_normal(60)[::3]
    assert not b.flags.c_contiguous
    rtol = 1e-10
    for view in (A, A.T, np.asfortranarray(A)):
        res = cg(view, b, rtol=rtol)
        assert res.status is CGStatus.CONVERGED
        assert_honest_result(res, np.ascontiguousarray(A), np.ascontiguousarray(b), rtol=rtol)
    ref = cg(np.ascontiguousarray(A), np.ascontiguousarray(b), rtol=rtol)
    res = cg(A, b, rtol=rtol)
    assert res.iterations == ref.iterations


def test_inputs_are_not_mutated():
    n = 12
    A = spd_with_condition(n, 1e2, seed=19)
    M = np.diag(1 / np.diag(A))
    rng = np.random.default_rng(20)
    b, x0 = rng.standard_normal(n), rng.standard_normal(n)
    copies = [a.copy() for a in (A, M, b, x0)]
    for a in (A, M, b, x0):
        a.setflags(write=False)  # any in-place write raises
    res = cg(A, b, x0=x0, preconditioner=M)
    for a, c in zip((A, M, b, x0), copies):
        np.testing.assert_array_equal(a, c)
    assert not np.shares_memory(res.x, x0)
    assert not np.shares_memory(res.x, b)
    res.x[0] = 1.0  # the result owns its array


def test_callable_receives_copies():
    """A callable that overwrites its argument cannot corrupt the iteration."""
    n = 10
    A = spd_with_condition(n, 1e2, seed=21)
    b = np.random.default_rng(22).standard_normal(n)

    def vandal(v):
        out = A @ v
        v[:] = np.nan
        return out

    res = cg(vandal, b)
    ref = cg(A, b)
    np.testing.assert_array_equal(res.x, ref.x)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_dense_input_raises(bad):
    A = np.eye(3)
    b = np.ones(3)
    A_bad = A.copy()
    A_bad[1, 1] = bad
    b_bad = b.copy()
    b_bad[0] = bad
    with pytest.raises(ValueError, match="finite"):
        cg(A_bad, b)
    with pytest.raises(ValueError, match="finite"):
        cg(A, b_bad)
    with pytest.raises(ValueError, match="finite"):
        cg(A, b, x0=b_bad)
    with pytest.raises(ValueError, match="finite"):
        cg(A, b, preconditioner=A_bad)


def test_nonfinite_operator_output_reports_status():
    n = 5
    A = spd_with_condition(n, 10.0)
    b = np.ones(n)
    calls = []

    def breaks_late(v):
        calls.append(1)
        return A @ v if len(calls) < 3 else np.full(n, np.nan)

    res = cg(breaks_late, b, rtol=0.0)
    assert res.status is CGStatus.NON_FINITE
    assert res.iterations == 2
    assert np.all(np.isfinite(res.x))


def test_nonfinite_preconditioner_output_reports_status():
    A = spd_with_condition(4, 10.0)
    res = cg(A, np.ones(4), preconditioner=lambda r: np.full(4, np.inf))
    assert res.status is CGStatus.NON_FINITE
    assert res.iterations == 0
    np.testing.assert_array_equal(res.x, np.zeros(4))


def test_overflow_reports_status_without_warning():
    A = spd_with_condition(4, 10.0)
    b = np.full(4, 1e300)
    res = cg(A, b, rtol=0.0)
    assert res.status in (CGStatus.NON_FINITE, CGStatus.CONVERGED, CGStatus.MAX_ITER)
    assert np.all(np.isfinite(res.x))


def test_indefinite_preconditioner_reports_status():
    A = spd_with_condition(4, 10.0)
    res = cg(A, np.ones(4), preconditioner=-np.eye(4))
    assert res.status is CGStatus.PRECONDITIONER_NOT_SPD
    assert res.iterations == 0


def test_max_iter_zero():
    A = spd_with_condition(4, 10.0)
    b = np.ones(4)
    res = cg(A, b, max_iter=0)
    assert res.status is CGStatus.MAX_ITER
    assert res.iterations == 0
    assert res.residual_norm == np.linalg.norm(b)


def test_max_iter_status_reports_true_residual():
    A = spd_with_condition(30, 1e4, seed=23)
    b = np.random.default_rng(24).standard_normal(30)
    res = cg(A, b, max_iter=5)
    assert res.status is CGStatus.MAX_ITER
    assert res.iterations == 5
    assert_honest_result(res, A, b, rtol=1e-10)


def test_atol_is_absolute():
    A = spd_with_condition(10, 1e2, seed=25)
    b = 1e6 * np.random.default_rng(26).standard_normal(10)
    res = cg(A, b, rtol=0.0, atol=1e-3)
    assert res.status is CGStatus.CONVERGED
    assert res.residual_norm <= 1e-3


@pytest.mark.parametrize(
    ("kwargs", "exc"),
    [
        ({"A": np.eye(3), "b": np.ones(2)}, ValueError),
        ({"A": np.ones((2, 3)), "b": np.ones(2)}, ValueError),
        ({"A": np.eye(2), "b": np.ones((2, 1))}, ValueError),
        ({"A": np.array([[1.0, 2.0], [0.0, 1.0]]), "b": np.ones(2)}, ValueError),
        ({"A": np.eye(2), "b": np.ones(2), "x0": np.ones(3)}, ValueError),
        ({"A": np.eye(2), "b": np.ones(2), "preconditioner": np.eye(3)}, ValueError),
        ({"A": np.eye(2), "b": np.ones(2), "rtol": -1.0}, ValueError),
        ({"A": np.eye(2), "b": np.ones(2), "atol": np.nan}, ValueError),
        ({"A": np.eye(2), "b": np.ones(2), "max_iter": -1}, ValueError),
        ({"A": np.eye(2), "b": np.ones(2), "max_iter": 2.5}, ValueError),
        ({"A": np.eye(2), "b": np.ones(2), "max_iter": True}, ValueError),
        ({"A": np.eye(2) * 1j, "b": np.ones(2)}, TypeError),
        ({"A": np.eye(2), "b": np.array(["a", "b"])}, TypeError),
        ({"A": lambda v: np.ones(3), "b": np.ones(2)}, ValueError),
    ],
)
def test_invalid_input_raises(kwargs, exc):
    with pytest.raises(exc):
        cg(**kwargs)


def test_result_is_frozen():
    res = cg(np.eye(2), np.ones(2))
    with pytest.raises(AttributeError):
        res.iterations = 3  # type: ignore[misc]
    assert res.converged


# --- cost accounting (D2) -------------------------------------------------------------
# Hand-computed counts for a dense n x n system, from the per-iteration table in the
# module docstring. For k iterations that end in CONVERGED with no residual restart:
#   setup:            norm(b), mul(rtol, ||b||), dot(r, z)           2n + 1,      1 sqrt
#   iterations 1..k-1: matvec, 2 dot, 3 axpy, norm, 2 div            n^2 + 6n + 2, 1 sqrt
#   iteration k:      matvec, dot, 2 axpy, norm, div (alpha)         n^2 + 4n + 1, 1 sqrt
#   true residual:    matvec, norm                                   n^2 + n,     1 sqrt


def converged_counts(n, k, *, preconditioned=False, x0=False):
    """Expected (long_ops, calls, sqrts) per op type for a clean CONVERGED run."""
    calls = {
        "matvec": k + 1,
        "dot": 2 * k,
        "axpy": 3 * k - 1,
        "norm": k + 2,
        "mul": 1,
        "div": 2 * k - 1,
    }
    if preconditioned:
        calls["matvec"] += k  # once in setup, once in each of iterations 1..k-1
    if x0:
        calls["matvec"] += 1
        calls["norm"] += 1
    per_call = {"matvec": n * n, "mul": 1, "div": 1}
    long_ops = {op: c * per_call.get(op, n) for op, c in calls.items()}
    return long_ops, calls, {"norm": calls["norm"]}


def assert_ledger(ledger, long_ops, calls, sqrts):
    assert dict(ledger.long_ops) == long_ops
    assert dict(ledger.calls) == calls
    assert dict(ledger.sqrts) == sqrts
    assert ledger.total == sum(long_ops.values())


def three_eigenvalue_system(n=12):
    # Three distinct, well-separated eigenvalues: CG terminates in exactly 3
    # iterations and the recursive residual stays close to the true one.
    A = spd_with_eigenvalues(np.repeat([1.0, 2.0, 4.0], n // 3), seed=3)
    b = np.random.default_rng(4).standard_normal(n)
    return A, b


def test_cost_of_converged_dense_run():
    n = 12
    A, b = three_eigenvalue_system(n)
    with ops.Ledger() as ledger:
        res = cg(A, b)
    assert res.status is CGStatus.CONVERGED
    assert res.iterations == 3
    assert_ledger(ledger, *converged_counts(n, 3))
    # (2n + 1) + 2 (n^2 + 6n + 2) + (n^2 + 4n + 1) + (n^2 + n): setup, two full
    # iterations, the last iteration and the true-residual check.
    assert ledger.total == 4 * n * n + 19 * n + 6


def test_cost_with_dense_preconditioner_and_x0():
    n = 12
    A, b = three_eigenvalue_system(n)
    M_inv = np.diag(1.0 / np.diag(A))
    with ops.Ledger() as ledger:
        res = cg(A, b, x0=np.ones(n), preconditioner=M_inv)
    assert res.status is CGStatus.CONVERGED
    k = res.iterations
    assert len(ledger.calls) == 6  # only matvec, dot, axpy, norm, mul, div
    assert_ledger(ledger, *converged_counts(n, k, preconditioned=True, x0=True))


def test_cost_of_max_iter_includes_true_residual():
    n = 10
    A = spd_with_condition(n, 1e6)
    b = np.ones(n)
    with ops.Ledger() as ledger:
        res = cg(A, b, max_iter=2)
    assert res.status is CGStatus.MAX_ITER
    # Setup 2n + 1; two full iterations 2 (n^2 + 6n + 2); the reported residual is
    # recomputed as b - A x: n^2 + n.
    assert_ledger(
        ledger,
        {"matvec": 3 * n * n, "dot": 5 * n, "axpy": 6 * n, "norm": 4 * n, "mul": 1, "div": 4},
        {"matvec": 3, "dot": 5, "axpy": 6, "norm": 4, "mul": 1, "div": 4},
        {"norm": 4},
    )


def test_cost_of_nonpositive_curvature_stop():
    n = 5
    with ops.Ledger() as ledger:
        res = cg(-np.eye(n), np.ones(n))
    assert res.status is CGStatus.NONPOSITIVE_CURVATURE
    # Setup 2n + 1, then A p and p^T A p; alpha is never formed. r is still the true
    # residual: no recomputation.
    assert_ledger(
        ledger,
        {"matvec": n * n, "dot": 2 * n, "norm": n, "mul": 1},
        {"matvec": 1, "dot": 2, "norm": 1, "mul": 1},
        {"norm": 1},
    )


def test_true_residual_checks_and_restarts_are_counted():
    # The drift setup of test_residual_replacement_recovers_from_drift: the operator is
    # wrong on its first application only, so at least one true-residual check fails
    # and CG restarts. The operator charges itself through ops.matvec.
    n = 20
    A = spd_with_condition(n, 10.0, seed=27)
    b = np.random.default_rng(28).standard_normal(n)
    delta = 1e-6 * np.random.default_rng(29).standard_normal(n)
    applications = []

    def first_call_wrong(v):
        applications.append(1)
        out = ops.matvec(A, v)
        return out + delta * np.linalg.norm(out) if len(applications) == 1 else out

    with ops.Ledger() as ledger:
        res = cg(first_call_wrong, b, rtol=1e-12)
    assert res.status is CGStatus.CONVERGED
    k = res.iterations
    checks = len(applications) - k
    assert checks >= 2
    # Each check: A x and ||b - A x||. Each failed check restarts with one dot (r^T z)
    # in place of the rz_new dot, the beta division and the p axpy of that iteration,
    # so:
    #   matvec = k + checks          norm = 1 + k + checks
    #   dot    = 1 + k + (k - checks) + (checks - 1) = 2k
    #   axpy   = 2k + (k - checks)
    #   mul    = 1 (rtol ||b||)      div  = k + (k - checks)
    assert dict(ledger.calls) == {
        "matvec": k + checks,
        "norm": 1 + k + checks,
        "dot": 2 * k,
        "axpy": 3 * k - checks,
        "mul": 1,
        "div": 2 * k - checks,
    }
    assert ledger.total == (
        (k + checks) * n * n + (1 + k + checks + 2 * k + 3 * k - checks) * n + 1 + 2 * k - checks
    )


def test_callable_operator_owns_its_cost():
    n = 12
    A, b = three_eigenvalue_system(n)
    with ops.Ledger() as ledger:
        res = cg(lambda v: A @ v, b)
    assert res.status is CGStatus.CONVERGED
    long_ops, calls, sqrts = converged_counts(n, res.iterations)
    del long_ops["matvec"], calls["matvec"]
    assert_ledger(ledger, long_ops, calls, sqrts)

    # A callable that charges its work through ops is counted like a dense matrix.
    with ops.Ledger() as ledger:
        cg(lambda v: ops.matvec(A, v), b)
    assert_ledger(ledger, *converged_counts(n, res.iterations))


def test_cost_goes_to_the_active_child_ledger():
    A, b = three_eigenvalue_system()
    with ops.Ledger() as root:
        with root.child("inner") as inner:
            cg(A, b)
    assert inner.total > 0
    assert root.total == inner.total
