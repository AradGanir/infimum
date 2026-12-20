import numpy as np
import pytest

from infimum.core import Capability
from infimum.problems import ConvexQuadratic, Rosenbrock

from ..taylor import gradient_slope, hessian_slope, remainder_slope

EPS = np.finfo(float).eps
PROBLEMS = [Rosenbrock(), ConvexQuadratic(5, 10.0, seed=1), ConvexQuadratic(8, 1e3, seed=2)]


def points(problem, rng, count=3):
    """The start, the minimizer and random points near the start."""
    yield problem.x0
    yield problem.x_star
    for _ in range(count):
        yield problem.x0 + rng.standard_normal(problem.n)


@pytest.mark.parametrize("problem", PROBLEMS, ids=lambda p: p.id)
def test_gradient_passes_taylor_test(problem):
    rng = np.random.default_rng(0)
    for x in points(problem, rng):
        d = rng.standard_normal(problem.n)
        assert gradient_slope(problem.value, problem.grad, x, d) == pytest.approx(2.0, abs=0.1)


def test_rosenbrock_hessian_passes_taylor_test():
    p = Rosenbrock()
    rng = np.random.default_rng(1)
    for x in points(p, rng):
        d = rng.standard_normal(2)
        assert hessian_slope(p.grad, p.hess, x, d) == pytest.approx(2.0, abs=0.1)


@pytest.mark.parametrize("problem", PROBLEMS[1:], ids=lambda p: p.id)
def test_quadratic_hessian_is_exact(problem):
    # ∇f is affine, so the Taylor remainder is rounding only.
    rng = np.random.default_rng(2)
    x, d = rng.standard_normal(problem.n), rng.standard_normal(problem.n)
    for h in (1e-1, 1.0, 10.0):
        r = problem.grad(x + h * d) - problem.grad(x) - h * problem.hess(x) @ d
        scale = np.linalg.norm(problem.A, 2) * (np.linalg.norm(x) + h * np.linalg.norm(d))
        scale += np.linalg.norm(problem.b)
        assert np.linalg.norm(r) <= 10 * problem.n * EPS * scale


@pytest.mark.parametrize("problem", PROBLEMS, ids=lambda p: p.id)
def test_hessian_is_symmetric(problem):
    h = problem.hess(problem.x0 + 0.3)
    np.testing.assert_array_equal(h, h.T)


def test_rosenbrock_matches_mgh():
    p = Rosenbrock()
    assert p.id == "mgh/rosenbrock" and p.n == 2 and p.reference == "more1981"
    np.testing.assert_array_equal(p.x0, [-1.2, 1.0])
    np.testing.assert_array_equal(p.x_star, [1.0, 1.0])
    assert p.f_star == 0.0
    assert p.value(p.x_star) == 0.0
    np.testing.assert_array_equal(p.grad(p.x_star), [0.0, 0.0])
    # more1981: f(x0) = 24.2.
    assert p.value(p.x0) == pytest.approx(24.2, rel=4 * EPS)
    assert p.capabilities == (
        Capability.VALUE | Capability.GRADIENT | Capability.HESSIAN | Capability.HVP
    )


@pytest.mark.parametrize("n, kappa", [(2, 1.0), (10, 10.0), (30, 1e3), (20, 1e6), (1, 1.0)])
def test_quadratic_has_the_requested_condition_number(n, kappa):
    q = ConvexQuadratic(n, kappa, seed=3)
    lam = np.linalg.eigvalsh(q.A)
    assert lam[0] == pytest.approx(1.0, rel=10 * n * kappa * EPS)
    assert lam[-1] == pytest.approx(kappa, rel=10 * n * EPS)
    np.testing.assert_array_equal(q.A, q.A.T)


@pytest.mark.parametrize("kappa", [10.0, 1e3, 1e6])
def test_quadratic_solution_is_exact_up_to_conditioning(kappa):
    q = ConvexQuadratic(20, kappa, seed=4)
    # x* against an independent solve: forward error of order κ·ε.
    x_ref = np.linalg.solve(q.A, q.b)
    err = np.linalg.norm(q.x_star - x_ref) / np.linalg.norm(x_ref)
    assert err <= 100 * kappa * EPS
    assert q.f_star == q.value(q.x_star)
    assert q.f_star == pytest.approx(-0.5 * q.b @ x_ref, rel=100 * kappa * EPS)
    g = q.grad(q.x_star)
    assert np.linalg.norm(g) <= 100 * 20 * EPS * kappa * np.linalg.norm(q.x_star)


def test_quadratic_is_deterministic_for_a_seed():
    a, b, c = ConvexQuadratic(6, 50.0, 7), ConvexQuadratic(6, 50.0, 7), ConvexQuadratic(6, 50.0, 8)
    np.testing.assert_array_equal(a.A, b.A)
    np.testing.assert_array_equal(a.x_star, b.x_star)
    assert a.id == b.id != c.id
    assert not np.array_equal(a.A, c.A)


def test_quadratic_data_is_read_only():
    q = ConvexQuadratic(3, 2.0)
    with pytest.raises(ValueError):
        q.A[0, 0] = 1.0


@pytest.mark.parametrize("args", [(3, 0.5), (3, np.inf), (1, 2.0), (0, 1.0)])
def test_quadratic_rejects_bad_arguments(args):
    with pytest.raises(ValueError):
        ConvexQuadratic(*args)


def test_declared_costs():
    p = Rosenbrock()
    assert (p.value_cost(), p.grad_cost(), p.hess_cost()) == (4, 5, 4)
    q = ConvexQuadratic(7, 3.0)
    assert (q.value_cost(), q.grad_cost(), q.hess_cost()) == (49 + 14 + 1, 49, 0)


# -- Hessian–vector products (D12) ---------------------------------------------


def hvp_slope(problem, x, v):
    """Slope of ‖∇f(x + h v) − ∇f(x) − h ∇²f(x) v‖ with the matrix-free product."""
    gx, hv = problem.grad(x), problem.hvp(x, v)
    return remainder_slope(lambda t: np.linalg.norm(problem.grad(x + t * v) - gx - t * hv))


def test_rosenbrock_hvp_passes_taylor_test():
    p = Rosenbrock()
    rng = np.random.default_rng(5)
    for x in points(p, rng):
        assert hvp_slope(p, x, rng.standard_normal(2)) == pytest.approx(2.0, abs=0.1)


@pytest.mark.parametrize("problem", PROBLEMS[1:], ids=lambda p: p.id)
def test_quadratic_hvp_is_exact(problem):
    # ∇f is affine, so the first-order remainder is rounding only, at every h.
    rng = np.random.default_rng(5)
    x, v = rng.standard_normal(problem.n), rng.standard_normal(problem.n)
    for h in (1e-1, 1.0, 10.0):
        r = problem.grad(x + h * v) - problem.grad(x) - h * problem.hvp(x, v)
        scale = np.linalg.norm(problem.A, 2) * (np.linalg.norm(x) + h * np.linalg.norm(v))
        scale += np.linalg.norm(problem.b)
        assert np.linalg.norm(r) <= 10 * problem.n * EPS * scale


@pytest.mark.parametrize("problem", PROBLEMS, ids=lambda p: p.id)
def test_hvp_matches_the_dense_hessian(problem):
    # Same products in a different order: error ≤ c·n·ε·‖H‖‖v‖ (Higham §3.5).
    rng = np.random.default_rng(6)
    for x in points(problem, rng):
        v = rng.standard_normal(problem.n)
        h = problem.hess(x)
        err = np.linalg.norm(problem.hvp(x, v) - h @ v)
        assert err <= 2 * problem.n * EPS * np.linalg.norm(np.abs(h) @ np.abs(v))


@pytest.mark.parametrize("problem", PROBLEMS, ids=lambda p: p.id)
def test_hvp_is_linear_in_v(problem):
    rng = np.random.default_rng(7)
    x = problem.x0 + rng.standard_normal(problem.n)
    u, w = rng.standard_normal(problem.n), rng.standard_normal(problem.n)
    a, b = 0.7, -2.5
    lhs = problem.hvp(x, a * u + b * w)
    rhs = a * problem.hvp(x, u) + b * problem.hvp(x, w)
    h = np.abs(problem.hess(x))
    bound = 8 * problem.n * EPS * np.linalg.norm(h @ (abs(a) * np.abs(u) + abs(b) * np.abs(w)))
    assert np.linalg.norm(lhs - rhs) <= bound


def test_declared_hvp_costs():
    assert Rosenbrock().hvp_cost() == 8
    q = ConvexQuadratic(7, 10.0)
    assert q.hvp_cost() == 49
    assert Capability.HVP in q.capabilities
