"""Strongly convex quadratics with a prescribed condition number."""

from __future__ import annotations

import math

import numpy as np

from infimum.core import Capability, Problem

__all__ = ["ConvexQuadratic"]


class ConvexQuadratic(Problem):
    """``f(x) = ½ xᵀAx − bᵀx`` with ``A`` SPD and ``cond₂(A) = kappa``.

    Construction, deterministic for ``seed``: ``Q`` orthogonal from the QR
    factorization of a Gaussian matrix, eigenvalues spaced geometrically
    ``λᵢ = kappa^(i/(n−1))``, ``i = 0..n−1`` (so ``λ₁ = 1``, ``λₙ = kappa``),
    ``A = Q diag(λ) Qᵀ`` (symmetrized). A Gaussian minimizer ``x*`` is
    drawn and ``b = A x*``, so ``x*`` is known by construction: it is the
    exact minimizer up to the rounding of ``b`` (relative error of order
    ``kappa·ε``). ``f* = f(x*)`` is evaluated with the same formula as
    :meth:`value`. Start: ``x0 = 0``.

    Declared costs (long operations): value ``n² + 2n + 1`` (one matvec,
    two dots, one halving), gradient ``n²`` (one matvec), Hessian 0 (the
    stored matrix is returned), Hessian–vector product ``n²`` (one matvec
    with the stored ``A``).

    Args:
        n: Dimension (``n ≥ 2`` unless ``kappa == 1``).
        kappa: Condition number of ``A``, ``≥ 1``.
        seed: Seed of the generator.

    Attributes:
        A, b: The data, read-only.
        eigenvalues: ``λ`` in increasing order.
    """

    def __init__(self, n: int, kappa: float, seed: int = 0) -> None:
        if not (math.isfinite(kappa) and kappa >= 1):
            raise ValueError(f"kappa must be finite and >= 1, got {kappa!r}")
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError(f"n must be a positive int, got {n!r}")
        if n == 1 and kappa != 1:
            raise ValueError("n = 1 allows only kappa = 1")
        rng = np.random.default_rng(seed)
        q, r = np.linalg.qr(rng.standard_normal((n, n)))
        q = q * np.sign(np.diag(r))  # unique Q: Haar-distributed
        lam = np.ones(1) if n == 1 else float(kappa) ** np.linspace(0.0, 1.0, n)
        a = (q * lam) @ q.T
        a = 0.5 * (a + a.T)
        x_star = rng.standard_normal(n)
        b = a @ x_star
        a.flags.writeable = False
        b.flags.writeable = False
        lam.flags.writeable = False
        self.A, self.b, self.eigenvalues = a, b, lam
        super().__init__(
            id=f"quadratic/n{n}-kappa{kappa:g}-seed{seed}",
            n=int(n),
            x0=np.zeros(n),
            x_star=x_star,
            f_star=self.value(x_star),
            capabilities=Capability.VALUE | Capability.GRADIENT | Capability.HESSIAN,
            tags=("convex", "quadratic", "synthetic", "n-scalable"),
        )

    def value(self, x: np.ndarray) -> float:
        return float(0.5 * (x @ (self.A @ x)) - self.b @ x)

    def grad(self, x: np.ndarray) -> np.ndarray:
        return self.A @ x - self.b

    def hess(self, x: np.ndarray) -> np.ndarray:
        return self.A

    def hvp(self, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        return self.A @ v

    def value_cost(self) -> int:
        return self.n * self.n + 2 * self.n + 1

    def grad_cost(self) -> int:
        return self.n * self.n

    def hess_cost(self) -> int:
        return 0

    def hvp_cost(self) -> int:
        return self.n * self.n
