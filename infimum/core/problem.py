"""Problem base class: pure math plus metadata and declared oracle costs."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from infimum.core.capability import Capability

__all__ = ["Problem"]


class Problem:
    """An unconstrained minimization problem ``min f(x)``, ``x ∈ ℝⁿ``.

    A problem is pure math: it knows nothing about methods, budgets or cost
    ledgers. Methods never call it directly; the runner wraps it in an
    :class:`~infimum.core.oracle.Oracle`, which validates inputs and outputs
    and charges the costs declared here.

    Subclasses call ``super().__init__`` with the metadata and implement
    :meth:`value`, :meth:`grad` and, if they declare
    :attr:`Capability.HESSIAN`, :meth:`hess`, together with the matching
    ``*_cost`` methods.

    Hessian–vector products: a problem that declares ``HESSIAN`` provides
    ``HVP`` automatically (decision D12). The default :meth:`hvp` forms the
    dense Hessian and multiplies it by ``v``, and :meth:`hvp_cost` charges
    exactly that work: ``hess_cost() + n²`` (one Hessian evaluation plus one
    ``n × n`` matrix–vector product, D2). A problem with a cheaper product
    (``O(n)`` structure, a stored matrix, automatic differentiation)
    overrides both. A problem without a dense Hessian may still declare
    ``HVP`` and implement both methods itself. Oracle implementations should use plain numpy, not
    :mod:`infimum.ops`: their cost is the declared one, and going through
    ``ops`` would count it twice.

    Args:
        id: Stable identifier, e.g. ``"mgh/rosenbrock"``.
        n: Dimension.
        x0: Standard starting point, shape ``(n,)``.
        capabilities: Oracles this problem provides.
        x_star: A known minimizer, or ``None``.
        f_star: The known optimal value, or ``None``.
        tags: Free-form labels (``"convex"``, ``"synthetic"``, ...).
        reference: Bibtex key in ``refs.bib``, or ``None``.

    Attributes:
        x0, x_star: Read-only float64 arrays (or ``None`` for ``x_star``).
    """

    def __init__(
        self,
        *,
        id: str,
        n: int,
        x0: object,
        capabilities: Capability,
        x_star: object | None = None,
        f_star: float | None = None,
        tags: Iterable[str] = (),
        reference: str | None = None,
    ) -> None:
        if not isinstance(id, str) or not id:
            raise ValueError(f"id must be a non-empty string, got {id!r}")
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError(f"n must be a positive int, got {n!r}")
        if not isinstance(capabilities, Capability):
            raise TypeError(f"capabilities must be a Capability, got {capabilities!r}")
        if capabilities & Capability.HESSIAN:
            capabilities |= Capability.HVP
        self.id = id
        self.n = int(n)
        self.capabilities = capabilities
        self.x0 = _frozen_point(x0, self.n, "x0")
        self.x_star = None if x_star is None else _frozen_point(x_star, self.n, "x_star")
        if f_star is not None:
            f_star = float(f_star)
            if not np.isfinite(f_star):
                raise ValueError(f"f_star must be finite, got {f_star}")
        self.f_star = f_star
        self.tags = frozenset(tags)
        self.reference = reference

    # -- oracles ----------------------------------------------------------------

    def value(self, x: np.ndarray) -> float:
        """Objective value at ``x`` (a validated, read-only float64 vector)."""
        raise NotImplementedError

    def grad(self, x: np.ndarray) -> np.ndarray:
        """Gradient at ``x``, shape ``(n,)``."""
        raise NotImplementedError

    def hess(self, x: np.ndarray) -> np.ndarray:
        """Hessian at ``x``, shape ``(n, n)``. Only for :attr:`Capability.HESSIAN`."""
        raise NotImplementedError

    def hvp(self, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Hessian–vector product ``∇²f(x) v``, shape ``(n,)``.

        Default: ``hess(x) @ v``, available whenever the problem has a dense
        Hessian. Override it together with :meth:`hvp_cost` when the product
        is cheaper than forming the Hessian.
        """
        return self.hess(x) @ v

    # -- declared costs (long operations per call, D2) --------------------------

    def value_cost(self) -> int:
        """Long operations of one :meth:`value` call."""
        raise NotImplementedError

    def grad_cost(self) -> int:
        """Long operations of one :meth:`grad` call."""
        raise NotImplementedError

    def hess_cost(self) -> int:
        """Long operations of one :meth:`hess` call."""
        raise NotImplementedError

    def hvp_cost(self) -> int:
        """Long operations of one :meth:`hvp` call.

        Default, matching the default :meth:`hvp`: ``hess_cost() + n²``.
        """
        return self.hess_cost() + self.n * self.n

    def __repr__(self) -> str:
        return f"{type(self).__name__}(id={self.id!r}, n={self.n})"


def _frozen_point(value: object, n: int, name: str) -> np.ndarray:
    arr = np.array(value, dtype=np.float64)
    if arr.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    arr.flags.writeable = False
    return arr
