"""Small problems and methods for testing the core contracts."""

from __future__ import annotations

import numpy as np

from infimum import ops
from infimum.core import Capability, Problem, Status


class Sphere(Problem):
    """f(x) = ½‖x‖², with costs that are easy to check by hand."""

    def __init__(self, n=3, *, hessian=True, x0=None):
        caps = Capability.VALUE | Capability.GRADIENT
        if hessian:
            caps |= Capability.HESSIAN
        super().__init__(
            id=f"toy/sphere-{n}",
            n=n,
            x0=np.arange(1.0, n + 1) if x0 is None else x0,
            capabilities=caps,
            x_star=np.zeros(n),
            f_star=0.0,
            tags=("convex",),
        )
        self.seen = []

    def value(self, x):
        self.seen.append(x)
        return 0.5 * float(x @ x)

    def grad(self, x):
        self.seen.append(x)
        return x.copy()

    def hess(self, x):
        return np.eye(self.n)

    def value_cost(self):
        return self.n + 1

    def grad_cost(self):
        return 0

    def hess_cost(self):
        return 0


class Broken(Sphere):
    """Returns whatever ``out`` is set to from every oracle."""

    def __init__(self, out, n=3):
        super().__init__(n)
        self.out = out

    def value(self, x):
        return self.out

    def grad(self, x):
        return self.out


class FixedStep:
    """x ← x − ½∇f(x) until the context says stop; logs the standard columns."""

    display_name = "fixed step"

    def run(self, oracle, x0, ctx):
        x = x0
        f, g = oracle.value(x), oracle.grad(x)
        gn = float(ops.norm(g))
        ctx.log(k=0, f=f, grad_norm=gn, x=x, noise=float(ctx.rng.standard_normal()))
        k = 0
        while (status := ctx.should_stop(k=k, f=f, grad_norm=gn)) is None:
            x = ops.axpy(-0.5, g, x)
            f, g = oracle.value(x), oracle.grad(x)
            gn = float(ops.norm(g))
            k += 1
            ctx.log(
                k=k,
                f=f,
                grad_norm=gn,
                step_norm=0.5 * gn,
                alpha=0.5,
                x=x,
                noise=float(ctx.rng.standard_normal()),
            )
        return ctx.finish(x=x, f=f, status=status)


class InPlace:
    """Misbehaving method that overwrites x0 and the gradient it receives."""

    def run(self, oracle, x0, ctx):
        g = oracle.grad(x0)
        g[:] = 99.0
        x0[:] = 7.0
        f = oracle.value(x0)
        ctx.log(k=0, f=f, x=x0)
        return ctx.finish(x=x0, f=f, status=Status.MAX_ITER)
