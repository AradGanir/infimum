"""Taylor tests: the remainder of a first-order model must shrink like h²."""

from __future__ import annotations

import numpy as np

H = np.logspace(-1, -4, 7)


def remainder_slope(remainder, h=H) -> float:
    """Least-squares slope of log r(h) against log h."""
    r = np.array([remainder(t) for t in h])
    return float(np.polyfit(np.log(h), np.log(r), 1)[0])


def gradient_slope(f, grad, x, d, h=H) -> float:
    """Slope of |f(x + h d) − f(x) − h ∇f(x)ᵀd|; 2 if ``grad`` is right, 1 if not."""
    fx, gd = f(x), grad(x) @ d
    return remainder_slope(lambda t: abs(f(x + t * d) - fx - t * gd), h)


def hessian_slope(grad, hess, x, d, h=H) -> float:
    """Slope of ‖∇f(x + h d) − ∇f(x) − h ∇²f(x) d‖; 2 if ``hess`` is right."""
    gx, hd = grad(x), hess(x) @ d
    return remainder_slope(lambda t: np.linalg.norm(grad(x + t * d) - gx - t * hd), h)
