"""Iterative linear solvers. Dense linear algebra comes from numpy via ``infimum.ops`` (D6)."""

from infimum.linalg.cg import CGResult, CGStatus, cg

__all__ = ["CGResult", "CGStatus", "cg"]
