"""Capabilities: which oracles a problem provides and which a method needs."""

from __future__ import annotations

from enum import Flag, auto

__all__ = ["Capability"]


class Capability(Flag):
    """Oracle kinds a problem can provide, combined with ``|``.

    A method declares the capabilities it requires; the runner refuses a
    problem that lacks any of them.

    Members:
        VALUE: Objective value ``f(x)``.
        GRADIENT: Gradient ``∇f(x)``.
        HESSIAN: Dense Hessian ``∇²f(x)``.
        HVP: Hessian–vector product ``∇²f(x) v``, without forming the
            Hessian if the problem can. Every problem with ``HESSIAN``
            also provides it (see :class:`~infimum.core.problem.Problem`).
    """

    NONE = 0
    VALUE = auto()
    GRADIENT = auto()
    HESSIAN = auto()
    HVP = auto()
