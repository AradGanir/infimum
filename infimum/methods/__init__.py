"""Optimization methods sharing one set of contracts (see :mod:`infimum.methods._base`)."""

from infimum.methods._base import REGISTRY, Hyperparameter, Method, MethodInfo, register

__all__ = ["REGISTRY", "Hyperparameter", "Method", "MethodInfo", "register"]
