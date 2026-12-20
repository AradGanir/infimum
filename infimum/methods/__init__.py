"""Optimization methods sharing one set of contracts (see :mod:`infimum.methods._base`)."""

from infimum.methods._base import REGISTRY, Hyperparameter, Method, MethodInfo, register
from infimum.methods._config import config_from_dict, config_to_dict, method_from_dict
from infimum.methods.firstorder.gradient_descent import GradientDescent
from infimum.methods.linesearch import LineSearchDescent

__all__ = [
    "REGISTRY",
    "GradientDescent",
    "Hyperparameter",
    "LineSearchDescent",
    "Method",
    "MethodInfo",
    "config_from_dict",
    "config_to_dict",
    "method_from_dict",
    "register",
]
