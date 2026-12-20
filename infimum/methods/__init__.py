"""Optimization methods sharing one set of contracts (see :mod:`infimum.methods._base`)."""

from infimum.methods._base import REGISTRY, Hyperparameter, Method, MethodInfo, register
from infimum.methods.derivativefree.compass import CompassSearch
from infimum.methods.derivativefree.nelder_mead import NelderMead
from infimum.methods.firstorder.gradient_descent import GradientDescent
from infimum.methods.linesearch import LineSearchDescent

__all__ = [
    "REGISTRY",
    "CompassSearch",
    "GradientDescent",
    "Hyperparameter",
    "LineSearchDescent",
    "Method",
    "MethodInfo",
    "NelderMead",
    "register",
]
