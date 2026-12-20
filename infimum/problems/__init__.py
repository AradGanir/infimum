"""Benchmark problems. Each is a :class:`infimum.core.Problem` subclass.

Problems are registered by family (see :mod:`infimum.problems._registry`) and
can be built from their id with :func:`get_problem`.
"""

from infimum.problems._registry import (
    PROBLEM_REGISTRY,
    format_problem_id,
    get_problem,
    parse_problem_id,
    problem_from_dict,
    problem_params,
    problem_to_dict,
    register_problem,
)
from infimum.problems.analytic import ConvexQuadratic, Rosenbrock

__all__ = [
    "PROBLEM_REGISTRY",
    "ConvexQuadratic",
    "Rosenbrock",
    "format_problem_id",
    "get_problem",
    "parse_problem_id",
    "problem_from_dict",
    "problem_params",
    "problem_to_dict",
    "register_problem",
]
