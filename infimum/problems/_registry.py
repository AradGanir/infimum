"""Problem registry: look problems up by id, and serialize them to plain dicts.

Problems are registered by **family**, a stable id prefix, with
:func:`register_problem`. A family is a :class:`~infimum.core.Problem`
subclass whose constructor parameters (keyword-compatible, annotated
``int``, ``float`` or ``str``) are its only configuration, each stored on
the instance under the same name.

Id scheme (D9):

* A family without parameters has one problem, whose id is the family
  name, e.g. ``"mgh/rosenbrock"``.
* A parameterized family appends its parameters in constructor order,
  ``name`` immediately followed by the value, joined by ``-``:
  ``"quadratic/n100-kappa1000-seed0"`` is ``ConvexQuadratic(n=100,
  kappa=1000.0, seed=0)``. Ints print as ints, floats with ``:g``.

:func:`get_problem` parses an id and checks that the problem it builds has
exactly that id, so an id that does not round-trip (a float that ``:g``
shortens) is refused rather than silently mapped to a nearby problem. The
dict form (:func:`problem_to_dict`) stores parameters exactly and always
round-trips.
"""

from __future__ import annotations

import inspect
import re
from typing import Any, Callable, TypeVar

import numpy as np

from infimum.core import Problem

__all__ = [
    "PROBLEM_REGISTRY",
    "format_problem_id",
    "get_problem",
    "parse_problem_id",
    "problem_from_dict",
    "problem_params",
    "problem_to_dict",
    "register_problem",
]

#: Registered problem classes by family name.
PROBLEM_REGISTRY: dict[str, type[Problem]] = {}

_FAMILY = re.compile(r"^[a-z0-9][a-z0-9_.-]*(/[a-z0-9][a-z0-9_.-]*)*$")
_PARAM = re.compile(r"^[a-z][a-z0-9_]*$")
# Annotations are strings under ``from __future__ import annotations``.
_TYPES: dict[Any, type] = {int: int, float: float, str: str, "int": int, "float": float, "str": str}

P = TypeVar("P", bound=type)


def register_problem(family: str) -> Callable[[P], P]:
    """Class decorator registering a problem class under ``family``.

    Raises:
        TypeError: If the class is not a Problem subclass, or a constructor
            parameter is positional-only, variadic, or not annotated
            ``int``, ``float`` or ``str``.
        ValueError: If ``family`` is malformed or already taken by another class.
    """
    if not isinstance(family, str) or not _FAMILY.match(family):
        raise ValueError(f"malformed problem family {family!r}")

    def decorate(cls: P) -> P:
        if not (isinstance(cls, type) and issubclass(cls, Problem)):
            raise TypeError(f"{cls!r} is not a Problem subclass")
        _signature(cls)  # validates the parameters
        if family in PROBLEM_REGISTRY and PROBLEM_REGISTRY[family] is not cls:
            raise ValueError(f"problem family {family!r} is already registered")
        PROBLEM_REGISTRY[family] = cls
        cls._family = family  # type: ignore[attr-defined]
        return cls

    return decorate


def _signature(cls: type) -> list[tuple[str, type, Any]]:
    """``(name, type, default)`` of each constructor parameter, in order."""
    out = []
    for p in list(inspect.signature(cls.__init__).parameters.values())[1:]:
        if p.kind not in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
            raise TypeError(f"{cls.__name__}: parameter {p.name!r} must be keyword-compatible")
        if not _PARAM.match(p.name):
            raise TypeError(f"{cls.__name__}: parameter name {p.name!r} is not allowed")
        kind = _TYPES.get(p.annotation)
        if kind is None:
            raise TypeError(f"{cls.__name__}: parameter {p.name!r} must be int, float or str")
        out.append((p.name, kind, p.default))
    return out


def _family_of(problem: Problem) -> str:
    family = getattr(type(problem), "_family", None)
    if family is None or PROBLEM_REGISTRY.get(family) is not type(problem):
        raise ValueError(f"{type(problem).__name__} is not a registered problem")
    return family


def problem_params(problem: Problem) -> dict[str, int | float | str]:
    """The constructor parameters of a registered problem, read from the instance.

    Raises:
        ValueError: If the problem's class is not registered.
        TypeError: If an attribute is missing or has the wrong type.
    """
    family = _family_of(problem)
    params: dict[str, int | float | str] = {}
    for name, kind, _ in _signature(PROBLEM_REGISTRY[family]):
        if not hasattr(problem, name):
            raise TypeError(f"{type(problem).__name__} does not store parameter {name!r}")
        params[name] = _coerce(getattr(problem, name), kind, name)
    return params


def _coerce(value: object, kind: type, name: str) -> int | float | str:
    if kind is int:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"parameter {name!r} must be an int, got {value!r}")
        return int(value)
    if kind is float:
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise TypeError(f"parameter {name!r} must be a number, got {value!r}")
        return float(value)
    if not isinstance(value, str):
        raise TypeError(f"parameter {name!r} must be a str, got {value!r}")
    return value


def format_problem_id(family: str, params: dict[str, Any]) -> str:
    """The id of the problem of ``family`` with ``params`` (see the module docstring)."""
    if family not in PROBLEM_REGISTRY:
        raise KeyError(f"unknown problem family {family!r}")
    sig = _signature(PROBLEM_REGISTRY[family])
    if not sig:
        return family
    parts = []
    for name, kind, _ in sig:
        value = _coerce(params[name], kind, name)
        parts.append(f"{name}{value:g}" if kind is float else f"{name}{value}")
    return f"{family}/{'-'.join(parts)}"


def parse_problem_id(problem_id: str) -> tuple[str, dict[str, int | float | str]]:
    """Split an id into its family and parameters (not checked by construction).

    Raises:
        KeyError: If no registered family matches.
        ValueError: If the parameter part does not parse.
    """
    if problem_id in PROBLEM_REGISTRY and not _signature(PROBLEM_REGISTRY[problem_id]):
        return problem_id, {}
    family, _, rest = problem_id.rpartition("/")
    cls = PROBLEM_REGISTRY.get(family)
    if cls is None or not rest:
        raise KeyError(f"no registered problem family matches {problem_id!r}")
    sig = _signature(cls)
    if not sig:
        raise ValueError(f"{family!r} takes no parameters, got {problem_id!r}")
    pattern = "-".join(f"{re.escape(name)}(.+?)" for name, _, _ in sig)
    match = re.fullmatch(pattern, rest)
    if match is None:
        names = ", ".join(name for name, _, _ in sig)
        raise ValueError(f"{problem_id!r}: expected parameters {names} after {family}/")
    params: dict[str, int | float | str] = {}
    for (name, kind, _), text in zip(sig, match.groups()):
        try:
            params[name] = kind(text)
        except ValueError:
            raise ValueError(f"{problem_id!r}: {name}={text!r} is not a {kind.__name__}") from None
    return family, params


def get_problem(problem_id: str) -> Problem:
    """Build the registered problem with id ``problem_id``.

    Raises:
        KeyError: If no registered family matches.
        ValueError: If the id does not parse, or the problem built from it
            has a different id (the id does not round-trip).
    """
    family, params = parse_problem_id(problem_id)
    problem = PROBLEM_REGISTRY[family](**params)
    if problem.id != problem_id:
        raise ValueError(f"{problem_id!r} builds a problem with id {problem.id!r}")
    return problem


def problem_to_dict(problem: Problem) -> dict[str, Any]:
    """Plain-dict config of a registered problem: ``{"type": family, **params}``."""
    return {"type": _family_of(problem), **problem_params(problem)}


def problem_from_dict(data: dict[str, Any]) -> Problem:
    """Inverse of :func:`problem_to_dict`. Missing parameters take their defaults.

    Raises:
        KeyError: If ``type`` is missing or not a registered family.
        TypeError: If a parameter is unknown, missing without default, or mistyped.
    """
    data = dict(data)
    family = data.pop("type")
    cls = PROBLEM_REGISTRY.get(family)
    if cls is None:
        raise KeyError(f"unknown problem family {family!r}")
    sig = {name: kind for name, kind, _ in _signature(cls)}
    unknown = sorted(set(data) - set(sig))
    if unknown:
        raise TypeError(f"{family}: unknown parameters {unknown}")
    return cls(**{k: _coerce(v, sig[k], k) for k, v in data.items()})
