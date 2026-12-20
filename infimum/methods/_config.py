"""Method and component configs as plain dicts (D9).

A method or component is a frozen dataclass; its dict is
``{"type": <class name>, <field>: <value>, ...}`` where a value is a bool,
int, float, str, ``None``, a list (from a tuple) or, for a nested component
or inner solver, another such dict. The result is JSON- and TOML-friendly.

Decoding only builds known classes: methods in
:data:`~infimum.methods.REGISTRY`, the generic methods in
:data:`GENERIC_METHODS` (the line-search loop) and subclasses of the
component bases in :data:`COMPONENT_BASES`. Fields with ``init=False`` (a
preset's fixed direction) are not part of the dict. A dict never names a
module to import, so configs from an untrusted source cannot load code.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from infimum.methods._base import REGISTRY, Method
from infimum.methods.components.direction import Direction
from infimum.methods.components.stepsize import StepSize
from infimum.methods.linesearch import LineSearchDescent

__all__ = [
    "COMPONENT_BASES",
    "GENERIC_METHODS",
    "config_from_dict",
    "config_to_dict",
    "known_config_types",
    "method_from_dict",
]

#: Base classes whose frozen-dataclass subclasses may appear in a config.
COMPONENT_BASES: tuple[type, ...] = (StepSize, Direction)

#: Unregistered generic methods that may appear in a config. Registered
#: presets (e.g. ``GradientDescent``) come from the registry.
GENERIC_METHODS: tuple[type[Method], ...] = (LineSearchDescent,)


def _subclasses(base: type) -> list[type]:
    out, todo = [], [base]
    while todo:
        for sub in todo.pop().__subclasses__():
            out.append(sub)
            todo.append(sub)
    return out


def known_config_types() -> dict[str, type]:
    """Classes a config may name, by class name.

    Raises:
        ValueError: If two different classes share a name.
    """
    candidates = list(REGISTRY.values()) + list(GENERIC_METHODS)
    for base in COMPONENT_BASES:
        candidates += [c for c in _subclasses(base) if dataclasses.is_dataclass(c)]
    known: dict[str, type] = {}
    for cls in candidates:
        other = known.setdefault(cls.__name__, cls)
        if other is not cls:
            raise ValueError(f"two config classes are named {cls.__name__!r}")
    return known


def config_to_dict(obj: Any) -> dict[str, Any]:
    """Plain-dict form of a method or component (see the module docstring).

    Raises:
        TypeError: If ``obj`` (or a nested value) is not serializable.
    """
    cls = type(obj)
    if known_config_types().get(cls.__name__) is not cls:
        raise TypeError(f"{cls.__name__} is not a registered method or known component")
    out: dict[str, Any] = {"type": cls.__name__}
    for field in dataclasses.fields(obj):
        if not field.init:
            continue
        if field.name == "type":
            raise TypeError(f"{cls.__name__}: a field named 'type' cannot be serialized")
        out[field.name] = _encode(getattr(obj, field.name), f"{cls.__name__}.{field.name}")
    return out


def _encode(value: Any, where: str) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    if isinstance(value, tuple):
        return [_encode(v, where) for v in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return config_to_dict(value)
    raise TypeError(f"{where}: cannot serialize {type(value).__name__}")


def config_from_dict(data: dict[str, Any]) -> Any:
    """Inverse of :func:`config_to_dict`. Omitted fields take their defaults.

    Raises:
        KeyError: If ``type`` is missing or names an unknown class.
        TypeError: If a field is unknown or a value is malformed.
    """
    if not isinstance(data, dict):
        raise TypeError(f"a config must be a dict, got {type(data).__name__}")
    data = dict(data)
    name = data.pop("type")
    cls = known_config_types().get(name)
    if cls is None:
        raise KeyError(f"unknown method or component {name!r}")
    fields = {f.name for f in dataclasses.fields(cls) if f.init}
    unknown = sorted(set(data) - fields)
    if unknown:
        raise TypeError(f"{name}: unknown fields {unknown}")
    return cls(**{k: _decode(v) for k, v in data.items()})


def _decode(value: Any) -> Any:
    if isinstance(value, dict):
        return config_from_dict(value)
    if isinstance(value, list):
        return tuple(_decode(v) for v in value)
    return value


def method_from_dict(data: dict[str, Any]) -> Method:
    """:func:`config_from_dict`, checking that the result is a :class:`Method`."""
    method = config_from_dict(data)
    if not isinstance(method, Method):
        raise TypeError(f"{data.get('type')!r} is a component, not a method")
    return method
