"""Method base class, method metadata and the method registry.

A method is a frozen dataclass whose fields are its hyperparameters (inner
solvers and components included), with ``run(oracle, x0, ctx) -> Result``.
Methods own their loop, so the code reads like the reference pseudocode.
They touch the problem only through the oracle, do all costly vector work
through :mod:`infimum.ops`, and report through the context.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, ClassVar, TypeVar

import numpy as np

from infimum.core import Capability, Context, Oracle, Result

__all__ = ["REGISTRY", "Hyperparameter", "Method", "MethodInfo", "register"]


@dataclass(frozen=True)
class Hyperparameter:
    """One hyperparameter of a method.

    Attributes:
        name: Field name on the method's dataclass.
        meaning: What it controls, in one line.
        source: Where the default comes from (e.g. ``"nocedal2006 p. 33"``).
        range: Sensible tuning range ``(low, high)``, or ``None``.
    """

    name: str
    meaning: str
    source: str = ""
    range: tuple[float, float] | None = None


@dataclass(frozen=True)
class MethodInfo:
    """Metadata of a method, used by the registry, runner and reports.

    Attributes:
        name: Display name and registry key, e.g. ``"Gradient descent"``.
        category: Category folder, e.g. ``"firstorder"``.
        requires: Capabilities the method needs from every problem.
        reference: Bibtex key in ``refs.bib``.
        hyperparameters: Description of each hyperparameter.
    """

    name: str
    category: str
    requires: Capability
    reference: str
    hyperparameters: tuple[Hyperparameter, ...] = ()


class Method:
    """Base class of all methods. Subclasses are ``@dataclass(frozen=True)``.

    Subclasses set the class attribute :attr:`info` and implement :meth:`run`.
    """

    info: ClassVar[MethodInfo]

    def run(self, oracle: Oracle, x0: np.ndarray, ctx: Context) -> Result:
        """Minimize from ``x0`` (a float64 copy the method may overwrite)."""
        raise NotImplementedError

    @property
    def required_capabilities(self) -> Capability:
        """Capabilities this configuration needs; the runner checks them.

        Defaults to ``info.requires``; methods whose components need more
        (e.g. an exact line search needing the Hessian) extend it.
        """
        return self.info.requires

    @property
    def display_name(self) -> str:
        """Name shown in results and reports."""
        return self.info.name


#: Registered method classes by ``info.name``.
REGISTRY: dict[str, type[Method]] = {}

M = TypeVar("M", bound=type)


def register(cls: M) -> M:
    """Class decorator adding a method to :data:`REGISTRY`.

    Checks that ``cls`` is a frozen dataclass subclass of :class:`Method`
    with a :class:`MethodInfo` whose hyperparameters are dataclass fields.

    Raises:
        TypeError: If ``cls`` does not satisfy the method contract.
        ValueError: If a method with the same name is already registered.
    """
    if not (isinstance(cls, type) and issubclass(cls, Method)):
        raise TypeError(f"{cls!r} is not a Method subclass")
    params: Any = getattr(cls, "__dataclass_params__", None)
    if not dataclasses.is_dataclass(cls) or params is None or not params.frozen:
        raise TypeError(f"{cls.__name__} must be a frozen dataclass")
    info = cls.__dict__.get("info")
    if not isinstance(info, MethodInfo):
        raise TypeError(f"{cls.__name__}.info must be a MethodInfo")
    fields = {f.name for f in dataclasses.fields(cls)}
    unknown = [h.name for h in info.hyperparameters if h.name not in fields]
    if unknown:
        raise TypeError(f"{cls.__name__}: hyperparameters {unknown} are not dataclass fields")
    if info.name in REGISTRY and REGISTRY[info.name] is not cls:
        raise ValueError(f"a method named {info.name!r} is already registered")
    REGISTRY[info.name] = cls
    return cls
