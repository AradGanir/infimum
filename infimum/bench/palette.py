"""Plot colors that follow the method registry (decision D12).

The report layer never imports :mod:`infimum.core` or the method registry, so
it cannot know the registry order itself. The runner computes it here and
passes it to :meth:`infimum.report.Palette.from_order`.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from infimum.methods import REGISTRY  # importing the package registers the built-ins
from infimum.report.palette import Palette

__all__ = ["method_order", "registry_palette"]


def method_order(methods: Iterable[Any] = ()) -> tuple[str, ...]:
    """Method names in method-registry order, for :meth:`Palette.from_order`.

    The order starts with every registered method name (``info.name``), in
    registration order, so a registered name keeps its slot in every figure.
    Then come the display names of ``methods`` that are not registry names
    (configurations such as ``"GD (Armijo)"``), sorted by the registry
    position of their class and, within a class, by first appearance in
    ``methods``; methods whose class is not registered come last, in
    the order given.

    Args:
        methods: The method configurations being benchmarked (objects with a
            ``display_name``, or else named by their class).
    """
    registered = list(REGISTRY)
    position = {cls: i for i, cls in enumerate(REGISTRY.values())}
    names: dict[str, None] = dict.fromkeys(registered)
    extra: list[tuple[int, int, str]] = []
    for i, method in enumerate(methods):
        name = str(getattr(method, "display_name", type(method).__name__))
        if name in names:
            continue
        rank = position.get(type(method), len(registered))
        extra.append((rank, i, name))
    for _, _, name in sorted(extra):
        names.setdefault(name, None)
    return tuple(names)


def registry_palette(methods: Iterable[Any] = ()) -> Palette:
    """A :class:`Palette` whose slots follow :func:`method_order`."""
    return Palette.from_order(method_order(methods))
