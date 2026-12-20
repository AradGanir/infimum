"""Colorblind-safe colors and a stable color and marker for every method name.

A method keeps the same color and marker in every figure and every run, so readers
can follow it across a paper. The assignment never depends on plot order:

1. **Overrides** set with :meth:`Palette.override` win.
2. **Registered** names get slots in registration order (slot ``i`` takes color
   ``i mod 8``; the marker shifts every 8 slots, so the first 64 registered names
   all get distinct (color, marker) pairs, and the first 8 distinct colors).
   Benchmark code builds the palette with :meth:`Palette.from_order`, passing the
   method names in **method-registry order** (decision D12); this module never
   imports the registry, so the report layer stays independent of
   ``infimum.core``.
3. **Any other name** gets a slot from a SHA-256 hash of the name. Python's built-in
   ``hash`` is salted per process and is not used. Two unregistered names can
   collide; register or override them if they appear in the same figure.

Colors are the Okabe-Ito palette (Okabe and Ito, 2008, "Color Universal Design"),
reordered so the most distinct colors come first and yellow, which is hard to see
on white, comes last.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass

from matplotlib.colors import to_hex

__all__ = [
    "MARKERS",
    "PALETTE",
    "MethodStyle",
    "Palette",
    "default_palette",
    "method_style",
]

PALETTE: tuple[str, ...] = (
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#000000",  # black
    "#F0E442",  # yellow
)

MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "<")


@dataclass(frozen=True)
class MethodStyle:
    """How one method is drawn: a hex color and a matplotlib marker."""

    color: str
    marker: str


class Palette:
    """Deterministic mapping from method names to :class:`MethodStyle`.

    Parameters
    ----------
    colors
        Categorical colors, in slot order.
    markers
        Marker symbols, in slot order.
    """

    def __init__(
        self,
        colors: Iterable[str] = PALETTE,
        markers: Iterable[str] = MARKERS,
    ) -> None:
        self._colors = tuple(to_hex(c) for c in colors)
        self._markers = tuple(markers)
        if not self._colors or not self._markers:
            raise ValueError("a palette needs at least one color and one marker")
        self._slots: dict[str, int] = {}
        self._overrides: dict[str, MethodStyle] = {}

    @property
    def colors(self) -> tuple[str, ...]:
        return self._colors

    @property
    def markers(self) -> tuple[str, ...]:
        return self._markers

    @property
    def order(self) -> tuple[str, ...]:
        """Registered names in slot order."""
        return tuple(self._slots)

    @classmethod
    def from_order(
        cls,
        names: Iterable[str],
        colors: Iterable[str] = PALETTE,
        markers: Iterable[str] = MARKERS,
    ) -> Palette:
        """A palette whose slots follow ``names``, in that order.

        Pass the method names in method-registry order (the runner computes it):
        then every figure gives a method the same style, and no two of the
        first ``len(colors) * len(markers)`` names share a (color, marker) pair.
        Repeated names keep their first slot.
        """
        palette = cls(colors, markers)
        palette.register(*names)
        return palette

    def register(self, *names: str) -> None:
        """Give each new name the next free slot. Re-registering a name is a no-op."""
        for name in names:
            _check_name(name)
            if name not in self._slots:
                self._slots[name] = len(self._slots)

    def override(self, name: str, *, color: str | None = None, marker: str | None = None) -> None:
        """Fix the color and/or marker of ``name``; unset parts keep their usual value."""
        _check_name(name)
        if color is None and marker is None:
            raise ValueError("override needs a color, a marker or both")
        base = self._assigned(name)
        self._overrides[name] = MethodStyle(
            color=base.color if color is None else to_hex(color),
            marker=base.marker if marker is None else marker,
        )

    def clear_override(self, name: str) -> None:
        """Remove the override of ``name``, if any."""
        self._overrides.pop(name, None)

    def style(self, name: str) -> MethodStyle:
        """Return the color and marker of ``name``."""
        _check_name(name)
        if name in self._overrides:
            return self._overrides[name]
        return self._assigned(name)

    def color(self, name: str) -> str:
        return self.style(name).color

    def marker(self, name: str) -> str:
        return self.style(name).marker

    def _assigned(self, name: str) -> MethodStyle:
        slot = self._slots.get(name)
        if slot is None:
            slot = _stable_hash(name) % (len(self._colors) * len(self._markers))
        nc, nm = len(self._colors), len(self._markers)
        return MethodStyle(
            color=self._colors[slot % nc], marker=self._markers[(slot + slot // nc) % nm]
        )


def _check_name(name: str) -> None:
    if not isinstance(name, str) or not name:
        raise ValueError(f"method name must be a non-empty string, got {name!r}")


def _stable_hash(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "big")


default_palette = Palette()
"""The palette used by :mod:`infimum.report.figures` unless another is passed."""


def method_style(name: str) -> MethodStyle:
    """Return the color and marker of ``name`` in :data:`default_palette`."""
    return default_palette.style(name)
