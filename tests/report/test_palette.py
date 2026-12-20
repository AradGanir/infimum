"""Tests for the palette: determinism, stability across processes, overrides."""

import os
import subprocess
import sys

import pytest
from matplotlib.colors import to_rgb

from infimum.report import MARKERS, PALETTE, MethodStyle, Palette, method_style

NAMES = ["Gradient descent", "Newton", "BFGS", "L-BFGS", "Nelder-Mead", "x" * 300, "ñéwton"]


def _relative_luminance(color):
    def channel(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(c) for c in to_rgb(color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def test_palette_is_okabe_ito():
    assert len(set(PALETTE)) == 8
    assert {c.upper() for c in PALETTE} == {
        "#E69F00",
        "#56B4E9",
        "#009E73",
        "#F0E442",
        "#0072B2",
        "#D55E00",
        "#CC79A7",
        "#000000",
    }


def test_same_name_same_style_across_calls_and_instances():
    for name in NAMES:
        assert method_style(name) == method_style(name)
        assert Palette().style(name) == Palette().style(name)


def test_unregistered_style_does_not_depend_on_query_order():
    a, b = Palette(), Palette()
    forward = [a.style(n) for n in NAMES]
    backward = [b.style(n) for n in reversed(NAMES)][::-1]
    assert forward == backward


def test_style_stable_across_processes():
    # PYTHONHASHSEED differs per process, so this fails if the built-in hash is used.
    code = (
        "from infimum.report import Palette\n"
        f"names = {NAMES!r}\n"
        "p = Palette()\n"
        "print([(p.color(n), p.marker(n)) for n in names])\n"
    )
    outputs = set()
    for seed in ("0", "1", "12345"):
        out = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "PYTHONHASHSEED": seed, "MPLBACKEND": "Agg"},
        ).stdout
        outputs.add(out)
    assert len(outputs) == 1
    fresh = Palette()
    here = repr([(fresh.color(n), fresh.marker(n)) for n in NAMES])
    assert outputs.pop().strip() == here


def test_registered_names_get_distinct_slots_in_registration_order():
    p = Palette()
    names = [f"method {i}" for i in range(64)]
    p.register(*names)
    styles = [p.style(n) for n in names]
    assert len(set(styles)) == 64
    assert styles[0].color == PALETTE[0].lower() and styles[0].marker == MARKERS[0]
    assert [s.color for s in styles[:8]] == [c.lower() for c in PALETTE]


def test_registration_ignores_repeats_and_later_queries():
    p = Palette()
    p.register("A", "B")
    before = p.style("B")
    p.style("Z")
    p.register("A", "B")
    assert p.style("B") == before


def test_override_wins_and_can_be_partial_and_cleared():
    p = Palette()
    base = p.style("GD")
    p.override("GD", color="red")
    assert p.style("GD").color == "#ff0000"
    assert p.style("GD").marker == base.marker
    p.override("GD", marker="*")
    assert p.style("GD").marker == "*"
    p.clear_override("GD")
    assert p.style("GD") == base


@pytest.mark.parametrize("bad", ["", None, 3])
def test_invalid_names_raise(bad):
    with pytest.raises(ValueError):
        Palette().style(bad)


def test_override_needs_something():
    with pytest.raises(ValueError):
        Palette().override("GD")


def test_first_colors_are_visible_on_white():
    # Yellow (#F0E442) is kept last: it is too light for lines on a white background.
    for color in PALETTE[:7]:
        assert _relative_luminance(color) < 0.5


def test_from_order_follows_the_given_order_without_collisions():
    order = [f"method {i}" for i in range(20)]
    p = Palette.from_order(order)
    assert p.order == tuple(order)
    styles = [p.style(n) for n in order]
    assert len(set(styles)) == len(order)
    assert len({s.color for s in styles[:8]}) == 8
    assert styles[0] == MethodStyle(PALETTE[0].lower(), MARKERS[0])


def test_from_order_is_deterministic_and_ignores_repeats():
    a = Palette.from_order(["B", "A", "B", "C"])
    b = Palette.from_order(["B", "A", "C"])
    assert a.order == b.order == ("B", "A", "C")
    assert [a.style(n) for n in "BAC"] == [b.style(n) for n in "BAC"]
    # Slots depend on position, not on the name: hash collisions cannot happen.
    c = Palette.from_order(["X", "Y", "Z"])
    assert [c.style(n) for n in "XYZ"] == [a.style(n) for n in "BAC"]


def test_from_order_accepts_custom_colors_and_markers():
    p = Palette.from_order(["A", "B", "C"], colors=["red", "blue"], markers=["o", "s"])
    assert [p.style(n) for n in "ABC"] == [
        MethodStyle("#ff0000", "o"),
        MethodStyle("#0000ff", "s"),
        MethodStyle("#ff0000", "s"),
    ]
