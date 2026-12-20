"""Tests for the house style: rcParams, figure sizes, saving."""

import math

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest

from infimum.report import (
    GOLDEN,
    figsize,
    get_textwidth,
    rc_params,
    savefig,
    set_textwidth,
    style,
    use_style,
)
from infimum.report.style import POINTS_PER_INCH


@pytest.fixture
def restore_textwidth():
    old = get_textwidth()
    yield
    set_textwidth(old)


def test_default_figsize_is_textwidth_by_golden_ratio():
    w, h = figsize()
    assert w == pytest.approx(6.5)
    assert h == pytest.approx(6.5 * GOLDEN)


def test_figsize_fraction_and_aspect():
    w, h = figsize(0.5, aspect=1.0)
    assert w == pytest.approx(3.25)
    assert h == pytest.approx(3.25)


def test_set_textwidth_changes_figsize(restore_textwidth):
    set_textwidth(345.0)  # a typical one-column article \textwidth
    assert figsize()[0] == pytest.approx(345.0 / POINTS_PER_INCH)
    assert figsize(textwidth=469.755)[0] == pytest.approx(6.5)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.inf, math.nan])
def test_figsize_rejects_bad_values(bad, restore_textwidth):
    with pytest.raises(ValueError):
        figsize(bad)
    with pytest.raises(ValueError):
        figsize(1.0, aspect=bad)
    with pytest.raises(ValueError):
        set_textwidth(bad)


def test_style_sets_serif_fonts_and_spines():
    with style():
        assert mpl.rcParams["font.family"] == ["serif"]
        assert mpl.rcParams["mathtext.fontset"] == "stix"
        assert not mpl.rcParams["axes.spines.top"]
        assert not mpl.rcParams["axes.spines.right"]
        assert mpl.rcParams["axes.grid"]
    with style("cm"):
        assert mpl.rcParams["mathtext.fontset"] == "cm"
        assert mpl.rcParams["font.serif"][0] == "cmr10"


def test_style_context_restores_rcparams():
    with mpl.rc_context({"axes.spines.top": True, "mathtext.fontset": "dejavusans"}):
        with style():
            pass
        assert mpl.rcParams["axes.spines.top"]
        assert mpl.rcParams["mathtext.fontset"] == "dejavusans"


def test_use_style_applies_globally():
    with mpl.rc_context():
        use_style("cm")
        assert mpl.rcParams["mathtext.fontset"] == "cm"


def test_unknown_font_raises():
    with pytest.raises(ValueError, match="font"):
        rc_params("comic")


@pytest.mark.parametrize("font", ["stix", "cm"])
def test_both_fonts_render_math_and_negative_ticks(font, tmp_path):
    with style(font):
        fig, ax = plt.subplots(figsize=figsize(0.5))
        ax.plot([-3.0, -1.0, 2.0], [1e-12, 1e-3, 1.0])
        ax.set_yscale("log")
        ax.set_xlabel(r"$\|\nabla f(x_k)\|$")
        savefig(fig, tmp_path / font, formats=("pdf", "png"))


def test_savefig_writes_each_format_and_strips_suffix(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    written = savefig(fig, tmp_path / "sub" / "dir" / "fig.png")
    assert written == [tmp_path / "sub" / "dir" / "fig.pdf", tmp_path / "sub" / "dir" / "fig.png"]
    assert written[0].read_bytes()[:4] == b"%PDF"
    assert written[1].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_savefig_png_uses_requested_dpi(tmp_path):
    fig = plt.figure(figsize=(2.0, 1.0))
    fig.gca().plot([0, 1], [0, 1])
    (png,) = savefig(fig, tmp_path / "f", formats=("png",), dpi=100)
    image = plt.imread(png)
    # Tight bounding box trims the canvas, so only an upper bound holds.
    assert image.shape[1] <= 200 + 2
    assert np.all(np.isfinite(image))


def test_savefig_rejects_unknown_format(tmp_path):
    fig = plt.figure()
    with pytest.raises(ValueError, match="unsupported"):
        savefig(fig, tmp_path / "f", formats=("jpg",))
    with pytest.raises(ValueError):
        savefig(fig, tmp_path / "f", formats=())
