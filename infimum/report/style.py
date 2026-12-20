"""The house matplotlib style: fonts, sizes, figure dimensions and saving.

Every figure infimum produces uses one style, so plots from different runs, methods
and papers look the same and drop into a LaTeX document at their natural size.

The style is a dictionary of ``rcParams``. Apply it for a block of code with
:func:`style` or for the whole session with :func:`use_style`::

    from infimum.report import figsize, savefig, style

    with style():
        fig, ax = plt.subplots(figsize=figsize(0.5))
        ...
        savefig(fig, "results/figures/convergence")

The style must be active while the figure is **drawn and saved**, not only while it is
created: matplotlib resolves tick labels and some text properties at draw time.

Fonts
-----
Two serif font sets ship with matplotlib, so no TeX installation is needed:

- ``"stix"`` (default): STIX text and math, which matches LaTeX documents set in
  Times (``newtx``, ``stix2``) and has complete glyph coverage.
- ``"cm"``: Computer Modern text (``cmr10``) and math, which matches the LaTeX
  default. ``cmr10`` lacks some Unicode glyphs (such as the minus sign); tick
  labels go through mathtext, but write symbols in your own labels as mathtext
  (``r"$\\times$"``), not as Unicode characters.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import matplotlib as mpl
from matplotlib.figure import Figure

from infimum.report.palette import PALETTE

__all__ = [
    "GOLDEN",
    "STYLE",
    "figsize",
    "get_textwidth",
    "rc_params",
    "savefig",
    "set_textwidth",
    "style",
    "use_style",
]

POINTS_PER_INCH = 72.27  # TeX points, not PostScript points (72 per inch).
GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0  # height / width

_DEFAULT_TEXTWIDTH_PT = 6.5 * POINTS_PER_INCH
_textwidth_pt = _DEFAULT_TEXTWIDTH_PT

_FONTS = {
    "stix": {
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "mathtext.fontset": "stix",
    },
    "cm": {
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
    },
}

# Sizes are in points and chosen for a 10 to 11 pt LaTeX document: a full-width
# figure then needs no rescaling, so 9 pt figure text sits just below body text.
STYLE: dict[str, Any] = {
    # Text
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.titlesize": 10,
    # Offsets and scientific tick labels as 10^k in math type, not "1e6"; also
    # avoids the Unicode minus, which cmr10 lacks.
    "axes.formatter.use_mathtext": True,
    # Axes: no top or right spine, light grid under the data
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "axes.grid": True,
    "axes.grid.which": "major",
    "axes.axisbelow": True,
    "axes.prop_cycle": mpl.cycler(color=list(PALETTE)),
    "grid.color": "0.88",
    "grid.linewidth": 0.5,
    "grid.linestyle": "-",
    # Ticks
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    # Lines and markers
    "lines.linewidth": 1.2,
    "lines.markersize": 4.0,
    "lines.markeredgewidth": 0.6,
    # Legend
    "legend.frameon": False,
    "legend.handlelength": 2.0,
    "legend.borderaxespad": 0.4,
    # Figure and saving
    "figure.figsize": (_DEFAULT_TEXTWIDTH_PT / POINTS_PER_INCH,
                       GOLDEN * _DEFAULT_TEXTWIDTH_PT / POINTS_PER_INCH),
    "figure.dpi": 100,
    "figure.constrained_layout.use": True,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    # Embed TrueType fonts in vector output (Type 3 fonts are rejected by some
    # publishers and render poorly in some viewers).
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "pgf.rcfonts": False,
}


def rc_params(font: str = "stix") -> dict[str, Any]:
    """Return the house style as a fresh ``rcParams`` dictionary.

    Parameters
    ----------
    font
        ``"stix"`` (default) or ``"cm"``; see the module docstring.
    """
    if font not in _FONTS:
        raise ValueError(f"font must be one of {sorted(_FONTS)}, got {font!r}")
    params = dict(STYLE)
    params.update(_FONTS[font])
    params["figure.figsize"] = figsize()
    return params


@contextlib.contextmanager
def style(font: str = "stix") -> Iterator[None]:
    """Apply the house style inside a ``with`` block and restore the old one after."""
    with mpl.rc_context(rc_params(font)):
        yield


def use_style(font: str = "stix") -> None:
    """Apply the house style globally, for the rest of the session."""
    mpl.rcParams.update(rc_params(font))


def set_textwidth(points: float) -> None:
    """Set the LaTeX ``\\textwidth`` (in TeX points) that :func:`figsize` scales.

    Read the value from your document with ``\\the\\textwidth``. The default is
    6.5 in = 469.755 pt (US letter with 1 in margins).
    """
    points = float(points)
    if not (math.isfinite(points) and points > 0):
        raise ValueError(f"textwidth must be a positive finite number, got {points!r}")
    global _textwidth_pt
    _textwidth_pt = points


def get_textwidth() -> float:
    """Return the LaTeX ``\\textwidth`` used by :func:`figsize`, in TeX points."""
    return _textwidth_pt


def figsize(
    width_fraction: float = 1.0,
    aspect: float = GOLDEN,
    *,
    textwidth: float | None = None,
) -> tuple[float, float]:
    """Return a ``(width, height)`` figure size in inches.

    Parameters
    ----------
    width_fraction
        Figure width as a fraction of the LaTeX ``\\textwidth``. Include the figure
        with ``width=<fraction>\\textwidth`` (or at its natural size) so fonts keep
        their nominal size in the document.
    aspect
        Height divided by width. Defaults to the golden ratio, about 0.618.
    textwidth
        ``\\textwidth`` in TeX points for this call only; defaults to the value set
        with :func:`set_textwidth`.
    """
    tw = _textwidth_pt if textwidth is None else float(textwidth)
    for name, value in (("width_fraction", width_fraction), ("aspect", aspect),
                        ("textwidth", tw)):
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    width = width_fraction * tw / POINTS_PER_INCH
    return (width, aspect * width)


_SUPPORTED_FORMATS = ("pdf", "png", "pgf", "svg")


def savefig(
    fig: Figure,
    path: str | Path,
    formats: Iterable[str] = ("pdf", "png"),
    *,
    dpi: float = 300,
) -> list[Path]:
    """Save ``fig`` once per format, with a tight bounding box.

    Parameters
    ----------
    fig
        The figure to save.
    path
        Output path without extension (an extension, if given, is replaced).
        Missing parent directories are created.
    formats
        File formats; any of ``"pdf"``, ``"png"``, ``"svg"``, ``"pgf"``. PGF output
        needs a working LaTeX installation, because matplotlib measures text with it.
    dpi
        Resolution of raster output (PNG).

    Returns
    -------
    list of Path
        The files written, in the order of ``formats``.
    """
    formats = tuple(formats)
    if not formats:
        raise ValueError("formats must name at least one format")
    unknown = [f for f in formats if f not in _SUPPORTED_FORMATS]
    if unknown:
        raise ValueError(f"unsupported formats {unknown}; choose from {_SUPPORTED_FORMATS}")
    base = Path(path)
    if base.suffix.lstrip(".") in _SUPPORTED_FORMATS:
        base = base.with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in formats:
        out = base.with_name(f"{base.name}.{fmt}")
        fig.savefig(out, format=fmt, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
        written.append(out)
    return written
