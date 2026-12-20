"""Reporting: the house style, method colors and figures, built from stored results.

Reporting depends only on the documented Result attributes (``trace``, ``method``,
``problem_id``, ``f_star``, ``x_star``, ``status``), never on ``infimum.core``.
"""

from infimum.report.figures import ResultLike, contour_path, convergence, convergence_panels
from infimum.report.palette import (
    MARKERS,
    PALETTE,
    MethodStyle,
    Palette,
    default_palette,
    method_style,
)
from infimum.report.style import (
    GOLDEN,
    figsize,
    get_textwidth,
    rc_params,
    savefig,
    set_textwidth,
    style,
    use_style,
)

__all__ = [
    "GOLDEN",
    "MARKERS",
    "PALETTE",
    "MethodStyle",
    "Palette",
    "ResultLike",
    "contour_path",
    "convergence",
    "convergence_panels",
    "default_palette",
    "figsize",
    "get_textwidth",
    "method_style",
    "rc_params",
    "savefig",
    "set_textwidth",
    "style",
    "use_style",
]
