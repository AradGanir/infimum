"""Figure primitives: convergence curves, iterate paths on contours, panel layouts.

Every function takes Result-like objects (see :class:`ResultLike`) and draws on a
matplotlib ``Axes``. Pass ``ax`` to draw into an existing layout; otherwise a new
figure is created. Apply the house style (:func:`infimum.report.style`) around the
whole plotting and saving code.

Reporting reads results only; it never imports ``infimum.core``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from infimum.report.palette import Palette, default_palette
from infimum.report.style import GOLDEN, figsize

__all__ = [
    "FAILURE_STATUSES",
    "X_LABELS",
    "Y_LABELS",
    "ResultLike",
    "contour_path",
    "convergence",
    "convergence_panels",
]


class ResultLike(Protocol):
    """The Result attributes reporting relies on (provisional contract).

    ``trace`` maps column names to equal-length arrays, one row per iteration with
    row 0 at the starting point. ``status`` is a ``Status`` enum member; only its
    ``name`` is read.
    """

    trace: Mapping[str, np.ndarray]
    method: str
    problem_id: str
    f_star: float | None
    x_star: np.ndarray | None
    status: Any


X_LABELS: dict[str, str] = {
    "k": r"iteration $k$",
    "cost_total": "cost (long operations)",
    "time": "time (s)",
}

Y_LABELS: dict[str, str] = {
    "f_gap": r"$f(x_k) - f^\star$",
    "f": r"$f(x_k)$",
    "grad_norm": r"$\|\nabla f(x_k)\|$",
}

# Statuses drawn with a failure marker at the last point. MAX_ITER and
# BUDGET_EXHAUSTED are not failures of the method: the curve simply ends there.
FAILURE_STATUSES = frozenset({"LINESEARCH_FAILED", "NON_FINITE"})

_FAIL_MARKER = dict(
    marker="X",
    markersize=7,
    markeredgecolor="white",
    markeredgewidth=0.6,
    linestyle="none",
    zorder=4,
)

_EPS = np.finfo(np.float64).eps

# Iterate markers drawn on a contour path, excluding its start and end markers.
_PATH_MARKERS = 30


def _status_name(status: Any) -> str:
    return str(getattr(status, "name", status)).upper()


def _is_failure(result: ResultLike) -> bool:
    return _status_name(result.status) in FAILURE_STATUSES


def _describe(result: ResultLike) -> str:
    return f"{result.method!r} on {result.problem_id!r}"


def _column(result: ResultLike, name: str) -> np.ndarray:
    try:
        col = result.trace[name]
    except KeyError:
        raise KeyError(
            f"trace of {_describe(result)} has no column {name!r}; "
            f"available: {sorted(result.trace)}"
        ) from None
    return np.asarray(col, dtype=np.float64)


def _new_axes(ax: Axes | None, size: tuple[float, float]) -> Axes:
    if ax is not None:
        return ax
    _, ax = plt.subplots(figsize=size)
    return ax


def _check_floor(floor: float | None) -> None:
    if floor is not None and not (np.isfinite(floor) and floor > 0):
        raise ValueError(f"floor must be a positive finite number, got {floor!r}")


def _clip(values: np.ndarray, floor: float) -> tuple[np.ndarray, bool]:
    """Raise finite values below ``floor`` to it; report whether any were raised."""
    finite = np.isfinite(values)
    clipped = bool(np.any(values[finite] < floor))
    return np.where(finite, np.maximum(values, floor), values), clipped


def _check_colors(results: Sequence[ResultLike], palette: Palette) -> None:
    """Warn when two different methods in one figure would share a color."""
    by_color: dict[str, str] = {}
    for name in dict.fromkeys(r.method for r in results):
        color = palette.color(name)
        other = by_color.setdefault(color, name)
        if other != name:
            warnings.warn(
                f"methods {other!r} and {name!r} share the color {color}; register them "
                f"in the palette (Palette.register) or set an override",
                UserWarning,
                stacklevel=3,
            )


def _gap_values(result: ResultLike, floor: float | None) -> tuple[np.ndarray, float, bool]:
    """Return ``f - f_star`` clipped below at the floor, the floor, and whether it clipped."""
    if result.f_star is None:
        raise ValueError(
            f"y='f_gap' needs a known optimal value, but f_star is None for "
            f"{_describe(result)}; plot y='f' or y='grad_norm' instead"
        )
    f_star = float(result.f_star)
    if not np.isfinite(f_star):
        raise ValueError(f"f_star must be finite, got {f_star!r} for {_describe(result)}")
    if floor is None:
        # Below eps * max(1, |f*|) the gap is not resolved by a float64 evaluation of f.
        floor = _EPS * max(1.0, abs(f_star))
    gap, clipped = _clip(_column(result, "f") - f_star, floor)
    return gap, floor, clipped


def _grad_norm_values(result: ResultLike, floor: float | None) -> tuple[np.ndarray, float, bool]:
    """Return ``grad_norm`` with exact zeros raised to the floor (see ``convergence``)."""
    g = _column(result, "grad_norm")
    if np.any(g[np.isfinite(g)] < 0):
        raise ValueError(f"grad_norm has negative entries for {_describe(result)}")
    if floor is None:
        g0 = g[0] if g.size and np.isfinite(g[0]) else 1.0
        floor = _EPS * max(1.0, float(g0))
    g, clipped = _clip(g, floor)
    return g, floor, clipped


def _path_markers(path: np.ndarray, xlim, ylim, count: int = _PATH_MARKERS) -> list[int]:
    """Indices of about ``count`` interior points spaced evenly along ``path``.

    Spacing is by arc length in axes-relative units (each axis range scaled to 1),
    so it follows what is drawn rather than the iteration count: a method that
    crawls for thousands of iterations gets no more markers than one that jumps.
    """
    if path.shape[0] <= 2:
        return []
    scale = np.array([xlim[1] - xlim[0], ylim[1] - ylim[0]], dtype=np.float64)
    arc = np.concatenate(([0.0], np.cumsum(np.hypot(*(np.diff(path, axis=0) / scale).T))))
    if arc[-1] == 0.0:
        return []
    targets = np.linspace(0.0, arc[-1], count + 2)[1:-1]
    idx = np.unique(np.searchsorted(arc, targets))
    return [int(i) for i in idx if 0 < i < path.shape[0] - 1]


def convergence(
    results: Sequence[ResultLike],
    y: str = "f_gap",
    x: str = "k",
    ax: Axes | None = None,
    *,
    floor: float | None = None,
    palette: Palette | None = None,
    xscale: str = "linear",
    legend: bool = True,
) -> Axes:
    """Plot one convergence curve per result on a log y-axis.

    Parameters
    ----------
    results
        Result-like objects. Each is drawn in its method's palette color and marker
        and labeled by method name (repeated names get one legend entry).
    y
        ``"f_gap"`` (``f - f_star``; needs ``f_star``), ``"f"`` or ``"grad_norm"``.
    x
        ``"k"`` (iterations), ``"cost_total"`` (long operations) or ``"time"``.
    ax
        Axes to draw on; a new figure is created if omitted.
    floor
        Lower clip for ``f_gap`` and ``grad_norm``, so zero (or, for ``f_gap``,
        negative) values fit on a log axis. Defaults per result to
        ``eps * max(1, |f_star|)`` for ``f_gap`` and ``eps * max(1, grad_norm[0])``
        for ``grad_norm``. When anything is clipped, a note says so on the axes.
    palette
        Color and marker assignment; defaults to the shared default palette.
    xscale
        Scale of the x-axis, e.g. ``"linear"`` (default) or ``"log"``.
    legend
        Whether to draw a legend.

    Returns
    -------
    Axes
        The axes drawn on.

    Raises
    ------
    ValueError
        For an unknown ``x`` or ``y``, ``y="f_gap"`` with ``f_star`` None, or
        non-positive values on the log axis.
    KeyError
        If a trace lacks a needed column.
    """
    if y not in Y_LABELS:
        raise ValueError(f"y must be one of {sorted(Y_LABELS)}, got {y!r}")
    if x not in X_LABELS:
        raise ValueError(f"x must be one of {sorted(X_LABELS)}, got {x!r}")
    if len(results) == 0:
        raise ValueError("results is empty")
    _check_floor(floor)
    palette = default_palette if palette is None else palette
    _check_colors(results, palette)
    ax = _new_axes(ax, figsize(1.0, GOLDEN))

    floors: set[float] = set()
    any_failure = False
    seen: set[str] = set()
    for result in results:
        xs = _column(result, x)
        if y == "f":
            ys = _column(result, y)
        else:
            values = _gap_values if y == "f_gap" else _grad_norm_values
            ys, used_floor, clipped = values(result, floor)
            if clipped:
                floors.add(used_floor)
        if xs.shape != ys.shape or xs.ndim != 1:
            raise ValueError(
                f"trace columns {x!r} and {y!r} of {_describe(result)} must be 1-D and "
                f"of equal length, got shapes {xs.shape} and {ys.shape}"
            )
        keep = np.isfinite(xs) & np.isfinite(ys)
        xs, ys = xs[keep], ys[keep]
        if np.any(ys <= 0):
            raise ValueError(
                f"{y!r} has non-positive values for {_describe(result)}; it cannot be "
                f"shown on a log axis" + ("; plot y='f_gap' instead" if y == "f" else "")
            )
        st = palette.style(result.method)
        label = result.method if result.method not in seen else "_nolegend_"
        seen.add(result.method)
        ax.plot(
            xs,
            ys,
            color=st.color,
            marker=st.marker,
            markevery=0.1,
            markerfacecolor=st.color,
            markeredgecolor="white",
            label=label,
        )
        if _is_failure(result) and xs.size:
            any_failure = True
            ax.plot(xs[-1:], ys[-1:], color=st.color, **_FAIL_MARKER)

    ax.set_yscale("log")
    ax.set_xscale(xscale)
    ax.set_xlabel(X_LABELS[x])
    ax.set_ylabel(Y_LABELS[y])

    if floors:
        if floor is None and y == "f_gap":
            note = r"values below $\epsilon\,\max(1, |f^\star|)$ clipped"
        elif floor is None:
            note = r"values below $\epsilon\,\max(1, \|\nabla f(x_0)\|)$ clipped"
        else:
            note = rf"values below ${_latex_number(floor)}$ clipped"
        ax.text(
            0.99,
            0.99,
            note,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize="x-small",
            color="0.4",
        )
    if legend:
        handles, labels = ax.get_legend_handles_labels()
        if any_failure:
            handles.append(Line2D([], [], color="0.3", **_FAIL_MARKER))
            labels.append("failed")
        ax.legend(handles, labels)
    return ax


def contour_path(
    problem_fn: Callable[[np.ndarray], Any],
    results: Sequence[ResultLike],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    levels: int | Sequence[float] = 20,
    ax: Axes | None = None,
    *,
    resolution: int = 300,
    vectorized: bool = False,
    palette: Palette | None = None,
    legend: bool = True,
) -> Axes:
    """Draw the contours of a 2-D function and the iterate path of each result.

    Parameters
    ----------
    problem_fn
        The objective ``f(x)`` for ``x`` of shape ``(2,)``.
    results
        Result-like objects whose traces have an ``x`` column of shape ``(K, 2)``.
        Rows with non-finite entries are skipped.
    xlim, ylim
        Plot range in the first and second coordinate.
    levels
        An int gives that many log-spaced levels of ``f - min f`` over the grid, which
        resolves the narrow valleys typical of test functions. A sequence gives the
        levels of ``f`` itself.
    ax
        Axes to draw on; a new figure is created if omitted.
    resolution
        Grid points per axis.
    vectorized
        If True, ``problem_fn`` is called once with an array of shape
        ``(2, resolution, resolution)`` and must return ``(resolution, resolution)``
        values. Otherwise it is called once per grid point.
    palette
        Color and marker assignment; defaults to the shared default palette.
    legend
        Whether to draw a legend.

    Returns
    -------
    Axes
        The axes drawn on.

    Notes
    -----
    Each path is drawn as a full line through every iterate, with at most
    30 of the method's markers spaced evenly along it by arc
    length, so long runs stay readable. The start of each path is a hollow square,
    the end a filled circle with a black edge (a failure marker instead, if the run
    failed), and ``x_star``, when known, a black star.
    """
    if len(results) == 0:
        raise ValueError("results is empty")
    if not (isinstance(resolution, (int, np.integer)) and resolution >= 2):
        raise ValueError(f"resolution must be an integer >= 2, got {resolution!r}")
    for name, lim in (("xlim", xlim), ("ylim", ylim)):
        lo, hi = (float(v) for v in lim)
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            raise ValueError(f"{name} must be a finite increasing pair, got {lim!r}")
    palette = default_palette if palette is None else palette
    _check_colors(results, palette)
    ax = _new_axes(ax, figsize(1.0, GOLDEN))

    gx = np.linspace(xlim[0], xlim[1], resolution)
    gy = np.linspace(ylim[0], ylim[1], resolution)
    X, Y = np.meshgrid(gx, gy)
    if vectorized:
        Z = np.asarray(problem_fn(np.stack([X, Y])), dtype=np.float64)
        if Z.shape != X.shape:
            raise ValueError(f"vectorized problem_fn returned shape {Z.shape}, expected {X.shape}")
    else:
        Z = np.array(
            [
                [float(problem_fn(np.array([a, b]))) for a, b in zip(row_x, row_y)]
                for row_x, row_y in zip(X, Y)
            ]
        )
    if not np.all(np.isfinite(Z)):
        raise ValueError("problem_fn is not finite on the whole grid; narrow xlim/ylim")

    if isinstance(levels, (int, np.integer)):
        if levels < 2:
            raise ValueError(f"levels must be at least 2, got {levels!r}")
        Zs = Z - Z.min()
        positive = Zs[Zs > 0]
        if positive.size == 0:
            raise ValueError("problem_fn is constant on the grid")
        # Start a few decades below the top but never below the smallest gap the
        # grid resolves, so the lowest levels still show the valley floor.
        lo = max(positive.min(), Zs.max() * 1e-6)
        lv = np.geomspace(lo, Zs.max(), int(levels))
        # Explicit colors (dark near the minimum) instead of a LogNorm, which would
        # warn about the grid minimum, where f - min f is exactly 0.
        shades = plt.get_cmap("Greys_r")(np.linspace(0.15, 0.75, lv.size))
        ax.contour(X, Y, Zs, levels=lv, colors=shades, linewidths=0.5, zorder=1)
    else:
        lv = np.sort(np.asarray(levels, dtype=np.float64))
        if lv.ndim != 1 or lv.size < 1 or not np.all(np.isfinite(lv)):
            raise ValueError("levels must be an int or a 1-D sequence of finite values")
        ax.contour(X, Y, Z, levels=np.unique(lv), colors="0.6", linewidths=0.5, zorder=1)

    seen: set[str] = set()
    any_failure = False
    for result in results:
        path = _column(result, "x")
        if path.ndim != 2 or path.shape[1] != 2:
            raise ValueError(
                f"contour_path needs a trace column 'x' of shape (K, 2); "
                f"{_describe(result)} has shape {path.shape}"
            )
        path = path[np.all(np.isfinite(path), axis=1)]
        if path.shape[0] == 0:
            continue
        st = palette.style(result.method)
        label = result.method if result.method not in seen else "_nolegend_"
        seen.add(result.method)
        ax.plot(
            path[:, 0],
            path[:, 1],
            color=st.color,
            linewidth=1.2,
            marker=st.marker,
            markevery=_path_markers(path, xlim, ylim),
            markersize=3.5,
            markerfacecolor=st.color,
            markeredgecolor="white",
            markeredgewidth=0.4,
            label=label,
            zorder=2,
        )
        ax.plot(
            path[0, 0],
            path[0, 1],
            marker="s",
            markersize=6,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=0.8,
            linestyle="none",
            zorder=3,
        )
        if _is_failure(result):
            any_failure = True
            ax.plot(path[-1:, 0], path[-1:, 1], color=st.color, **_FAIL_MARKER)
        else:
            ax.plot(
                path[-1, 0],
                path[-1, 1],
                marker="o",
                markersize=6,
                markerfacecolor=st.color,
                markeredgecolor="black",
                markeredgewidth=0.8,
                linestyle="none",
                zorder=3,
            )

    x_stars = []
    for r in results:
        if r.x_star is None:
            continue
        xs = np.asarray(r.x_star, dtype=np.float64).reshape(-1)
        if xs.shape != (2,):
            raise ValueError(f"x_star of {_describe(r)} must have 2 entries, got {xs.shape}")
        if not any(np.array_equal(xs, other) for other in x_stars):
            x_stars.append(xs)
    for xs in x_stars:
        ax.plot(
            xs[0],
            xs[1],
            marker="*",
            markersize=9,
            color="black",
            markeredgecolor="white",
            markeredgewidth=0.4,
            linestyle="none",
            zorder=5,
        )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.grid(False)
    if legend:
        handles, labels = ax.get_legend_handles_labels()
        handles.append(
            Line2D(
                [],
                [],
                marker="s",
                markersize=6,
                markerfacecolor="white",
                markeredgecolor="black",
                linestyle="none",
            )
        )
        labels.append("start")
        if x_stars:
            handles.append(
                Line2D([], [], marker="*", markersize=9, color="black", linestyle="none")
            )
            labels.append(r"$x^\star$")
        if any_failure:
            handles.append(Line2D([], [], color="0.3", **_FAIL_MARKER))
            labels.append("failed")
        ax.legend(handles, labels, loc="best")
    return ax


def convergence_panels(
    results: Sequence[ResultLike],
    panels: Sequence[tuple[str, str]] = (("k", "f_gap"), ("cost_total", "f_gap")),
    *,
    width_fraction: float = 1.0,
    aspect: float | None = None,
    sharey: bool = True,
    floor: float | None = None,
    palette: Palette | None = None,
    title: str | None = None,
) -> tuple[Figure, list[Axes]]:
    """Lay out several convergence panels side by side with one shared legend.

    Parameters
    ----------
    results
        Result-like objects, drawn in every panel.
    panels
        One ``(x, y)`` pair per panel, as accepted by :func:`convergence`. The
        default compares progress per iteration with progress per unit of cost.
    width_fraction
        Figure width as a fraction of the LaTeX ``\\textwidth``.
    aspect
        Figure height divided by width; by default each panel gets a golden-ratio
        box.
    sharey
        Share the y-axis between panels (only when they plot the same ``y``).
    floor, palette
        Passed to :func:`convergence`.
    title
        Figure title, drawn centered above the shared legend in the
        ``figure.titlesize`` font. Use this rather than ``fig.suptitle``: the
        layout engine places a suptitle and the outside legend independently, so
        they overlap.

    Returns
    -------
    (Figure, list of Axes)
    """
    panels = list(panels)
    if not panels:
        raise ValueError("panels is empty")
    n = len(panels)
    if aspect is None:
        aspect = GOLDEN / n * 1.15  # a little taller than golden per panel, for labels
    share = sharey and len({y for _, y in panels}) == 1
    fig, axes = plt.subplots(
        1,
        n,
        figsize=figsize(width_fraction, aspect),
        sharey=share,
        squeeze=False,
        layout="constrained",
    )
    axes = list(axes[0])
    for ax, (x, y) in zip(axes, panels):
        convergence(results, y=y, x=x, ax=ax, floor=floor, palette=palette, legend=False)
    if share:
        for ax in axes[1:]:
            ax.set_ylabel("")
            ax.tick_params(labelleft=True)

    handles, labels = axes[0].get_legend_handles_labels()
    if any(_is_failure(r) for r in results):
        handles.append(Line2D([], [], color="0.3", **_FAIL_MARKER))
        labels.append("failed")
    # The title is the legend's own heading: one artist, so constrained layout
    # reserves room for both and they cannot overlap.
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=max(1, min(len(labels), 5)),
        title=title,
        title_fontproperties={"size": plt.rcParams["figure.titlesize"]},
    )
    return fig, axes


def _latex_number(value: float) -> str:
    mantissa, exponent = f"{value:.1e}".split("e")
    exponent = int(exponent)
    if exponent == 0:
        return mantissa
    if mantissa == "1.0":
        return rf"10^{{{exponent}}}"
    return rf"{mantissa} \times 10^{{{exponent}}}"
