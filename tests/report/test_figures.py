"""Tests for the figure primitives: scales, labels, clipping, failures, layouts."""

import ast
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex

import infimum.report as report
from infimum.report import Palette, contour_path, convergence, convergence_panels, savefig
from tests.report.conftest import FakeResult, FakeStatus, make_trace

EPS = np.finfo(np.float64).eps


def palette_for(*names):
    p = Palette()
    p.register(*names)
    return p


def rosenbrock(x):
    return 100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2


def lines_with_label(ax, label):
    return [ln for ln in ax.get_lines() if ln.get_label() == label]


# --- convergence ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("x", "y", "xlabel", "ylabel"),
    [
        ("k", "f_gap", "iteration $k$", r"$f(x_k) - f^\star$"),
        ("cost_total", "f", "cost (long operations)", r"$f(x_k)$"),
        ("time", "grad_norm", "time (s)", r"$\|\nabla f(x_k)\|$"),
    ],
)
def test_convergence_scales_and_labels(x, y, xlabel, ylabel):
    r = FakeResult("GD", make_trace(10.0 * 0.5 ** np.arange(20)))
    ax = convergence([r], y=y, x=x, palette=palette_for("GD"))
    assert ax.get_yscale() == "log"
    assert ax.get_xscale() == "linear"
    assert ax.get_xlabel() == xlabel
    assert ax.get_ylabel() == ylabel
    ax.figure.canvas.draw()


def test_convergence_log_xscale_option():
    r = FakeResult("GD", make_trace(0.5 ** np.arange(1, 10)))
    r.trace["k"] = r.trace["k"] + 1.0
    ax = convergence([r], palette=palette_for("GD"), xscale="log")
    assert ax.get_xscale() == "log"


def test_convergence_one_line_per_result_with_palette_colors():
    p = palette_for("GD", "Newton")
    rs = [FakeResult("GD", make_trace(0.9 ** np.arange(30))),
          FakeResult("Newton", make_trace(0.1 ** np.arange(5)))]
    ax = convergence(rs, palette=p)
    for name in ("GD", "Newton"):
        (line,) = lines_with_label(ax, name)
        assert to_hex(line.get_color()) == p.color(name)
        assert line.get_marker() == p.marker(name)
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["GD", "Newton"]


def test_color_follows_name_not_plot_order():
    p = palette_for("GD", "Newton")
    a = FakeResult("GD", make_trace(0.9 ** np.arange(10)))
    b = FakeResult("Newton", make_trace(0.1 ** np.arange(5)))
    ax1 = convergence([a, b], palette=p)
    ax2 = convergence([b, a], palette=p)
    for name in ("GD", "Newton"):
        assert (lines_with_label(ax1, name)[0].get_color()
                == lines_with_label(ax2, name)[0].get_color())


def test_repeated_method_gets_one_legend_entry():
    rs = [FakeResult("GD", make_trace(0.9 ** np.arange(10)), problem_id=f"p{i}")
          for i in range(3)]
    ax = convergence(rs, palette=palette_for("GD"))
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["GD"]
    assert len([ln for ln in ax.get_lines() if ln.get_xdata().size > 1]) == 3


def test_f_gap_values_are_f_minus_f_star():
    f = np.array([5.0, 3.0, 2.5])
    r = FakeResult("GD", make_trace(f), f_star=2.0)
    ax = convergence([r], palette=palette_for("GD"))
    (line,) = lines_with_label(ax, "GD")
    np.testing.assert_array_equal(line.get_ydata(), f - 2.0)


def test_f_gap_without_f_star_raises_clearly():
    r = FakeResult("GD", make_trace([1.0, 0.5]), f_star=None, problem_id="mystery/p")
    with pytest.raises(ValueError, match=r"f_star is None for 'GD' on 'mystery/p'"):
        convergence([r], y="f_gap", palette=palette_for("GD"))
    # Other quantities still work without f_star.
    convergence([r], y="f", palette=palette_for("GD"))


def test_zero_and_negative_gaps_are_clipped_with_a_note():
    f_star = 4.0
    f = np.array([5.0, 4.0 + 1e-10, 4.0, 4.0 - 1e-15])
    r = FakeResult("GD", make_trace(f), f_star=f_star)
    ax = convergence([r], palette=palette_for("GD"))
    (line,) = lines_with_label(ax, "GD")
    floor = EPS * f_star
    np.testing.assert_array_equal(line.get_ydata(), [1.0, (4.0 + 1e-10) - 4.0, floor, floor])
    notes = [t.get_text() for t in ax.texts]
    assert any("clipped" in t for t in notes)
    ax.figure.canvas.draw()


def test_explicit_floor_and_no_note_without_clipping():
    r = FakeResult("GD", make_trace([1.0, 1e-3, 0.0]))
    ax = convergence([r], palette=palette_for("GD"), floor=1e-8)
    assert lines_with_label(ax, "GD")[0].get_ydata()[-1] == 1e-8
    assert any("10^{-8}" in t.get_text() for t in ax.texts)

    r2 = FakeResult("GD", make_trace([1.0, 1e-3]))
    ax2 = convergence([r2], palette=palette_for("GD"))
    assert len(ax2.texts) == 0


@pytest.mark.parametrize("bad", [0.0, -1.0, np.inf, np.nan])
def test_invalid_floor_raises(bad):
    r = FakeResult("GD", make_trace([1.0, 0.1]))
    with pytest.raises(ValueError, match="floor"):
        convergence([r], floor=bad, palette=palette_for("GD"))


def test_zero_grad_norm_is_clipped():
    r = FakeResult("GD", make_trace([1.0, 0.1, 0.0]))
    r.trace["grad_norm"] = np.array([2.0, 0.5, 0.0])
    ax = convergence([r], y="grad_norm", palette=palette_for("GD"))
    assert lines_with_label(ax, "GD")[0].get_ydata()[-1] == EPS * 2.0


def test_nonpositive_f_on_log_axis_raises():
    r = FakeResult("GD", make_trace([1.0, -0.5]), f_star=-1.0)
    with pytest.raises(ValueError, match="f_gap"):
        convergence([r], y="f", palette=palette_for("GD"))


def test_failure_is_marked_at_last_finite_point():
    f = np.array([1.0, 0.5, 0.4, np.nan])
    r = FakeResult("GD", make_trace(f), status=FakeStatus("NON_FINITE"))
    ok = FakeResult("Newton", make_trace([1.0, 1e-3]), status=FakeStatus("MAX_ITER"))
    ax = convergence([r, ok], palette=palette_for("GD", "Newton"))
    markers = [ln for ln in ax.get_lines() if ln.get_marker() == "X"]
    assert len(markers) == 1  # MAX_ITER is not a failure
    assert markers[0].get_xdata()[0] == 2.0
    assert markers[0].get_ydata()[0] == pytest.approx(0.4)
    assert "failed" in [t.get_text() for t in ax.get_legend().get_texts()]


def test_status_may_be_plain_string():
    r = FakeResult("GD", make_trace([1.0, 0.5]), status="LINESEARCH_FAILED")
    ax = convergence([r], palette=palette_for("GD"))
    assert any(ln.get_marker() == "X" for ln in ax.get_lines())


def test_invalid_arguments_raise():
    r = FakeResult("GD", make_trace([1.0, 0.5]))
    with pytest.raises(ValueError, match="y must be"):
        convergence([r], y="loss")
    with pytest.raises(ValueError, match="x must be"):
        convergence([r], x="epoch")
    with pytest.raises(ValueError, match="empty"):
        convergence([])
    del r.trace["cost_total"]
    with pytest.raises(KeyError, match="cost_total"):
        convergence([r], x="cost_total", palette=palette_for("GD"))


def test_draws_into_given_axes():
    fig, ax = plt.subplots()
    out = convergence([FakeResult("GD", make_trace([1.0, 0.5]))], ax=ax,
                      palette=palette_for("GD"))
    assert out is ax


def test_color_collision_warns():
    p = Palette(colors=["#000000"], markers=["o", "s"])
    rs = [FakeResult("A", make_trace([1.0, 0.5])), FakeResult("B", make_trace([1.0, 0.5]))]
    with pytest.warns(UserWarning, match="share the color"):
        convergence(rs, palette=p)


# --- contour_path ---------------------------------------------------------------------


def test_contour_path_marks_start_end_and_x_star():
    r = FakeResult("GD", make_trace(np.linspace(5, 0, 15), with_x=True),
                   x_star=np.array([1.0, 1.0]))
    p = palette_for("GD")
    ax = contour_path(rosenbrock, [r], xlim=(-1.5, 1.5), ylim=(-0.5, 1.5), levels=15,
                      vectorized=True, palette=p)
    (path,) = lines_with_label(ax, "GD")
    np.testing.assert_array_equal(path.get_xdata(), r.trace["x"][:, 0])
    markers = {ln.get_marker() for ln in ax.get_lines()}
    assert {"s", "o", "*"} <= markers
    assert ax.get_xlabel() == "$x_1$" and ax.get_ylabel() == "$x_2$"
    assert ax.get_xlim() == (-1.5, 1.5)
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["GD", "start", r"$x^\star$"]
    ax.figure.canvas.draw()


def test_contour_levels_are_log_spaced():
    r = FakeResult("GD", make_trace(np.ones(5), with_x=True), x_star=None)
    ax = contour_path(rosenbrock, [r], xlim=(-1.5, 1.5), ylim=(-0.5, 1.5), levels=12,
                      vectorized=True, palette=palette_for("GD"))
    (cs,) = [c for c in ax.collections if hasattr(c, "levels")]
    ratios = cs.levels[1:] / cs.levels[:-1]
    np.testing.assert_allclose(ratios, ratios[0], rtol=1e-10)
    assert ratios[0] > 1.0
    assert "*" not in {ln.get_marker() for ln in ax.get_lines()}


def test_contour_pointwise_matches_vectorized():
    r = FakeResult("GD", make_trace(np.ones(4), with_x=True))
    p = palette_for("GD")
    kw = dict(xlim=(-1, 1), ylim=(-1, 1), levels=8, resolution=20, palette=p)
    a = contour_path(rosenbrock, [r], vectorized=True, **kw)
    _, ax_b = plt.subplots()
    b = contour_path(rosenbrock, [r], ax=ax_b, **kw)
    (ca,) = [c for c in a.collections if hasattr(c, "levels")]
    (cb,) = [c for c in b.collections if hasattr(c, "levels")]
    np.testing.assert_allclose(ca.levels, cb.levels, rtol=1e-12)


def test_contour_explicit_levels_and_failure_end():
    r = FakeResult("GD", make_trace(np.ones(6), with_x=True),
                   status=FakeStatus("LINESEARCH_FAILED"))
    ax = contour_path(rosenbrock, [r], xlim=(-1.5, 1.5), ylim=(-0.5, 1.5),
                      levels=[1.0, 10.0, 100.0], vectorized=True, palette=palette_for("GD"))
    assert any(ln.get_marker() == "X" for ln in ax.get_lines())


def test_contour_rejects_bad_inputs():
    good = FakeResult("GD", make_trace(np.ones(4), with_x=True))
    p = palette_for("GD")
    no_x = FakeResult("GD", make_trace(np.ones(4)))
    with pytest.raises(KeyError, match="'x'"):
        contour_path(rosenbrock, [no_x], (-1, 1), (-1, 1), vectorized=True, palette=p)
    three_d = FakeResult("GD", make_trace(np.ones(4)))
    three_d.trace["x"] = np.zeros((4, 3))
    with pytest.raises(ValueError, match=r"\(K, 2\)"):
        contour_path(rosenbrock, [three_d], (-1, 1), (-1, 1), vectorized=True, palette=p)
    with pytest.raises(ValueError, match="xlim"):
        contour_path(rosenbrock, [good], (1, -1), (-1, 1), palette=p)
    with pytest.raises(ValueError, match="vectorized"):
        contour_path(lambda x: 1.0, [good], (-1, 1), (-1, 1), vectorized=True, palette=p)
    with pytest.raises(ValueError, match="constant"):
        contour_path(lambda x: 0.0 * x[0], [good], (-1, 1), (-1, 1), vectorized=True,
                     resolution=5, palette=p)


# --- panels and rendering -------------------------------------------------------------


def test_convergence_panels_layout(tmp_path):
    p = palette_for("GD", "Newton")
    rs = [FakeResult("GD", make_trace(0.9 ** np.arange(30))),
          FakeResult("Newton", make_trace([1.0, 1e-2, 1e-6, 0.0]),
                     status=FakeStatus("NON_FINITE"))]
    fig, axes = convergence_panels(rs, palette=p)
    assert len(axes) == 2
    assert [ax.get_xlabel() for ax in axes] == ["iteration $k$", "cost (long operations)"]
    assert all(ax.get_yscale() == "log" for ax in axes)
    assert all(ax.get_legend() is None for ax in axes)
    (legend,) = fig.legends
    assert [t.get_text() for t in legend.get_texts()] == ["GD", "Newton", "failed"]
    savefig(fig, tmp_path / "panels")


def test_convergence_panels_mixed_y_does_not_share():
    rs = [FakeResult("GD", make_trace(0.9 ** np.arange(10)))]
    fig, axes = convergence_panels(rs, panels=[("k", "f_gap"), ("k", "grad_norm")],
                                   palette=palette_for("GD"))
    assert axes[1].get_ylabel() == r"$\|\nabla f(x_k)\|$"


def test_figures_render_and_save_without_warnings(tmp_path):
    p = palette_for("GD", "Newton")
    rs = [FakeResult("GD", make_trace(0.9 ** np.arange(40), with_x=True),
                     x_star=np.array([1.0, 1.0])),
          FakeResult("Newton", make_trace([1.0, 1e-3, 0.0], with_x=True),
                     status=FakeStatus("LINESEARCH_FAILED"))]
    # Record every warning, independently of the pytest filter configuration.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig, axes = plt.subplots(1, 3)
        convergence(rs, ax=axes[0], palette=p)
        convergence(rs, y="grad_norm", x="time", ax=axes[1], palette=p)
        contour_path(rosenbrock, rs, (-1.5, 1.5), (-0.5, 1.5), ax=axes[2], vectorized=True,
                     palette=p)
        written = savefig(fig, tmp_path / "all")
    # matplotlib 3.9 on Python 3.9 trips pyparsing deprecations; not ours.
    ours = [w for w in caught if "pyparsing" not in type(w.message).__module__]
    assert ours == [], [str(w.message) for w in ours]
    assert all(path.stat().st_size > 0 for path in written)


# --- layering -------------------------------------------------------------------------


def test_report_does_not_import_core():
    package = Path(report.__file__).parent
    for source in package.rglob("*.py"):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    # Relative import: resolve against infimum.report.
                    names = ["infimum.report." * (node.level == 1) + (node.module or "")]
                    if node.level >= 2:
                        names = [f"infimum.{node.module or ''}"]
                else:
                    names = [node.module or ""]
            else:
                continue
            for name in names:
                assert not (name == "infimum.core" or name.startswith("infimum.core.")), (
                    f"{source.name} imports {name}"
                )
