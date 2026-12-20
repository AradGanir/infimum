"""Plot colors follow the method registry order (D12)."""

import subprocess
import sys

from infimum.bench import method_order, registry_palette
from infimum.methods import REGISTRY, GradientDescent
from infimum.methods.components.stepsize import Armijo, Constant, ExactQuadratic


class Unregistered:
    display_name = "outsider"


def test_order_starts_with_the_registry_in_registration_order():
    order = method_order()
    assert order == tuple(REGISTRY)
    assert order[0] == "Gradient descent"


def test_configurations_follow_their_class_and_first_appearance():
    methods = [Unregistered(), GradientDescent(Constant(0.1)), GradientDescent(Armijo())]
    methods.append(GradientDescent(Constant(0.1)))  # repeat: keeps its first slot
    order = method_order(methods)
    n = len(REGISTRY)
    assert order[:n] == tuple(REGISTRY)
    assert order[n:] == ("GD (constant α=0.1)", "GD (Armijo)", "outsider")


def test_registry_palette_gives_distinct_styles_to_every_method():
    methods = [GradientDescent(s) for s in (Armijo(), Constant(0.1), ExactQuadratic())]
    palette = registry_palette([Unregistered(), *methods])
    names = palette.order
    styles = [palette.style(name) for name in names]
    assert len(set(styles)) == len(styles)
    assert len({s.color for s in styles}) == len(styles)  # ≤ 8 names: distinct colors


def test_order_is_the_same_in_a_fresh_process():
    code = (
        "from infimum.bench import method_order\n"
        "from infimum.methods import GradientDescent\n"
        "from infimum.methods.components.stepsize import Armijo, Constant\n"
        "print(method_order([GradientDescent(Constant(0.1)), GradientDescent(Armijo())]))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    expected = method_order([GradientDescent(Constant(0.1)), GradientDescent(Armijo())])
    assert out.strip() == repr(expected)


def test_report_layer_still_does_not_import_core():
    code = (
        "import sys\n"
        "import infimum.report\n"
        "print(any(m == 'infimum.core' or m.startswith('infimum.core.') for m in sys.modules))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip() == "False"
