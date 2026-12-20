import json
from dataclasses import dataclass

import pytest
from hypothesis import given
from hypothesis import strategies as st

from infimum.core import Capability
from infimum.methods import (
    REGISTRY,
    GradientDescent,
    LineSearchDescent,
    Method,
    MethodInfo,
    config_from_dict,
    config_to_dict,
    method_from_dict,
)
from infimum.methods.components.direction import SteepestDescent
from infimum.methods.components.stepsize import Armijo, Constant, ExactQuadratic, StrongWolfe

positive = st.floats(1e-300, 1e300, allow_nan=False, allow_infinity=False)
unit = st.floats(0.0, 1.0, exclude_min=True, exclude_max=True)
armijo = st.builds(Armijo, c1=unit, rho=unit, alpha0=positive, max_backtracks=st.integers(0, 10**6))


@st.composite
def strong_wolfe(draw):
    c1 = draw(st.floats(1e-8, 0.5, exclude_max=True))
    c2 = draw(st.floats(c1, 1.0, exclude_min=True, exclude_max=True))
    alpha_init = draw(st.floats(1e-8, 1e3))
    alpha_max = draw(st.floats(alpha_init, 1e12))
    return StrongWolfe(c1, c2, alpha_init, alpha_max, draw(st.integers(1, 10**4)))


steps = st.one_of(
    armijo, st.builds(Constant, alpha=positive), st.just(ExactQuadratic()), strong_wolfe()
)
directions = st.just(SteepestDescent())
methods = st.one_of(
    st.builds(GradientDescent, step=steps),
    st.builds(LineSearchDescent, direction=directions, step=steps),
)


@given(methods)
def test_method_round_trips_through_json(method):
    data = config_to_dict(method)
    again = json.loads(json.dumps(data))
    assert again == data
    restored = method_from_dict(again)
    assert type(restored) is type(method) and restored == method
    assert type(restored.step) is type(method.step)


@given(steps)
def test_step_size_round_trips(step):
    assert config_from_dict(config_to_dict(step)) == step


def test_dict_shape_and_defaults():
    assert config_to_dict(GradientDescent(Constant(0.5))) == {
        "type": "GradientDescent",
        "step": {"type": "Constant", "alpha": 0.5},
    }
    assert method_from_dict({"type": "GradientDescent"}) == GradientDescent()
    assert method_from_dict({"type": "GradientDescent", "step": {"type": "Armijo", "c1": 0.1}}) == (
        GradientDescent(Armijo(c1=0.1))
    )


def test_presets_leave_out_their_fixed_direction():
    data = config_to_dict(GradientDescent(StrongWolfe()))
    assert "direction" not in data and data["step"]["type"] == "StrongWolfe"
    with pytest.raises(TypeError):
        method_from_dict({"type": "GradientDescent", "direction": {"type": "SteepestDescent"}})


def test_line_search_loop_dict_shape():
    method = LineSearchDescent(SteepestDescent(), StrongWolfe(c2=0.1))
    data = config_to_dict(method)
    assert data["type"] == "LineSearchDescent"
    assert data["direction"] == {"type": "SteepestDescent"}
    assert data["step"]["c2"] == 0.1
    assert method_from_dict(data) == method
    with pytest.raises(TypeError):
        method_from_dict({"type": "SteepestDescent"})


def test_every_registered_method_serializes_with_defaults():
    for cls in REGISTRY.values():
        try:
            method = cls()
        except TypeError:
            pytest.skip(f"{cls.__name__} has required fields")
        assert method_from_dict(config_to_dict(method)) == method


def test_decoding_refuses_unknown_names_and_fields():
    with pytest.raises(KeyError):
        config_from_dict({"type": "os.system"})
    with pytest.raises(KeyError):
        config_from_dict({"step": {"type": "Armijo"}})
    with pytest.raises(TypeError):
        config_from_dict({"type": "Armijo", "c3": 1})
    with pytest.raises(TypeError):
        method_from_dict({"type": "Armijo"})
    with pytest.raises(TypeError):
        config_from_dict(["Armijo"])
    with pytest.raises(ValueError):
        config_from_dict({"type": "Armijo", "c1": 2.0})  # the class validates values


def test_unregistered_methods_do_not_serialize():
    @dataclass(frozen=True)
    class Toy(Method):
        info = MethodInfo(name="toy", category="t", requires=Capability.VALUE, reference="X")

    with pytest.raises(TypeError):
        config_to_dict(Toy())
