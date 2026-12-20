import numpy as np
import pytest

from infimum.core import Capability, Problem

from .toys import Sphere


def test_metadata_is_stored_and_points_are_read_only_copies():
    x0 = np.array([1.0, 2.0, 3.0])
    p = Sphere(3, x0=x0)
    assert p.id == "toy/sphere-3"
    assert p.n == 3
    assert p.f_star == 0.0
    assert p.tags == frozenset({"convex"})
    assert p.capabilities == (
        Capability.VALUE | Capability.GRADIENT | Capability.HESSIAN | Capability.HVP
    )
    x0[0] = 100.0
    assert p.x0[0] == 1.0
    with pytest.raises(ValueError):
        p.x0[0] = 5.0
    with pytest.raises(ValueError):
        p.x_star[0] = 5.0


def test_integer_x0_is_converted_to_float64():
    p = Sphere(2, x0=[1, 2])
    assert p.x0.dtype == np.float64


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"id": ""}, ValueError),
        ({"n": 0}, ValueError),
        ({"n": True}, ValueError),
        ({"x0": [1.0, 2.0]}, ValueError),
        ({"x0": [1.0, np.nan, 0.0]}, ValueError),
        ({"x_star": [1.0]}, ValueError),
        ({"f_star": np.inf}, ValueError),
        ({"capabilities": 3}, TypeError),
    ],
)
def test_invalid_metadata_is_rejected(kwargs, error):
    args = {"id": "p", "n": 3, "x0": np.zeros(3), "capabilities": Capability.VALUE}
    args.update(kwargs)
    with pytest.raises(error):
        Problem(**args)


def test_base_oracles_are_not_implemented():
    p = Problem(id="p", n=1, x0=[0.0], capabilities=Capability.VALUE)
    for name in ("value", "grad", "hess"):
        with pytest.raises(NotImplementedError):
            getattr(p, name)(np.zeros(1))
    for name in ("value_cost", "grad_cost", "hess_cost"):
        with pytest.raises(NotImplementedError):
            getattr(p, name)()


def test_dense_hessian_provides_hvp_automatically():
    # D12: HESSIAN implies HVP; the default product forms the Hessian and does
    # one n × n matvec, and is charged exactly that: hess_cost() + n².
    p = Sphere(3)
    assert Capability.HVP in p.capabilities
    v = np.array([1.0, -2.0, 0.5])
    np.testing.assert_array_equal(p.hvp(np.ones(3), v), v)
    assert p.hvp_cost() == p.hess_cost() + 9
    assert Capability.HVP not in Sphere(3, hessian=False).capabilities


def test_hvp_can_be_declared_without_a_dense_hessian():
    class Diagonal(Problem):
        def __init__(self):
            super().__init__(
                id="toy/diag", n=2, x0=[1.0, 1.0], capabilities=Capability.VALUE | Capability.HVP
            )

        def hvp(self, x, v):
            return 2.0 * v

        def hvp_cost(self):
            return 2

    p = Diagonal()
    assert p.capabilities == Capability.VALUE | Capability.HVP
    np.testing.assert_array_equal(p.hvp(p.x0, np.ones(2)), [2.0, 2.0])
