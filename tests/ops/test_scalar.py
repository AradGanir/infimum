import numpy as np
import pytest

from infimum import ops


@pytest.mark.parametrize(("op", "name"), [(ops.mul, "mul"), (ops.div, "div")])
def test_scalar_op_costs_one(op, name):
    with ops.Ledger() as ledger:
        op(3.0, 4.0)
        op(np.float32(1.5), 2)
    assert dict(ledger.long_ops) == {name: 2}
    assert dict(ledger.calls) == {name: 2}
    assert ledger.total == 2
    assert ledger.total_sqrts == 0


def test_scalar_ops_match_float64_arithmetic():
    a, b = 0.1, 3.0
    assert ops.mul(a, b) == np.float64(a) * np.float64(b)
    assert ops.div(a, b) == np.float64(a) / np.float64(b)
    assert isinstance(ops.mul(2, 3), np.float64)
    assert isinstance(ops.div(True, 4), np.float64)


def test_div_by_zero_is_ieee():
    with np.errstate(divide="ignore", invalid="ignore"):
        assert ops.div(1.0, 0.0) == np.inf
        assert np.isnan(ops.div(0.0, 0.0))


@pytest.mark.parametrize("op", [ops.mul, ops.div])
def test_scalar_ops_reject_arrays_and_record_nothing(op):
    name = op.__name__
    with ops.Ledger() as ledger:
        with pytest.raises(ValueError, match=f"{name}: a must be a scalar"):
            op(np.ones(2), 1.0)
        with pytest.raises(ValueError, match=f"{name}: b must be a scalar"):
            op(1.0, np.ones(1))
        with pytest.raises(TypeError, match=f"{name}: a must be real numeric"):
            op(1j, 1.0)
    assert ledger.total == 0
