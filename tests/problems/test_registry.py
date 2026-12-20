import json

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from infimum.core import Capability, Problem
from infimum.problems import (
    PROBLEM_REGISTRY,
    ConvexQuadratic,
    Rosenbrock,
    format_problem_id,
    get_problem,
    parse_problem_id,
    problem_from_dict,
    problem_params,
    problem_to_dict,
    register_problem,
)


def test_existing_problems_are_registered():
    assert PROBLEM_REGISTRY["mgh/rosenbrock"] is Rosenbrock
    assert PROBLEM_REGISTRY["quadratic"] is ConvexQuadratic


def test_fixed_problem_id_is_the_family():
    p = get_problem("mgh/rosenbrock")
    assert isinstance(p, Rosenbrock) and p.id == "mgh/rosenbrock"
    assert problem_to_dict(p) == {"type": "mgh/rosenbrock"}
    assert parse_problem_id("mgh/rosenbrock") == ("mgh/rosenbrock", {})


def test_parameterized_id_matches_the_problem_id():
    p = get_problem("quadratic/n100-kappa1000-seed0")
    assert p.id == ConvexQuadratic(100, 1000.0, seed=0).id
    assert problem_params(p) == {"n": 100, "kappa": 1000.0, "seed": 0}
    assert np.array_equal(p.A, ConvexQuadratic(100, 1000.0, seed=0).A)


def test_float_parameters_with_exponents_parse():
    family, params = parse_problem_id("quadratic/n3-kappa1e+06-seed2")
    assert family == "quadratic" and params == {"n": 3, "kappa": 1e6, "seed": 2}


@pytest.mark.parametrize(
    "bad, error",
    [
        ("nope/thing", KeyError),
        ("quadratic", KeyError),
        ("quadratic/n3-seed2", ValueError),
        ("quadratic/nX-kappa10-seed0", ValueError),
        ("mgh/rosenbrock/n2", ValueError),
    ],
)
def test_malformed_ids_are_refused(bad, error):
    with pytest.raises(error):
        get_problem(bad)


def test_ids_that_do_not_round_trip_are_refused():
    # 1234567 prints as 1.23457e+06 with :g, so the parsed problem differs.
    with pytest.raises(ValueError):
        get_problem("quadratic/n3-kappa1234567-seed0")
    # Leading zeros parse as the same int but the id is not canonical.
    with pytest.raises(ValueError):
        get_problem("quadratic/n03-kappa10-seed0")


@given(
    n=st.integers(2, 12),
    kappa=st.floats(1.0, 1e8, allow_nan=False, allow_infinity=False),
    seed=st.integers(0, 2**31 - 1),
)
def test_quadratic_dict_round_trip(n, kappa, seed):
    p = ConvexQuadratic(n, kappa, seed=seed)
    data = json.loads(json.dumps(problem_to_dict(p)))
    q = problem_from_dict(data)
    assert q.id == p.id and q.kappa == p.kappa
    assert np.array_equal(q.A, p.A) and np.array_equal(q.b, p.b)


@given(n=st.integers(2, 12), kappa=st.sampled_from([1.0, 10.0, 1e3, 2.5, 1e-3 + 1]))
def test_quadratic_id_round_trip(n, kappa):
    p = ConvexQuadratic(n, kappa, seed=n)
    assert format_problem_id("quadratic", problem_params(p)) == p.id
    q = get_problem(p.id)
    assert np.array_equal(q.A, p.A)


def test_from_dict_defaults_and_validation():
    assert problem_from_dict({"type": "quadratic", "n": 3, "kappa": 10}).id == (
        "quadratic/n3-kappa10-seed0"
    )
    with pytest.raises(TypeError):
        problem_from_dict({"type": "quadratic", "n": 3, "kappa": 10, "colour": 1})
    with pytest.raises(TypeError):
        problem_from_dict({"type": "quadratic", "n": 3.5, "kappa": 10})
    with pytest.raises(KeyError):
        problem_from_dict({"type": "unknown"})


class _Toy(Problem):
    def __init__(self, n: int = 2) -> None:
        self.n_param = n
        super().__init__(id=f"toy/n{n}", n=n, x0=np.zeros(n), capabilities=Capability.VALUE)


def test_register_validates_the_class():
    with pytest.raises(ValueError):
        register_problem("Bad Family")
    with pytest.raises(TypeError):
        register_problem("toy-not-problem")(int)

    class Untyped(_Toy):
        def __init__(self, n=2):
            super().__init__(n)

    with pytest.raises(TypeError):
        register_problem("toy-untyped")(Untyped)
    with pytest.raises(ValueError):
        register_problem("quadratic")(_Toy)
    assert PROBLEM_REGISTRY["quadratic"] is ConvexQuadratic


def test_unregistered_problems_do_not_serialize():
    with pytest.raises(ValueError):
        problem_to_dict(_Toy())
