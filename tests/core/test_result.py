import numpy as np

from infimum.core import STANDARD_COLUMNS, Result, Status


def test_status_names_match_the_contract():
    assert [s.name for s in Status] == [
        "CONVERGED",
        "MAX_ITER",
        "BUDGET_EXHAUSTED",
        "LINESEARCH_FAILED",
        "NON_FINITE",
        "STEP_TOLERANCE",
    ]


def test_standard_columns_match_the_contract():
    assert STANDARD_COLUMNS == (
        "k",
        "f",
        "grad_norm",
        "step_norm",
        "alpha",
        "cost_total",
        "n_value",
        "n_grad",
        "n_hess",
        "time",
    )


def test_result_has_the_contract_fields():
    r = Result(
        x=np.zeros(2),
        f=0.0,
        status=Status.CONVERGED,
        n_iter=0,
        trace={},
        method="m",
        problem_id="p",
    )
    assert (r.f_star, r.x_star) == (None, None)
    assert {
        "x",
        "f",
        "status",
        "n_iter",
        "trace",
        "method",
        "problem_id",
        "f_star",
        "x_star",
    } <= set(vars(r))
