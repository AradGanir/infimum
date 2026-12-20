"""Canonical results (D10): coverage, regression against the record, catalog."""

import json
import shutil
import textwrap

import pytest

from infimum.bench import canonical
from infimum.bench.canonical import (
    RecordTolerances,
    catalog,
    check,
    compare,
    load_manifest,
    record,
    summarize,
    uncovered,
)
from infimum.problems import (
    PROBLEM_REGISTRY,
    get_problem,
    parse_problem_id,
    problem_from_dict,
    problem_params,
    problem_to_dict,
)

MANIFEST = load_manifest()
TOL = MANIFEST.tolerances


# -- the repository's record ---------------------------------------------------


def test_every_registered_method_and_problem_is_covered():
    assert uncovered(MANIFEST) == [], (
        "add manifest entries in benchmarks/canonical.toml, then run "
        "`uv run python -m infimum.bench.canonical record`"
    )


def test_record_matches_a_fresh_run():
    differences = check(MANIFEST)
    assert differences == [], (
        "the canonical record disagrees with a fresh run; if the change is intended, run "
        "`uv run python -m infimum.bench.canonical record` and explain it in the PR:\n"
        + "\n".join(differences)
    )


def test_catalog_is_current():
    assert MANIFEST.catalog_path.read_text(encoding="utf-8") == catalog(MANIFEST), (
        "run `uv run python -m infimum.bench.canonical catalog`"
    )


@pytest.mark.parametrize("family", sorted(PROBLEM_REGISTRY))
def test_registered_problems_round_trip(family):
    """Contract: a family's instances expose their parameters and rebuild from them."""
    for pid in sorted({e.problem_id for e in MANIFEST.entries}):
        if parse_problem_id(pid)[0] == family:
            p = get_problem(pid)
            assert problem_params(p) == parse_problem_id(pid)[1]
            assert problem_from_dict(problem_to_dict(p)).id == pid
            return
    pytest.fail(f"no manifest entry uses {family}")


# -- comparison rules ----------------------------------------------------------

BASE = {
    "method_config": {"type": "GradientDescent"},
    "problem": "p",
    "x0": "standard",
    "protocol": {"gtol": 1e-6},
    "status": "CONVERGED",
    "n_iter": 100,
    "n_value": 300,
    "n_grad": 101,
    "n_hess": 0,
    "cost_total": 10_000,
    "f_star": -50.0,
    "f0": 10.0,
    "grad_norm0": 100.0,
    "f_gap": 1e-9,
    "grad_norm": 9e-7,
}


def changed(**kw):
    return {**BASE, **kw}


def test_identical_summaries_match():
    assert compare(BASE, dict(BASE), TOL) == []


def test_status_must_match_exactly():
    assert any("status" in d for d in compare(BASE, changed(status="MAX_ITER"), TOL))


def test_definition_change_requires_a_rerun():
    assert "rerun" in compare(BASE, changed(protocol={"gtol": 1e-8}), TOL)[0]


def test_counts_allow_five_percent_or_three_iterations():
    tol = RecordTolerances()
    assert compare(BASE, changed(n_iter=105, cost_total=10_500), tol) == []
    assert compare(BASE, changed(n_iter=106), tol) != []
    small = changed(n_iter=10, n_value=30, n_grad=11, cost_total=1000)
    # 3 iterations' worth (30 %) beats 5 % on short runs.
    assert compare(small, {**small, "n_iter": 13, "cost_total": 1300}, tol) == []
    assert compare(small, {**small, "n_iter": 14}, tol) != []


def test_start_values_must_agree_closely():
    assert compare(BASE, changed(f0=10.00001), TOL) == []
    assert compare(BASE, changed(f0=10.01), TOL) != []
    assert compare(BASE, changed(f_star=None), TOL) != []


def test_final_values_compare_in_decades_above_a_rounding_floor():
    tol = RecordTolerances()
    assert compare(BASE, changed(grad_norm=3e-7), tol) == []
    assert compare(BASE, changed(grad_norm=2e-7), tol) != []
    assert compare(BASE, changed(f_gap=3e-9), tol) == []
    assert compare(BASE, changed(f_gap=1e-8), tol) != []
    # Below 1000 ulps of max(1, |f*|) = 50 (about 1.1e-11) values are noise.
    noisy = changed(f_gap=1e-13)
    assert compare(noisy, changed(f_gap=-5e-12), tol) == []
    assert compare(noisy, changed(f_gap=-1e-9), tol) != []


# -- manifest, record and command line on a temporary copy ---------------------

SMALL = """
[tolerances]
count_rtol = 0.05

[protocols.default]
gtol = 1e-6
max_iter = 500

[protocols.short]
max_iter = 3

[[entries]]
name = "a"
method = { type = "GradientDescent", step = { type = "ExactQuadratic" } }
problem = "quadratic/n5-kappa10-seed1"

[[entries]]
name = "b"
method = { type = "GradientDescent" }
problem = "mgh/rosenbrock"
x0 = [0.5, 0.5]
protocol = "short"
"""


@pytest.fixture
def small(tmp_path):
    path = tmp_path / "canonical.toml"
    path.write_text(SMALL, encoding="utf-8")
    return load_manifest(path)


def test_manifest_parses_defaults_and_overrides(small):
    a, b = small.entries
    assert a.x0 is None and a.protocol_name == "default" and a.protocol.max_iter == 500
    assert b.x0 == (0.5, 0.5) and b.protocol.max_iter == 3
    assert summarize(b)["status"] == "MAX_ITER" and summarize(b)["x0"] == [0.5, 0.5]


@pytest.mark.parametrize(
    "extra",
    [
        '[[entries]]\nname = "a"\nmethod = { type = "GradientDescent" }\n'
        'problem = "mgh/rosenbrock"',
        '[[entries]]\nname = "Bad Name"\nmethod = { type = "GradientDescent" }\n'
        'problem = "mgh/rosenbrock"',
        '[[entries]]\nname = "c"\nmethod = { type = "GradientDescent" }\n'
        'problem = "mgh/rosenbrock"\nprotocol = "nope"',
        '[[entries]]\nname = "c"\nmethod = { type = "GradientDescent" }\n'
        'problem = "mgh/rosenbrock"\nx0 = [1.0]',
        '[[entries]]\nname = "c"\nmethod = { type = "GradientDescent" }\n'
        'problem = "mgh/rosenbrock"\ncolour = 1',
        "[extra]\nkey = 1",
    ],
)
def test_malformed_manifests_are_refused(tmp_path, extra):
    path = tmp_path / "canonical.toml"
    path.write_text(SMALL + "\n" + textwrap.dedent(extra) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_manifest(path)


def test_record_keeps_matching_files_and_removes_stale_ones(small):
    assert record(small)["written"] == ["a", "b"]
    assert check(small) == []
    path = small.record_dir / "a.json"
    data = json.loads(path.read_text())
    data["n_iter"] += 1  # within tolerance: kept as is
    path.write_text(json.dumps(data))
    stale = small.record_dir / "old.json"
    stale.write_text("{}")
    outcome = record(small)
    assert outcome == {"written": [], "kept": ["a", "b"], "removed": ["old"]}
    assert json.loads(path.read_text())["n_iter"] == data["n_iter"]
    assert record(small, force=True)["written"] == ["a", "b"]


def test_check_reports_missing_extra_and_changed_entries(small):
    record(small)
    (small.record_dir / "b.json").unlink()
    (small.record_dir / "zombie.json").write_text("{}")
    path = small.record_dir / "a.json"
    data = json.loads(path.read_text())
    data["status"] = "MAX_ITER"
    path.write_text(json.dumps(data))
    problems = check(small)
    assert any(p.startswith("a: status") for p in problems)
    assert "b: not recorded" in problems
    assert "zombie: recorded but not in the manifest" in problems


def test_command_line(small, capsys):
    m = ["--manifest", str(small.path)]
    # The small manifest covers every registered family and method on main;
    # coverage is still reported, but tested separately above.
    record_code = canonical.main([*m, "record"])
    assert canonical.main([*m, "check"]) == record_code
    assert canonical.main([*m, "catalog", "--check"]) == 1
    assert canonical.main([*m, "catalog"]) == 0
    assert canonical.main([*m, "catalog", "--check"]) == 0
    shutil.rmtree(small.record_dir)
    assert canonical.main([*m, "check"]) == 1
    capsys.readouterr()
