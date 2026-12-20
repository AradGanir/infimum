"""Canonical results (D10): manifest, committed record, regression check, problem catalog.

The **manifest** (``benchmarks/canonical.toml``) lists entries of (method
config, problem id, starting point, protocol). The **record**
(``benchmarks/canonical/<entry>.json``) holds one small summary per entry:
status, iterations, f − f*, ‖∇f‖, total cost and oracle counts. The
**catalog** (``benchmarks/problems.md``) describes every registered problem.

Commands (run from the repository root)::

    uv run python -m infimum.bench.canonical record    # rerun, rewrite changed entries
    uv run python -m infimum.bench.canonical check     # rerun, compare with the record
    uv run python -m infimum.bench.canonical catalog   # regenerate the problem catalog

``record`` keeps an entry's file when the fresh run matches it within the
manifest's tolerances, so regenerating on another platform does not churn
the diff; ``record --force`` rewrites every file.

Comparison rules (tolerances are set in the manifest's ``[tolerances]``):

* the entry definition (method config, problem, start, protocol) and the
  status must match exactly;
* counts (iterations, oracle calls, total cost) may differ by
  ``count_rtol`` relative, or by ``count_slack_iterations`` iterations'
  worth (the recorded count divided by the recorded iterations), whichever
  is larger;
* quantities at the starting point and ``f*`` (no iteration involved) must
  agree to ``start_rtol``;
* the final ``f − f*`` and ``‖∇f‖`` must agree to ``log10_atol`` decades,
  after values below a rounding floor (``floor_ulps`` units of roundoff of
  ``max(1, |f*|)`` for ``f − f*``, of ``max(1, ‖∇f(x₀)‖)`` for ``‖∇f‖``)
  are raised to that floor; above the floor their signs must agree.
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from infimum.core import Budget, Capability, Tolerances, run
from infimum.methods import REGISTRY, Method, config_to_dict, method_from_dict
from infimum.problems import PROBLEM_REGISTRY, get_problem, parse_problem_id

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised on the Python 3.9 CI job
    import tomli as tomllib

__all__ = [
    "DEFAULT_MANIFEST",
    "Entry",
    "Manifest",
    "Protocol",
    "RecordTolerances",
    "catalog",
    "check",
    "compare",
    "load_manifest",
    "main",
    "record",
    "summarize",
]

#: The repository's manifest (this module lives in ``infimum/bench/``).
DEFAULT_MANIFEST = Path(__file__).resolve().parents[2] / "benchmarks" / "canonical.toml"

_EPS = float(np.finfo(np.float64).eps)
_NAME = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
_COUNTS = ("n_iter", "n_value", "n_grad", "n_hess", "cost_total")
_START = ("f_star", "f0", "grad_norm0")
_SIGNIFICANT = 6  # digits stored for floats: tolerances are far looser


@dataclass(frozen=True)
class Protocol:
    """Stopping tolerances, budget and seed of a manifest entry.

    Mirrors the current :class:`~infimum.core.Tolerances` (absolute
    ``gtol``) and :class:`~infimum.core.Budget`; it switches to the D11
    stopping tests when they land.
    """

    gtol: float = 1e-6
    max_iter: int = 1000
    max_cost: int | None = None
    max_calls: int | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        self.tolerances()  # validate
        self.budget()

    def tolerances(self) -> Tolerances:
        return Tolerances(gtol=self.gtol, max_iter=self.max_iter)

    def budget(self) -> Budget:
        return Budget(max_cost=self.max_cost, max_calls=self.max_calls)

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in dataclasses.asdict(self).items() if v is not None}


@dataclass(frozen=True)
class RecordTolerances:
    """How closely a rerun must match the record (see the module docstring)."""

    count_rtol: float = 0.05
    count_slack_iterations: float = 3.0
    start_rtol: float = 1e-5
    log10_atol: float = 0.5
    floor_ulps: float = 1000.0


@dataclass(frozen=True)
class Entry:
    """One manifest entry.

    Attributes:
        name: Unique name, also the record's file name (``<name>.json``).
        method: The method configuration.
        problem_id: Registered problem id.
        x0: Starting point, or ``None`` for the problem's standard one.
        protocol_name: Name of the protocol in the manifest.
        protocol: The protocol itself.
    """

    name: str
    method: Method
    problem_id: str
    x0: tuple[float, ...] | None
    protocol_name: str
    protocol: Protocol


@dataclass(frozen=True)
class Manifest:
    """A parsed manifest: entries, tolerances and the paths derived from it."""

    path: Path
    entries: tuple[Entry, ...]
    tolerances: RecordTolerances

    @property
    def record_dir(self) -> Path:
        return self.path.parent / "canonical"

    @property
    def catalog_path(self) -> Path:
        return self.path.parent / "problems.md"


# -- manifest ------------------------------------------------------------------


def load_manifest(path: str | Path = DEFAULT_MANIFEST) -> Manifest:
    """Parse and validate a manifest.

    Raises:
        ValueError: On a malformed or duplicate entry, an unknown protocol,
            a problem id that does not resolve, or an incompatible start.
    """
    path = Path(path)
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    unknown = sorted(set(data) - {"tolerances", "protocols", "entries"})
    if unknown:
        raise ValueError(f"{path}: unknown top-level keys {unknown}")
    tolerances = RecordTolerances(**data.get("tolerances", {}))
    protocols = {name: Protocol(**spec) for name, spec in data.get("protocols", {}).items()}
    entries: list[Entry] = []
    seen: set[str] = set()
    for raw in data.get("entries", []):
        raw = dict(raw)
        name = raw.pop("name", None)
        if not isinstance(name, str) or not _NAME.match(name):
            raise ValueError(f"{path}: entry name {name!r} must match {_NAME.pattern}")
        if name in seen:
            raise ValueError(f"{path}: duplicate entry name {name!r}")
        seen.add(name)
        protocol_name = raw.pop("protocol", "default")
        if protocol_name not in protocols:
            raise ValueError(f"{path}: entry {name!r} uses unknown protocol {protocol_name!r}")
        problem_id = raw.pop("problem")
        problem = get_problem(problem_id)
        x0 = raw.pop("x0", "standard")
        if x0 == "standard":
            x0 = None
        else:
            x0 = tuple(float(v) for v in x0)
            if len(x0) != problem.n:
                raise ValueError(f"{path}: entry {name!r} has x0 of length {len(x0)}")
        method = method_from_dict(raw.pop("method"))
        if raw:
            raise ValueError(f"{path}: entry {name!r} has unknown keys {sorted(raw)}")
        entries.append(Entry(name, method, problem_id, x0, protocol_name, protocols[protocol_name]))
    return Manifest(path=path, entries=tuple(entries), tolerances=tolerances)


# -- running -------------------------------------------------------------------


def _round(value: float) -> float:
    return float(f"{value:.{_SIGNIFICANT}g}")


def summarize(entry: Entry) -> dict[str, Any]:
    """Run an entry and return its record summary (a JSON-ready dict).

    Counts and final values are those of the last logged iterate. Floats are
    rounded to six significant digits.
    """
    problem = get_problem(entry.problem_id)
    p = entry.protocol
    result = run(
        entry.method,
        problem,
        x0=entry.x0,
        budget=p.budget(),
        tolerances=p.tolerances(),
        seed=p.seed,
    )
    t = result.trace
    if len(t["k"]) == 0:
        raise RuntimeError(f"{entry.name}: the method logged no iterate")
    f_star = problem.f_star
    f_gap = None if f_star is None else _round(result.f - f_star)
    return {
        "entry": entry.name,
        "method": result.method,
        "method_config": config_to_dict(entry.method),
        "problem": entry.problem_id,
        "x0": "standard" if entry.x0 is None else list(entry.x0),
        "protocol": p.to_dict(),
        "status": result.status.name,
        "n_iter": int(result.n_iter),
        "f_star": None if f_star is None else _round(f_star),
        "f0": _round(float(t["f"][0])),
        "grad_norm0": _round(float(t["grad_norm"][0])),
        "f_gap": f_gap,
        "grad_norm": _round(float(t["grad_norm"][-1])),
        "cost_total": int(t["cost_total"][-1]),
        "n_value": int(t["n_value"][-1]),
        "n_grad": int(t["n_grad"][-1]),
        "n_hess": int(t["n_hess"][-1]),
    }


# -- comparison ----------------------------------------------------------------


def compare(recorded: dict[str, Any], fresh: dict[str, Any], tol: RecordTolerances) -> list[str]:
    """Differences between a recorded summary and a fresh one beyond ``tol``."""
    out: list[str] = []
    for key in ("method_config", "problem", "x0", "protocol"):
        if recorded.get(key) != fresh.get(key):
            out.append(f"{key} changed: {recorded.get(key)!r} -> {fresh.get(key)!r} (rerun record)")
    if out:
        return out
    if recorded.get("status") != fresh.get("status"):
        out.append(f"status {recorded.get('status')} -> {fresh.get('status')}")
    iters = max(int(recorded["n_iter"]), 1)
    for key in _COUNTS:
        ref, new = int(recorded[key]), int(fresh[key])
        slack = max(tol.count_rtol * abs(ref), tol.count_slack_iterations * abs(ref) / iters)
        if abs(new - ref) > slack:
            out.append(f"{key} {ref} -> {new} (allowed ±{slack:.4g})")
    for key in _START:
        ref, new = recorded.get(key), fresh.get(key)
        if (ref is None) != (new is None) or (
            ref is not None and not math.isclose(ref, new, rel_tol=tol.start_rtol, abs_tol=0.0)
        ):
            out.append(f"{key} {ref!r} -> {new!r} (rtol {tol.start_rtol:g})")
    f_scale = max(1.0, abs(recorded["f_star"] or 0.0))
    g_scale = max(1.0, abs(recorded["grad_norm0"]))
    for key, scale in (("f_gap", f_scale), ("grad_norm", g_scale)):
        ref, new = recorded.get(key), fresh.get(key)
        if (ref is None) != (new is None):
            out.append(f"{key} {ref!r} -> {new!r}")
        elif ref is not None and not _close_log(ref, new, tol.floor_ulps * _EPS * scale, tol):
            out.append(f"{key} {ref:.6g} -> {new:.6g} (±{tol.log10_atol:g} decades)")
    return out


def _close_log(a: float, b: float, floor: float, tol: RecordTolerances) -> bool:
    if abs(a) > floor and abs(b) > floor and (a > 0) != (b > 0):
        return False
    la = math.log10(max(abs(a), floor))
    lb = math.log10(max(abs(b), floor))
    return abs(la - lb) <= tol.log10_atol


# -- record and check ----------------------------------------------------------


def _write(path: Path, summary: dict[str, Any]) -> None:
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def record(manifest: Manifest, force: bool = False) -> dict[str, list[str]]:
    """Rerun every entry and update the record.

    An entry's file is rewritten if it is missing, differs beyond the
    tolerances, or ``force`` is set; files of entries no longer in the
    manifest are deleted. Returns entry names by outcome
    (``written``, ``kept``, ``removed``).
    """
    out: dict[str, list[str]] = {"written": [], "kept": [], "removed": []}
    directory = manifest.record_dir
    directory.mkdir(parents=True, exist_ok=True)
    names = set()
    for entry in manifest.entries:
        names.add(entry.name)
        path = directory / f"{entry.name}.json"
        fresh = summarize(entry)
        if not force and path.exists() and not compare(_read(path), fresh, manifest.tolerances):
            out["kept"].append(entry.name)
            continue
        _write(path, fresh)
        out["written"].append(entry.name)
    for path in sorted(directory.glob("*.json")):
        if path.stem not in names:
            path.unlink()
            out["removed"].append(path.stem)
    return out


def check(manifest: Manifest) -> list[str]:
    """Rerun every entry and list every disagreement with the record."""
    out: list[str] = []
    directory = manifest.record_dir
    names = set()
    for entry in manifest.entries:
        names.add(entry.name)
        path = directory / f"{entry.name}.json"
        if not path.exists():
            out.append(f"{entry.name}: not recorded")
            continue
        fresh = summarize(entry)
        out += [f"{entry.name}: {d}" for d in compare(_read(path), fresh, manifest.tolerances)]
    for path in sorted(directory.glob("*.json")) if directory.exists() else ():
        if path.stem not in names:
            out.append(f"{path.stem}: recorded but not in the manifest")
    return out


def uncovered(manifest: Manifest) -> list[str]:
    """Registered methods and problem families that no entry uses (D10)."""
    methods = {type(e.method) for e in manifest.entries}
    families = {parse_problem_id(e.problem_id)[0] for e in manifest.entries}
    out = [f"method {name!r}" for name, cls in REGISTRY.items() if cls not in methods]
    out += [f"problem family {f!r}" for f in PROBLEM_REGISTRY if f not in families]
    return out


# -- catalog -------------------------------------------------------------------


def _num(v: float) -> str:
    return f"{v:.6g}"


def _vector(x: np.ndarray | None) -> str:
    if x is None:
        return "unknown"
    if x.size <= 10:
        return "(" + ", ".join(_num(float(v)) for v in x) + ")"
    if np.all(x == x[0]):
        return f"all {_num(float(x[0]))}"
    return f"generated, ‖·‖₂ = {_num(float(np.linalg.norm(x)))}"


def _capabilities(caps: Capability) -> str:
    names = [c.name for c in Capability if c.value and (caps & c) == c and c.name]
    return ", ".join(n.lower() for n in names)


def _source(cls: type) -> str:
    """Repository path of the module defining ``cls``."""
    return cls.__module__.replace(".", "/") + ".py"


def _summary_line(cls: type) -> str:
    doc = (inspect.getdoc(cls) or "").strip()
    first = doc.splitlines()[0] if doc else ""
    return first.replace("``", "`").replace("|", r"\|")


def catalog(manifest: Manifest) -> str:
    """The problem catalog as Markdown: every registered family and every
    instance used by the manifest (or the single problem of a family without
    parameters)."""
    lines = [
        "# Problem catalog",
        "",
        "Generated by `uv run python -m infimum.bench.canonical catalog`; do not edit by hand.",
        "CI checks that it is current.",
        "",
        "## Families",
        "",
        "| Family | Class | Parameters | Source | Summary |",
        "|---|---|---|---|---|",
    ]
    ids = {e.problem_id for e in manifest.entries}
    for family in sorted(PROBLEM_REGISTRY):
        cls = PROBLEM_REGISTRY[family]
        params = [
            p.name if p.default is p.empty else f"{p.name}={p.default!r}"
            for p in list(inspect.signature(cls.__init__).parameters.values())[1:]
        ]
        if not params:
            ids.add(family)
        source = f"[`{_source(cls)}`](../{_source(cls)})"
        summary = _summary_line(cls)
        lines.append(
            f"| `{family}` | `{cls.__name__}` | {', '.join(params) or '—'} | {source} | {summary} |"
        )
    lines += [
        "",
        "## Problems",
        "",
        "| Id | n | Source | x₀ | f* | x* | Capabilities | Tags | Reference |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for pid in sorted(ids):
        p = get_problem(pid)
        f_star = "unknown" if p.f_star is None else _num(p.f_star)
        tags = ", ".join(sorted(p.tags)) or "—"
        source = f"[`{type(p).__name__}`](../{_source(type(p))})"
        lines.append(
            f"| `{pid}` | {p.n} | {source} | {_vector(p.x0)} | {f_star} | {_vector(p.x_star)} "
            f"| {_capabilities(p.capabilities)} | {tags} | {p.reference or '—'} |"
        )
    return "\n".join(lines) + "\n"


# -- command line --------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; see the module docstring."""
    parser = argparse.ArgumentParser(prog="python -m infimum.bench.canonical")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record", help="rerun the manifest and update the record")
    rec.add_argument("--force", action="store_true", help="rewrite every entry's file")
    sub.add_parser("check", help="rerun the manifest and compare with the record")
    cat = sub.add_parser("catalog", help="regenerate the problem catalog")
    cat.add_argument("--check", action="store_true", help="fail if the catalog is stale")
    args = parser.parse_args(argv)
    manifest = load_manifest(args.manifest)

    missing = uncovered(manifest)
    if missing:
        print("not covered by any manifest entry: " + "; ".join(missing), file=sys.stderr)
    if args.command == "record":
        outcome = record(manifest, force=args.force)
        for key, names in outcome.items():
            for name in names:
                print(f"{key:8} {name}")
        return 1 if missing else 0
    if args.command == "check":
        problems = check(manifest)
        for line in problems:
            print(line, file=sys.stderr)
        if not problems:
            print(f"{len(manifest.entries)} entries match the record")
        return 1 if problems or missing else 0
    text = catalog(manifest)
    path = manifest.catalog_path
    if args.check:
        current = path.read_text(encoding="utf-8") if path.exists() else ""
        if current != text:
            print(f"{path} is stale; run the catalog command", file=sys.stderr)
            return 1
        return 0
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
