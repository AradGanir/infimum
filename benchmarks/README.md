# Canonical results (D10)

This folder holds the canonical record of infimum: which method runs on which
problem, and what it achieved. CI enforces it.

| Path | What |
|---|---|
| `canonical.toml` | The manifest: entries of (method config, problem id, starting point, protocol), plus the comparison tolerances. |
| `canonical/<entry>.json` | The record: one small summary per entry (status, iterations, f − f*, ‖∇f‖, total cost, oracle counts). No traces. |
| `problems.md` | The problem catalog: every registered problem family and every problem the manifest uses (id, n, source, x₀, f*, x*, tags, reference). Generated. |

## Rules

- Every registered method must appear in at least one entry, and every
  registered problem family must be used by at least one entry.
- Adding a method or a problem means adding an entry, regenerating, and
  committing the result. Any change to `canonical/` must be explained in the PR
  description (which entries changed and why).

## Commands

Run from the repository root:

```bash
uv run python -m infimum.bench.canonical record    # rerun the manifest, rewrite changed entries
uv run python -m infimum.bench.canonical catalog   # regenerate problems.md
uv run python -m infimum.bench.canonical check     # rerun and compare, as CI does
```

`record` keeps an entry's file when the fresh run matches it within the
tolerances, so regenerating on a different machine does not rewrite numbers that
only moved by rounding. `record --force` rewrites every file.

## How a rerun is compared with the record

Linux and macOS BLAS round differently, so numbers are never compared for
exact equality. The tolerances live in `canonical.toml` under `[tolerances]`:

- **Entry definition and status: exact.** A changed config, problem, start or
  protocol means the record must be regenerated.
- **Counts** (iterations, oracle calls, total cost): within 5 % or within
  3 iterations' worth (the recorded count divided by the recorded iterations),
  whichever is larger. A rounding difference can move the iteration at which a
  tolerance is crossed by an iteration or two; a real change in the method or
  the cost model moves counts by much more.
- **Values at the start and f\*** (no iterations involved): relative 1e-5, which
  covers the six significant digits stored.
- **Final f − f\* and ‖∇f‖**: within half a decade, after raising values below a
  rounding floor (1000 units of roundoff of max(1, |f\*|) for f − f\*, of
  max(1, ‖∇f(x₀)‖) for ‖∇f‖) to the floor. At termination these values depend
  on exactly which iteration crossed the tolerance, and f − f\* of a converged
  run often sits at the rounding level of f\*; what the check guards against is
  an order-of-magnitude change or a sign flip.
