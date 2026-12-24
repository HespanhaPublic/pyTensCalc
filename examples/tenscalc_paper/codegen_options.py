"""How the options of the C code generation change the code size and the solve time.

This is the counterpart, on the examples of the TensCalc paper, of the paper's studies of the
compiler's optimization flags, of ``maxInstructionsPerFunction`` and of ``minInstructions4loop``
(its ``makeAllFigures.m``). The paper's options map to pytenscalc's as follows
(:class:`tc.OptimizeOptions`):

- the compiler's optimization (``compilerOptimization``: ``-O0`` to ``-Ofast``, default
  ``-Ofast`` in the paper's figures): ``c_flags``, default ``-O1``;
- ``maxInstructionsPerFunction`` (50, 100, 200; default 100): ``c_max_operands_per_function``,
  which counts the operands that a C function reads rather than its instructions (default 300);
- ``minInstructions4loop`` (10, 50, 100; default 50), with ``-Ofast`` and ``-Os``:
  ``c_min_instructions_for_loop`` (default 8; 0 writes no loops).

For each problem, size and variant, the script builds the solver in a fresh folder (``c`` backend)
and measures, as ``scaling.py``: the build time, the sizes of the C source and of the library, and
the solves of random instances (until ``--repeats`` solves or ``--seconds`` have passed, the first
3 left out). For the solves, it reports the median time, the median time per Newton step, the mean
Newton steps and the failures.

With ``--paper FOLDER``, the paper's measurements of the same variants are read from its ``.mat``
files (``<script>_<flag>_LDL1_sm0_umf0_lp<loop>_in<function>.mat``).

Run from the repository root with::

    uv run python examples/tenscalc_paper/codegen_options.py OUTPUT_FOLDER
        [--problems lasso svm ...] [--sizes 63 398] [--studies flags functions loops]
        [--repeats 10000] [--seconds 10] [--paper FOLDER]

It writes ``OUTPUT_FOLDER/codegen_options.json`` (updated after each build, and resumed: the
variants already measured are skipped) and prints a table per study.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from scaling import PROBLEMS, Problem

PAPER_PROBLEMS = [
    "lasso",
    "svm",
    "hougen_watson",
    "localization",
    "mpc_arx",
    "mpcmhe_arx",
    "mpcmhe_arx_minmax",
]
# study -> variants: the options changed, and the paper's flag, loop and function sizes
FLAGS = ["-O0", "-O1", "-O2", "-O3", "-Os", "-Ofast"]
STUDIES: dict[str, list[dict[str, Any]]] = {
    "flags": [{"c_flags": [flag]} for flag in FLAGS],
    "functions": [{"c_max_operands_per_function": n} for n in (50, 100, 200, 300, 1000)],
    "loops": [
        {"c_flags": [flag], "c_min_instructions_for_loop": n}
        for flag in ("-O1", "-Os")
        for n in (0, 8, 10, 50, 100)
    ],
}
# the paper's variant of each of ours, as (flag, minInstructions4loop, maxInstructionsPerFunction)
PAPER_DEFAULTS = ("Ofast", 50, 100)


def variant_key(variant: dict[str, Any]) -> str:
    """A name of a variant, for the results: its options, sorted."""
    return ", ".join(f"{name}={value}" for name, value in sorted(variant.items())) or "defaults"


def paper_variant(study: str, variant: dict[str, Any]) -> tuple[str, int, int] | None:
    """The paper's variant that matches one of ours, or None."""
    flag, loop, function = PAPER_DEFAULTS
    if study == "flags":
        return variant["c_flags"][0][1:], loop, function
    if study == "functions":
        n = variant["c_max_operands_per_function"]
        return (flag, loop, n) if n in (50, 100, 200) else None
    n = variant["c_min_instructions_for_loop"]
    paper_flag = {"-O1": "Ofast", "-Os": "Os"}[variant["c_flags"][0]]
    return (paper_flag, loop if n == 0 else n, function) if n in (10, 50, 100) else None


def build(problem: Problem, N: int, variant: dict[str, Any], folder: Path) -> type:
    """The solver class of a problem, size and variant of the options, generated in ``folder``."""
    changes = {name: tuple(v) if isinstance(v, list) else v for name, v in variant.items()}
    options = dataclasses.replace(problem.module.OPTIONS, **changes)
    keywords: dict[str, Any] = {"backend": "c", "folder": folder, "options": options}
    if problem.formulation is not None:
        keywords["formulation"] = problem.formulation
    return problem.module.build(N, classname=f"{problem.name}_{N}", **keywords)


def measure(
    problem: Problem, N: int, variant: dict[str, Any], repeats: int, seconds: float
) -> dict[str, Any]:
    """The measurements of one problem, size and variant."""
    row: dict[str, Any] = {"N": N, "variant": variant}
    with tempfile.TemporaryDirectory() as folder:
        start = time.perf_counter()
        Solver = build(problem, N, variant, Path(folder))
        row["build_time"] = time.perf_counter() - start
        sources = list(Path(folder).rglob("*.c"))
        libraries = [p for s in ("*.so", "*.dylib", "*.dll") for p in Path(folder).rglob(s)]
        row["source_bytes"] = sum(p.stat().st_size for p in sources)
        row["library_bytes"] = sum(p.stat().st_size for p in libraries)
        solver = Solver()
        problem.set_fixed(solver)
        run = common.run_instances(
            solver,
            problem.instance_setter(N),
            np.random.default_rng(0),
            repeats,
            seconds,
            initial_regularization=problem.initial_regularization,
        )
    kept = [
        k
        for k in range(common.IGNORE_FIRST, len(run.reasons))
        if run.reasons[k] == 0 and run.iterations[k] > 0
    ]
    row["solves"] = len(run.reasons)
    row["failures"] = run.failures
    row["median_time"] = run.median_time
    row["median_step_time"] = (
        statistics.median(run.times[k] / run.iterations[k] for k in kept) if kept else None
    )
    row["mean_iterations"] = run.mean_iterations
    return row


def paper_row(folder: Path, script: str, variant: tuple[str, int, int], N: int) -> dict | None:
    """The paper's measurements of one variant at one size, or None."""
    import scipy.io

    flag, loop, function = variant
    path = folder / f"{script}_{flag}_LDL1_sm0_umf0_lp{loop}_in{function}.mat"
    if not path.exists():
        return None
    stats = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)["stats"]
    sizes = list(np.atleast_1d(stats.N))
    if N not in sizes:
        return None
    i = sizes.index(N)
    statistics_ = np.atleast_1d(stats.statistics)[i]
    status = np.atleast_1d(np.atleast_1d(stats.status)[i])
    return {
        "library_bytes": float(statistics_.createGateway.dFileSize),
        "build_time": float(statistics_.time.cmexCS),
        "median_time": float(np.atleast_1d(stats.medianTime)[i]),
        # TensCalc's iter counts the last test of the exit conditions (see scaling.py)
        "mean_iterations": float(np.atleast_1d(stats.meanIter)[i]) - 1,
        "solves": int(status.size),
        "failures": int(np.count_nonzero(status)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="folder of codegen_options.json")
    parser.add_argument("--problems", nargs="+", choices=PAPER_PROBLEMS, default=PAPER_PROBLEMS)
    parser.add_argument("--sizes", nargs="+", type=int, default=[63, 398])
    parser.add_argument("--studies", nargs="+", choices=list(STUDIES), default=list(STUDIES))
    parser.add_argument("--repeats", type=int, default=10000, help="most solves per build")
    parser.add_argument("--seconds", type=float, default=10.0, help="time limit of the solves")
    parser.add_argument("--paper", type=Path, help="folder of the paper's .mat files")
    arguments = parser.parse_args()

    arguments.output.mkdir(parents=True, exist_ok=True)
    path = arguments.output / "codegen_options.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    problems = results.setdefault("problems", {})
    for name in arguments.problems:
        problem = PROBLEMS[name]
        entry = problems.setdefault(name, {"script": problem.script, "rows": []})
        for N in arguments.sizes:
            for study in arguments.studies:
                for variant in STUDIES[study]:
                    key = variant_key(variant)
                    if any(r["N"] == N and variant_key(r["variant"]) == key for r in entry["rows"]):
                        row = next(
                            r
                            for r in entry["rows"]
                            if r["N"] == N and variant_key(r["variant"]) == key
                        )
                    else:
                        row = measure(problem, N, variant, arguments.repeats, arguments.seconds)
                        entry["rows"].append(row)
                    row.setdefault("studies", [])
                    if study not in row["studies"]:
                        row["studies"].append(study)
                    paper = paper_variant(study, variant)
                    if arguments.paper is not None and paper is not None:
                        row.setdefault("paper", {})[study] = {
                            "variant": list(paper),
                            **(paper_row(arguments.paper, problem.script, paper, N) or {}),
                        }
                    path.write_text(json.dumps(results, indent=1))
                    step = row["median_step_time"]
                    print(
                        f"{name} N = {N} {key}: built in {row['build_time']:.1f} s, "
                        f"{row['library_bytes'] / 1e3:.0f} kB, "
                        f"{1e6 * (step or float('nan')):.1f} us per step, "
                        f"{row['mean_iterations'] or float('nan'):.1f} steps, "
                        f"{row['failures']} of {row['solves']} failed",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
