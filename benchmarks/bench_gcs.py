"""The flights of ``examples/helicopter_path.py`` against CVXPY with Clarabel.

Solves the same random chains of islands with

- the solver of pytenscalc, generated once: the time to set the values, solve and read the solution,
  and the time of the solve alone;
- CVXPY, with the centers and radii as parameters, so that it prepares the problem only once: the time
  of ``solve`` and, in it, the time that Clarabel reports.

The two must agree: on which chains can be flown, and on their time. Each comparison is made with the
same tolerance for both (``--tolerances``) on the gradient, the equalities and the duality gap. The
tests are not identical: Clarabel's are relative to the size of the problem's data and solution (its
gap may also be small in absolute value), and pytenscalc's are absolute.

Run from the repository root, alone on the computer (less than a minute)::

    uv run --group bench python benchmarks/bench_gcs.py OUTPUT_JSON [--sizes 5 10 20] [--chains 300]
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

import cvxpy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

import helicopter_path as example


def cvxpy_problem(k: int) -> tuple[cp.Problem, cp.Parameter, cp.Parameter]:
    """The problem of the example in CVXPY.

    Args:
        k (int): the number of islands of a chain.

    Returns:
        tuple[cp.Problem, cp.Parameter, cp.Parameter]: the problem, the centers and the radii.
    """
    centers, radii = cp.Parameter((k, 2)), cp.Parameter(k, nonneg=True)
    q, t = cp.Variable((k, 2)), cp.Variable(k - 1)
    arrive, leave = cp.Variable(k - 1), cp.Variable(k - 2)
    duration = cp.sum(leave - arrive[:-1]) / example.CHARGE_RATE + cp.sum(t)
    constraints = [
        cp.norm2(q - centers, axis=1) <= radii,
        cp.norm2(q[1:] - q[:-1], axis=1) <= example.SPEED * t,
        example.DISCHARGE_RATE * t[0] == 1 - arrive[0],
        example.DISCHARGE_RATE * t[1:] == leave - arrive[1:],
        arrive >= 0,
        leave >= arrive[:-1],
        leave <= 1,
    ]
    return cp.Problem(cp.Minimize(duration), constraints), centers, radii


def compare(k: int, chains: int, backend: str, tolerance: float) -> dict[str, Any]:
    """Solve the chains of ``k`` islands with both.

    Args:
        k (int): the number of islands of a chain.
        chains (int): how many chains.
        backend (str): the backend of pytenscalc.
        tolerance (float): of both solvers.

    Returns:
        dict[str, Any]: the counts, the largest difference of the durations and the median times.
    """
    centers, radii = example.make_map()
    paths = example.make_chains(centers, radii, k, chains)
    begin = time.perf_counter()
    names = ("gradient_tolerance", "equalities_tolerance", "gap_tolerance")
    ours = dict.fromkeys(names, tolerance)
    theirs = dict.fromkeys(("tol_gap_abs", "tol_gap_rel", "tol_feas"), tolerance)
    solver_class = example.build_solver(k, backend, verbose_level=0, **ours)
    build = time.perf_counter() - begin
    solver = solver_class()
    problem, centers_parameter, radii_parameter = cvxpy_problem(k)
    disagree, failed_cvxpy, solved, steps, differences = 0, 0, 0, [], [0.0]
    times: dict[str, list[float]] = {
        name: [] for name in ("pytenscalc", "pytenscalc_solve", "cvxpy", "clarabel")
    }
    for number, path in enumerate(paths):
        start = example.start(centers[path])
        begin = time.perf_counter()
        solver.set(centers=centers[path], radii=radii[path], **start)
        result = solver.solve(mu0=0.1)
        outputs = solver.get_outputs()
        whole = time.perf_counter() - begin
        begin = time.perf_counter()
        centers_parameter.value, radii_parameter.value = centers[path], radii[path]
        try:
            problem.solve(solver=cp.CLARABEL, **theirs)
            status = problem.status
        except cp.SolverError:
            status = "failed"
        whole_cvxpy = time.perf_counter() - begin
        failed_cvxpy += status == "failed"
        disagree += status != "failed" and result.success != (status == "optimal")
        if not result.success or status != "optimal":
            continue
        solved += 1
        differences.append(abs(float(outputs["duration"]) - float(problem.value)))
        steps.append(result.iterations)
        if number == 0:  # CVXPY prepares the problem in the first solve
            continue
        times["pytenscalc"].append(whole)
        times["pytenscalc_solve"].append(result.time)
        times["cvxpy"].append(whole_cvxpy)
        times["clarabel"].append(problem.solver_stats.solve_time)
    return {
        "islands": k,
        "tolerance": tolerance,
        "chains": len(paths),
        "solved": solved,
        "disagree": int(disagree),
        "failed_clarabel": failed_cvxpy,
        "largest_difference": max(differences),
        "newton_steps": float(np.median(steps)),
        "build_seconds": build,
        "microseconds": {name: 1e6 * float(np.median(value)) for name, value in times.items()},
    }


def main() -> None:
    """Compare every size, print a line for each, and save the results."""
    parser = argparse.ArgumentParser(description="Flights over islands, against CVXPY.")
    parser.add_argument("output", type=Path, help="JSON file of the results")
    parser.add_argument("--sizes", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--chains", type=int, default=300)
    parser.add_argument("--tolerances", type=float, nargs="+", default=[1e-5, 1e-8])
    parser.add_argument("--backend", default="c")
    arguments = parser.parse_args()
    results = []
    for k, tolerance in itertools.product(arguments.sizes, arguments.tolerances):
        row = compare(k, arguments.chains, arguments.backend, tolerance)
        results.append(row)
        micro = row["microseconds"]
        print(
            f"{k:3d} islands, tolerance {tolerance:g}: {row['solved']} of {row['chains']} "
            f"flown, {row['disagree']} disagree, "
            f"Clarabel failed {row['failed_clarabel']}, "
            f"difference {row['largest_difference']:.1e}; us: pytenscalc {micro['pytenscalc']:.0f} "
            f"(solve {micro['pytenscalc_solve']:.0f}), CVXPY {micro['cvxpy']:.0f} "
            f"(Clarabel {micro['clarabel']:.0f})",
            flush=True,
        )
    saved = {"backend": arguments.backend, "results": results}
    arguments.output.write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
