"""The time of each Newton step of consecutive solves.

This is the counterpart of the paper's figure of the computation time of each iteration
(``plotIterations.m``, Section "Exploiting sparsity"), on the sparse formulation of its constrained
LQR (:mod:`lqr_sparsity`) with ``N = 100``.

The generated code keeps every value it computed, and recomputes only what depends on the values
that changed. The first iteration of the first solve computes everything, including what depends
only on the parameters that do not change between instances, and later solves reuse it. The paper
saw about 150 us for the first iteration of the first solve, 35 us for the first iteration of the
next ones and 25 us for the others.

The solver is built on the ``c`` backend with ``-D<CLASSNAME>_ITERATION_TIMES`` (option
``c_flags``), which makes the C loop record when each iteration starts
(:func:`pytenscalc.solvers.ipm_solver_c.iteration_times`). Each solve is a new random instance, as
in the paper.

The sequence of solves is repeated ``--repeats`` times, each time from a fresh instance of the
class (nothing computed yet), and the median of each interval is reported, so that other programs
running at the same time disturb the times less. The very first solve of the process, whose code
and data are not yet in the processor's caches, is reported apart.

Run from the repository root with::

    uv run python examples/tenscalc_paper/iteration_times.py OUTPUT_FOLDER [--size 100]
        [--solves 4] [--repeats 20] [--paper FOLDER]

It writes ``OUTPUT_FOLDER/iteration_times.json``; with ``--paper``, the folder of the paper's
MATLAB scripts, the paper's times (from ``plotIterations.m``) are added to it.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

import pytenscalc as tc

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lqr_sparsity

from pytenscalc.solvers.ipm_solver_c import iteration_times

FORMULATION = "sparse"


def paper_times(folder: Path) -> list[list[float]] | None:
    """The paper's times of each iteration (microseconds), one list per solve, or None."""
    path = folder / "plotIterations.m"
    if not path.exists():
        return None
    text = path.read_text()
    start = text.find("times=[")  # the first array: the sparse LQR's (the default)
    end = text.find("]", start)
    if start < 0 or end < 0:
        return None
    rows = []
    for block in text[start + len("times=[") : end].split(";"):
        values = [float(v) for v in re.findall(r"\d+\.\d+", block)]
        if values:
            rows.append(values)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="folder of iteration_times.json")
    parser.add_argument("--size", type=int, default=100, help="horizon N (default 100)")
    parser.add_argument("--solves", type=int, default=4, help="consecutive solves (default 4)")
    parser.add_argument(
        "--repeats", type=int, default=20, help="repetitions, each from a fresh instance"
    )
    parser.add_argument("--paper", type=Path, help="folder of the paper's MATLAB scripts")
    arguments = parser.parse_args()

    N = arguments.size
    classname = f"lqr_{FORMULATION}_{N}_timed"
    options = dataclasses.replace(
        lqr_sparsity.OPTIONS, c_flags=("-O1", f"-D{classname.upper()}_ITERATION_TIMES")
    )
    keywords: dict[str, Any] = {"mu0": 1.0, "max_iter": 100}
    add_eye = lqr_sparsity.INITIAL_REGULARIZATION[FORMULATION]
    if add_eye is not None:
        keywords["initial_regularization"] = add_eye
    results: dict[str, Any] = {
        "N": N,
        "formulation": FORMULATION,
        "repeats": arguments.repeats,
        "solves": [],
    }
    # runs[r][k]: the intervals of solve k of repetition r (microseconds): the initialization,
    # each Newton step and the last test of the exit conditions
    runs: list[list[list[float]]] = []
    solves_done: list[tuple[int, int]] = []
    with tempfile.TemporaryDirectory() as folder:
        Solver = lqr_sparsity.build(
            N, FORMULATION, backend="c", folder=folder, options=options, classname=classname
        )
        for _ in range(arguments.repeats):
            solver = Solver()  # a fresh state: nothing computed yet
            run = []
            solves_done = []
            for k in range(arguments.solves):
                lqr_sparsity.set_instance(solver, np.random.default_rng(k), N, FORMULATION)
                result = solver.solve(**keywords)
                stamps = iteration_times(solver)
                run.append([1e6 * t for t in np.diff(stamps)])
                solves_done.append((int(result.reason), result.iterations))
            runs.append(run)
    # the first solve of the first repetition: the first in the process (cold caches, code and
    # data not yet in memory), which the medians leave out
    cold = runs[0][0]
    results["cold_first_solve"] = {
        "initialization_us": cold[0],
        "steps_us": cold[1 : 1 + solves_done[0][1]],
    }
    print(
        f"first solve in the process: initialization {cold[0]:.1f} us, steps (us): "
        + " ".join(f"{t:.1f}" for t in cold[1 : 1 + solves_done[0][1]])
    )
    for k, (reason, iterations) in enumerate(solves_done):
        # the median over the repetitions (the same instances, so the same steps)
        intervals = np.median([run[k] for run in runs], axis=0)
        solve = {
            "reason": reason,
            "iterations": iterations,
            "initialization_us": float(intervals[0]),
            "steps_us": [float(t) for t in intervals[1 : 1 + iterations]],
            "exit_test_us": float(intervals[1 + iterations :].sum()),
        }
        results["solves"].append(solve)
        print(
            f"solve {k + 1}: {tc.ExitReason(reason).name}, initialization {solve['initialization_us']:.1f} us,"
            " steps (us): " + " ".join(f"{t:.1f}" for t in solve["steps_us"]),
            flush=True,
        )
    if arguments.paper is not None:
        results["paper_us"] = paper_times(arguments.paper)
    arguments.output.mkdir(parents=True, exist_ok=True)
    (arguments.output / "iteration_times.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
