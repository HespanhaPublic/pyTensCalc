"""The convex benchmark problems compiled to C by CVXPYgen (github.com/cvxgrp/cvxpygen), against
pytenscalc's ``c`` and ``c-blocks`` and CVXPY with Clarabel.

Run from the repository root, after ``uv sync --group bench``::

    uv run python benchmarks/bench_cvxpygen.py OUTPUT_FOLDER [PROBLEM ...]

The problems are the DPP formulations of ``bench_cvxpy.py``. For each solver, CVXPYgen generates C
code for the problem (``cpg.generate_code``), and the code is compiled into a Python extension
(CVXPYgen's own build: scikit-build-core and CMake, its Release flags, ``-O3``; installed with
``uv pip`` since the project's environment has no ``pip``). The solvers:

- ``QOCOGEN``: QOCO's interior-point method, its code generated for the problem (CVXPYgen's default
  for problems that are not QPs; the closest match to ``c``);
- ``QOCO``: the same method from QOCO's library;
- ``CLARABEL``: Clarabel's interior-point method (Clarabel.cpp, built with Rust);
- ``OSQP``: OSQP's first-order method, without warm starts (CVXPYgen's default for QPs).

Tolerances and the cost check as in ``bench_cvxpy.py``: the solver's tolerances start at 1e-8 (OSQP:
1e-5) and are divided by 10 until the cost matches ``c``'s to ``COST_TOLERANCE`` (relative) or to
``c``'s duality gap. The settings are passed at each solve, as CVXPYgen's interface does.

A compilation that takes more than ``COMPILE_LIMIT`` seconds is stopped, and the solver is reported
as not built. The build time is the generation, the compilation and the first solve; the solves are interleaved,
``ROUNDS`` rounds, and the median and minimum go to ``OUTPUT_FOLDER/timings_cvxpygen.json``, with
the time of the generated solver's call (``solver_stats.solve_time``) and the time the solver
reports for itself.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cvxpy as cp
from cvxpygen import cpg

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_cvxpy
import bench_pytenscalc as bench

ROUNDS = 20
SOLVERS = ("QOCOGEN", "QOCO", "CLARABEL", "OSQP")
# seconds; QOCOGEN unrolls its factorization, and its code for the dense sls_box_400_32 (an ldl.c of
# 25 MB) was still compiling at -O3 after 4 hours
COMPILE_LIMIT = 900
COST_TOLERANCE = bench_cvxpy.COST_TOLERANCE
TOLERANCES = bench_cvxpy.TOLERANCES


def solver_settings(solver: str, tol: float) -> dict[str, Any]:
    """The settings of a generated solver with a given tolerance.

    Args:
        solver (str): one of ``SOLVERS``.
        tol (float): the tolerance.

    Returns:
        dict[str, Any]: keyword arguments of ``cp.Problem.solve`` (CVXPYgen's setting names).
    """
    if solver in ("QOCOGEN", "QOCO"):
        return {"abstol": tol, "reltol": tol}
    if solver == "CLARABEL":
        return {
            "verbose": 0,
            "tol_gap_abs": tol,
            "tol_gap_rel": tol,
            "tol_feas": tol,
            "tol_ktratio": min(1e-6, tol * 100),
        }
    return {
        "eps_abs": tol * 1e3,  # as in bench_cvxpy.py
        "eps_rel": tol * 1e3,
        "max_iter": 100_000,
        "warm_start": False,
    }


def generate(cvx_problem: cp.Problem, solver: str, folder: Path, module: str) -> Callable[..., Any]:
    """Generate and compile the code of a problem for a solver, and register its solve method.

    Args:
        cvx_problem (cp.Problem): the problem (DPP).
        solver (str): one of ``SOLVERS``.
        folder (Path): the folder of the generated code.
        module (str): the name of the generated package (a folder in ``folder``).

    Returns:
        Callable[..., Any]: the generated ``cpg_solve``, registered as the method ``module``.
    """
    current = Path.cwd()
    os.chdir(folder)  # CVXPYgen writes code_dir relative to the current folder
    try:
        # the prefix keeps the names of the C++ types apart: pybind11 refuses a second
        # extension that registers the same names (cpg_params, ...)
        cpg.generate_code(
            cvx_problem, code_dir=module, solver=solver, prefix=f"{module}_", wrapper=False
        )
    finally:
        os.chdir(current)
    command = ["uv", "pip", "install", "--python", sys.executable, "--no-build-isolation"]
    command += ["--no-deps", "--target", ".", "."]
    # a session of its own, so that a compilation past the limit is stopped with its compilers
    compiling = subprocess.Popen(
        command,
        cwd=folder / module,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        _, errors = compiling.communicate(timeout=COMPILE_LIMIT)
    except subprocess.TimeoutExpired:
        os.killpg(compiling.pid, signal.SIGKILL)
        compiling.communicate()
        raise RuntimeError(f"compilation stopped after {COMPILE_LIMIT} s") from None
    if compiling.returncode:
        raise RuntimeError(errors[-2000:])
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    solver_module = importlib.import_module(f"{module}.cpg_solver")
    cvx_problem.register_solve(module, solver_module.cpg_solve)
    return solver_module.cpg_solve


def run(name: str, folder: Path) -> dict[str, Any]:
    """Build the solvers of a problem and time their solves, interleaved.

    Args:
        name (str): the problem's name, a key of ``bench_cvxpy.PROBLEMS``.
        folder (Path): where the generated code goes.

    Returns:
        dict[str, Any]: build times, solve times, costs, iterations and the tolerances used.
    """
    make_problem, make_cvxpy = bench_cvxpy.PROBLEMS[name]
    problem = make_problem()
    result: dict[str, Any] = {"problem": problem.name, "sizes": problem.sizes}
    solves: dict[str, Callable[[], tuple[float, float | None, float | None]]] = {}
    builds: dict[str, float] = {}
    costs: dict[str, float] = {}
    steps: dict[str, Any] = {}
    for backend in ("c", "c-blocks"):
        start = time.perf_counter()
        solver_class = problem.build(backend, folder)
        builds[backend] = time.perf_counter() - start
        solver = solver_class()
        solver.set(**problem.data)

        def solve(solver: Any = solver) -> tuple[float, float | None, float | None]:
            start = time.perf_counter()
            solver.solve(mu0=problem.mu0, max_iter=problem.max_iter)
            return time.perf_counter() - start, None, None

        outcome = solver.solve(mu0=problem.mu0, max_iter=problem.max_iter)
        costs[backend] = float(solver.get_outputs()["J"])
        if backend == "c":
            duality_gap = float(solver.options.desired_duality_gap)
        steps[backend] = {"status": int(outcome.status), "newton_steps": outcome.iterations}
        solves[backend] = solve

    def matches(value: float) -> bool:
        return abs(value - costs["c"]) <= max(COST_TOLERANCE * abs(costs["c"]), duality_gap)

    # CVXPY with Clarabel, for reference (its default tolerances matched every cost)
    start = time.perf_counter()
    reference, reference_cost = make_cvxpy(problem)
    reference.solve(solver=cp.CLARABEL)
    builds["cvxpy-clarabel"] = time.perf_counter() - start
    costs["cvxpy-clarabel"] = float(reference_cost.value)
    steps["cvxpy-clarabel"] = {
        "status": reference.status,
        "iterations": reference.solver_stats.num_iters,
    }

    def solve_reference() -> tuple[float, float | None, float | None]:
        start = time.perf_counter()
        reference.solve(solver=cp.CLARABEL)
        return time.perf_counter() - start, reference.solver_stats.solve_time, None

    solves["cvxpy-clarabel"] = solve_reference
    result["tolerance"] = {}
    for solver_name in SOLVERS:
        label = f"cvxpygen-{solver_name.lower()}"
        module = f"cpg_{name}_{solver_name.lower()}"
        start = time.perf_counter()
        cvx_problem, cost = make_cvxpy(problem)
        try:
            generate(cvx_problem, solver_name, folder, module)
        except Exception as error:  # noqa: BLE001 (a solver that does not build is reported)
            result["tolerance"][label] = {"error": f"{type(error).__name__}: {error}"[-2000:]}
            print(f"{name} {label}: {result['tolerance'][label]['error']}", flush=True)
            continue
        generated = time.perf_counter() - start
        first_tol = 1e-5 if solver_name == "OSQP" else TOLERANCES[0]
        tolerances = [first_tol] + [tol for tol in TOLERANCES if tol < first_tol]
        for tol in tolerances:
            settings = solver_settings(solver_name, tol)
            start = time.perf_counter()
            cvx_problem.solve(method=module, **settings)
            first_solve = time.perf_counter() - start
            value = float(cost.value)
            matched = matches(value)
            if matched:
                break
        builds[label] = generated + first_solve
        costs[label] = value
        stats = cvx_problem.solver_stats
        steps[label] = {"status": cvx_problem.status, "iterations": stats.num_iters}
        result["tolerance"][label] = {"tol": tol, "cost_matched": matched}

        def solve(
            cvx_problem: cp.Problem = cvx_problem,
            module: str = module,
            settings: dict[str, Any] = settings,
        ) -> tuple[float, float | None, float | None]:
            start = time.perf_counter()
            cvx_problem.solve(method=module, **settings)
            seconds = time.perf_counter() - start
            stats = cvx_problem.solver_stats
            return seconds, stats.solve_time, stats.extra_stats["time"]

        solves[label] = solve
    times: dict[str, list[float]] = {label: [] for label in solves}
    call_times: dict[str, list[float]] = {label: [] for label in solves}
    own_times: dict[str, list[float]] = {label: [] for label in solves}
    for _ in range(ROUNDS):
        for label, solve in solves.items():
            seconds, call_seconds, own_seconds = solve()
            times[label].append(seconds)
            if call_seconds is not None:
                call_times[label].append(call_seconds)
            if own_seconds is not None:
                own_times[label].append(own_seconds)
    result |= {
        "build": builds,
        "solve_median": {label: statistics.median(t) for label, t in times.items()},
        "solve_min": {label: min(t) for label, t in times.items()},
        "solver_call_median": {label: statistics.median(t) for label, t in call_times.items() if t},
        "solver_own_time_median": {
            label: statistics.median(t) for label, t in own_times.items() if t
        },
        "cost": costs,
        "steps": steps,
        "rounds": ROUNDS,
    }
    return result


def main(output: Path, names: list[str]) -> None:
    """Run the problems and save the timings.

    Args:
        output (Path): output folder.
        names (list[str]): the problems (all of ``bench_cvxpy.PROBLEMS`` when empty).
    """
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    code_folder = output / "code"
    code_folder.mkdir(exist_ok=True)
    start_environment = bench.environment()
    start_environment["cvxpy"] = cp.__version__
    start_environment["cvxpygen"] = importlib.metadata.version("cvxpygen")
    results = []
    for name in names or list(bench_cvxpy.PROBLEMS):
        result = run(name, code_folder)
        results.append(result)
        median = result["solve_median"]
        print(
            f"{name:16s} "
            + ", ".join(
                f"{label} {1000 * median[label]:8.3f} ms (build {result['build'][label]:6.2f} s)"
                for label in median
            )
            + f"; costs {result['cost']}; tolerances {result['tolerance']}",
            flush=True,
        )
        timings = {
            "environment": start_environment,
            "load_at_end": bench.load(),
            "results": results,
        }
        (output / "timings_cvxpygen.json").write_text(json.dumps(timings, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
