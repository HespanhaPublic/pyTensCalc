"""The convex benchmark problems in CVXPY (www.cvxpy.org), against pytenscalc's ``c`` and
``c-blocks``.

Run from the repository root, after ``uv sync --group bench``::

    uv run python benchmarks/bench_cvxpy.py OUTPUT_FOLDER [PROBLEM ...]

Each problem is the one of ``bench_pytenscalc.py``, with the same data and sizes, written by hand
as a CVXPY user would: disciplined parametrized programs (DPP), so that CVXPY canonicalizes once, at
the first solve, and later solves only update the parameters (checked by ``is_dpp``). DPP lets a
parameter multiply only an expression without parameters, so products of data are parameters of
their own (``dt1[1:] * dt1[:-1]`` in ``l2`` and ``l1l2``, ``Ts * p`` and ``Ts * k`` in
``mpc_dcmotor``), and quadratic terms with weights are sums of squares of terms scaled by the
square roots of the weights (``weight2acceleration`` in ``l2`` and ``l1l2``, the trapezoidal
weights and ``lambda_u`` in ``mpc_dcmotor``, whose reference enters already scaled). Variables
bounded by constants keep their bounds as constraints (CVXPY has no separate bounds).

Solvers: Clarabel (an interior-point method, as pytenscalc's) and OSQP (first order) beside it,
both without warm starts, since pytenscalc starts every solve from the same initial values. Each
solver's tolerances start at its defaults and are divided by 10, down to 1e-12, until the cost
matches ``c``'s to ``COST_TOLERANCE`` (relative) or to ``c``'s own duality gap
(``desired_duality_gap``), whichever is larger, as in ``bench_casadi.py``.

The build time is the problem's construction and its first solve (the canonicalization); the
solves of the four solvers are then interleaved, ``ROUNDS`` rounds, and the median and minimum go to
``OUTPUT_FOLDER/timings_cvxpy.json``, with the solver's iterations and its own solve time
(``solver_stats.solve_time``), which leaves out CVXPY's work at each solve.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cvxpy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import bench_pytenscalc as bench
import mpc_dcmotor

ROUNDS = 20
COST_TOLERANCE = 1e-6
TOLERANCES = (1e-8, 1e-9, 1e-10, 1e-11, 1e-12)


def _parameter(value: Any, **attributes: Any) -> cp.Parameter:
    """A CVXPY parameter with its value.

    Args:
        value (Any): the value (a number or an array).
        **attributes (Any): attributes of the parameter (``nonneg=True``, ...).

    Returns:
        cp.Parameter: the parameter.
    """
    array = np.asarray(value, dtype=float)
    parameter = cp.Parameter(array.shape, **attributes)
    parameter.value = array
    return parameter


def sls_box_cvxpy(problem: bench.Problem) -> tuple[cp.Problem, cp.Expression]:
    """``sls_box``: ``min |Ax-b|^2/N, 0 <= x <= 0.05``."""
    data = problem.data
    N = problem.sizes["N"]
    A = _parameter(data["A"])
    b = _parameter(data["b"])
    x = cp.Variable(problem.sizes["n"], name="x")
    cost = cp.sum_squares(A @ x - b) / N
    return cp.Problem(cp.Minimize(cost), [x >= 0, x <= 0.05]), cost


def _acceleration(position: cp.Variable, dt1: np.ndarray, scale: float = 1.0) -> cp.Expression:
    """The acceleration of ``l2`` and ``l1l2``, ``(v[1:] - v[:-1]) * dt1[:-1]`` with
    ``v = (p[1:] - p[:-1]) * dt1``, times ``scale``, with the products of ``dt1`` and ``scale`` as
    parameters (DPP: a parameter may multiply only an expression without parameters)."""
    forward = _parameter(scale * dt1[1:] * dt1[:-1])  # multiplies p[j+2] - p[j+1]
    backward = _parameter(scale * dt1[:-1] ** 2)  # multiplies p[j+1] - p[j]
    return cp.multiply(forward, position[2:] - position[1:-1]) - cp.multiply(
        backward, position[1:-1] - position[:-2]
    )


def l2_cvxpy(problem: bench.Problem) -> tuple[cp.Problem, cp.Expression]:
    """``l2``: unconstrained smoothing."""
    data = problem.data
    measurement = _parameter(data["measurement"])
    position = cp.Variable(problem.sizes["N"], name="position")
    # the acceleration times sqrt(weight2acceleration), so that the cost is DPP
    scaled_acceleration = _acceleration(
        position, data["dt1"], float(np.sqrt(data["weight2acceleration"]))
    )
    cost = cp.sum_squares(measurement - position) + cp.sum_squares(scaled_acceleration)
    return cp.Problem(cp.Minimize(cost)), cost


def l1l2_cvxpy(problem: bench.Problem) -> tuple[cp.Problem, cp.Expression]:
    """``l1l2``: smoothing with L1 terms written as inequality constraints, as in pytenscalc."""
    data = problem.data
    N = problem.sizes["N"]
    measurement = _parameter(data["measurement"])
    weight1acceleration = _parameter(data["weight1acceleration"], nonneg=True)
    root_weight2 = float(np.sqrt(data["weight2acceleration"]))
    weight1noise = _parameter(data["weight1noise"], nonneg=True)
    position = cp.Variable(N, name="position")
    noise1 = cp.Variable(N, name="noise1")
    acceleration1 = cp.Variable(N - 2, name="acceleration1")
    noise1abs = cp.Variable(N, name="noise1abs")
    acceleration1abs = cp.Variable(N - 2, name="acceleration1abs")
    # the acceleration's term times sqrt(weight2acceleration), so that the cost is DPP
    scaled_acceleration = _acceleration(position, data["dt1"], root_weight2)
    cost = (
        cp.sum_squares(measurement - position - noise1)
        + cp.sum_squares(scaled_acceleration - _parameter(root_weight2) * acceleration1)
        + weight1noise * cp.sum(noise1abs)
        + weight1acceleration * cp.sum(acceleration1abs)
    )
    constraints = [
        noise1 <= noise1abs,
        noise1 >= -noise1abs,
        acceleration1 <= acceleration1abs,
        acceleration1 >= -acceleration1abs,
    ]
    return cp.Problem(cp.Minimize(cost), constraints), cost


def mpc_dcmotor_cvxpy(problem: bench.Problem) -> tuple[cp.Problem, cp.Expression]:
    """``mpc_dcmotor``: linear dynamics (forward Euler), box constraints, trapezoidal integrals of
    the squared angle error and control (``examples/mpc_dcmotor.py``)."""
    data = problem.data
    T = problem.sizes["T"]
    Ts = float(data["Ts"])
    x = cp.Variable((mpc_dcmotor.NX, T), name="x")
    u = cp.Variable((mpc_dcmotor.NU, T - 1), name="u")
    sampling = _parameter(Ts, nonneg=True)
    pole_step = _parameter(Ts * data["p"])  # Ts * p
    gain_step = _parameter(Ts * data["k"])  # Ts * k
    xinit = _parameter(data["xinit"])
    min_x = _parameter(data["min_x"])
    max_x = _parameter(data["max_x"])
    min_u = _parameter(data["min_u"])
    max_u = _parameter(data["max_u"])
    # square roots of the trapezoidal weights (Ts/2 at the ends, Ts inside), lambda_u in those of
    # u, and the reference times its weights: parameters that multiply only expressions without
    # parameters, so that the cost is DPP
    trapezoid_x = np.concatenate([[Ts / 2], np.full(T - 2, Ts), [Ts / 2]])
    trapezoid_u = np.concatenate([[Ts / 2], np.full(T - 3, Ts), [Ts / 2]])
    root_weight_x = _parameter(np.sqrt(trapezoid_x), nonneg=True)
    root_weight_u = _parameter(
        np.tile(np.sqrt(float(data["lambda_u"]) * trapezoid_u), (mpc_dcmotor.NU, 1)), nonneg=True
    )
    weighted_ref = _parameter(np.sqrt(trapezoid_x) * np.asarray(data["ref"], dtype=float))
    constraints = [
        x[0, 1:] == x[0, :-1] + sampling * x[1, :-1],
        x[1, 1:] == x[1, :-1] + pole_step * x[1, :-1] + gain_step * u[0, :],
        x[:, 0] == xinit,
        x[:, 1:] >= cp.reshape(min_x, (mpc_dcmotor.NX, 1), order="F") @ np.ones((1, T - 1)),
        x[:, 1:] <= cp.reshape(max_x, (mpc_dcmotor.NX, 1), order="F") @ np.ones((1, T - 1)),
        u >= cp.reshape(min_u, (mpc_dcmotor.NU, 1), order="F") @ np.ones((1, T - 1)),
        u <= cp.reshape(max_u, (mpc_dcmotor.NU, 1), order="F") @ np.ones((1, T - 1)),
    ]
    Jx2 = cp.sum_squares(cp.multiply(root_weight_x, x[0, :]) - weighted_ref)
    Ju2 = cp.sum_squares(cp.multiply(root_weight_u, u))  # lambda_u included
    cost = Jx2 + Ju2
    return cp.Problem(cp.Minimize(cost), constraints), cost


PROBLEMS: dict[str, tuple[Callable[[], bench.Problem], Callable[..., Any]]] = {
    "sls_box_400_32": (lambda: bench.sls_box(400, 32), sls_box_cvxpy),
    "l2_200": (lambda: bench.l2_smoothing(200), l2_cvxpy),
    "l1l2_200": (lambda: bench.l1l2_smoothing(200), l1l2_cvxpy),
    "l1l2_1000": (lambda: bench.l1l2_smoothing(1000), l1l2_cvxpy),
    "mpc_dcmotor_30": (lambda: bench.mpc_dcmotor_problem(30), mpc_dcmotor_cvxpy),
    "mpc_dcmotor_150": (lambda: bench.mpc_dcmotor_problem(150), mpc_dcmotor_cvxpy),
}


def solver_options(solver: str, tol: float) -> dict[str, Any]:
    """The options of a CVXPY solve with a given tolerance.

    Args:
        solver (str): ``"clarabel"`` or ``"osqp"``.
        tol (float): the tolerance.

    Returns:
        dict[str, Any]: keyword arguments of ``cp.Problem.solve``.
    """
    if solver == "clarabel":
        return {
            "solver": cp.CLARABEL,
            "tol_gap_abs": tol,
            "tol_gap_rel": tol,
            "tol_feas": tol,
            "tol_ktratio": min(1e-6, tol * 100),
        }
    return {
        "solver": cp.OSQP,
        "eps_abs": tol * 1e3,  # OSQP's defaults are 1e-3 (1e-5 in CVXPY's interface)
        "eps_rel": tol * 1e3,
        "max_iter": 100_000,
        "polishing": True,
        "warm_start": False,
    }


def run(name: str, folder: Path) -> dict[str, Any]:
    """Build the four solvers of a problem and time their solves, interleaved.

    Args:
        name (str): the problem's name, a key of ``PROBLEMS``.
        folder (Path): where pytenscalc's generated code goes.

    Returns:
        dict[str, Any]: build times, solve times, costs, iterations and the tolerances used.
    """
    make_problem, make_cvxpy = PROBLEMS[name]
    problem = make_problem()
    result: dict[str, Any] = {"problem": problem.name, "sizes": problem.sizes}
    solves: dict[str, Callable[[], tuple[float, Any]]] = {}
    builds: dict[str, float] = {}
    costs: dict[str, float] = {}
    steps: dict[str, Any] = {}
    for backend in ("c", "c-blocks"):
        start = time.perf_counter()
        solver_class = problem.build(backend, folder)
        builds[backend] = time.perf_counter() - start
        solver = solver_class()
        solver.set(**problem.data)

        def solve(solver: Any = solver) -> tuple[float, Any]:
            start = time.perf_counter()
            outcome = solver.solve(mu0=problem.mu0, max_iter=problem.max_iter)
            return time.perf_counter() - start, outcome

        _, outcome = solve()
        costs[backend] = float(solver.get_outputs()["J"])
        if backend == "c":
            duality_gap = float(solver.options.desired_duality_gap)
        steps[backend] = {"status": int(outcome.status), "newton_steps": outcome.iterations}
        solves[backend] = solve
    result["tolerance"] = {}
    for solver_name in ("clarabel", "osqp"):
        label = f"cvxpy-{solver_name}"
        matched = False
        for tol in TOLERANCES:
            # a new problem for each tolerance, so that the build includes the canonicalization
            start = time.perf_counter()
            cvx_problem, cost = make_cvxpy(problem)
            # otherwise CVXPY canonicalizes again at every solve
            assert cvx_problem.is_dpp(), f"{name} is not DPP"
            options = solver_options(solver_name, tol)
            try:
                cvx_problem.solve(**options)
            except cp.SolverError as error:
                result["tolerance"][label] = {"tol": tol, "error": str(error)}
                break
            build = time.perf_counter() - start
            value = float(cost.value)
            matched = abs(value - costs["c"]) <= max(COST_TOLERANCE * abs(costs["c"]), duality_gap)
            if matched:
                break
        if "error" in result["tolerance"].get(label, {}):
            continue
        builds[label] = build
        costs[label] = value
        stats = cvx_problem.solver_stats
        steps[label] = {"status": cvx_problem.status, "iterations": stats.num_iters}
        result["tolerance"][label] = {"tol": tol, "cost_matched": matched}

        def solve(
            cvx_problem: cp.Problem = cvx_problem, options: dict[str, Any] = options
        ) -> tuple[float, Any]:
            start = time.perf_counter()
            cvx_problem.solve(**options)
            seconds = time.perf_counter() - start
            return seconds, cvx_problem.solver_stats.solve_time

        solves[label] = solve
    times: dict[str, list[float]] = {name: [] for name in solves}
    solver_times: dict[str, list[float]] = {name: [] for name in solves if name.startswith("cvxpy")}
    for _ in range(ROUNDS):
        for label, solve in solves.items():
            seconds, outcome = solve()
            times[label].append(seconds)
            if label in solver_times and outcome is not None:
                solver_times[label].append(outcome)
    result |= {
        "build": builds,
        "solve_median": {label: statistics.median(t) for label, t in times.items()},
        "solve_min": {label: min(t) for label, t in times.items()},
        "solver_time_median": {
            label: statistics.median(t) if t else None for label, t in solver_times.items()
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
        names (list[str]): the problems (all of ``PROBLEMS`` when empty).
    """
    output.mkdir(parents=True, exist_ok=True)
    code_folder = output / "code"
    code_folder.mkdir(exist_ok=True)
    start_environment = bench.environment()
    start_environment["cvxpy"] = cp.__version__
    start_environment["cvxpy_solvers"] = cp.installed_solvers()
    results = []
    for name in names or list(PROBLEMS):
        result = run(name, code_folder)
        results.append(result)
        median = result["solve_median"]
        print(
            f"{name:16s} "
            + ", ".join(
                f"{label} {1000 * median[label]:8.2f} ms (build {result['build'][label]:6.2f} s)"
                for label in median
            )
            + f"; tolerances {result['tolerance']}",
            flush=True,
        )
        timings = {
            "environment": start_environment,
            "load_at_end": bench.load(),
            "results": results,
        }
        (output / "timings_cvxpy.json").write_text(json.dumps(timings, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
