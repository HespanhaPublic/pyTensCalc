"""The benchmark problems in CVXPY's disciplined nonlinear programming (DNLP), against
pytenscalc's ``c`` and ``c-blocks``.

Run from the repository root, after ``uv sync --group bench --group ipopt`` (INSTALLATION.md)::

    uv run python benchmarks/bench_dnlp.py OUTPUT_FOLDER [PROBLEM ...]

DNLP (``problem.solve(nlp=True)``, arXiv 2606.02896) poses smooth nonconvex programs with rules like
those of disciplined convex programming and hands them to a nonlinear programming solver. The
nonconvex problems are ``mpc_unicycle`` (``sin``, ``cos`` in the dynamics) and ``mpc_quadcopter``
(the norm of the thrust bounded below); the convex problems of ``bench_cvxpy.py`` run too, in the
same formulations, to separate the cost of DNLP from that of nonconvexity. The MPC-MHE problems are
equilibria (min-max), which a nonlinear programming solver cannot pose.

Two solvers (``SOLVERS``): IPOPT (interior point, as pytenscalc's and CasADi's, through
``cyipopt``, built against IPOPT with sequential MUMPS, see INSTALLATION.md) and Uno (``unopy``)
with its default preset ``filtersqp`` (sequential quadratic programming with a filter line search);
Uno's preset ``ipopt`` ended at a wrong point on ``mpc_dcmotor_30`` (cost 1.156 against the optimum
0.3387, with small residuals) and failed on ``sls_box_400_32``. Uno is not run on the pairs in
``SKIP`` (182 s per solve on ``mpc_quadcopter_100``). Each solve starts from the data's initial
values, set in the variables' ``value`` (DNLP's starting point, which a solve overwrites with the
solution). The tolerance starts at ``TOLERANCES[0]`` and is divided by 10 until the cost matches
``c``'s to ``COST_TOLERANCE`` (relative) or to ``c``'s own duality gap, whichever is larger (as
in ``bench_casadi.py``); a nonconvex problem may end at another local minimum, which the results
then show. CVXPY reports neither the iterations nor the solver's time for IPOPT.

The build time is the problem's construction and its first solve; the solves are then interleaved
with those of ``c`` and ``c-blocks``, ``ROUNDS`` rounds, and the median and minimum go to
``OUTPUT_FOLDER/timings_dnlp.json``, with the solver's iterations and its own time.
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
import bench_cvxpy
import bench_pytenscalc as bench
import mpc_quadcopter
import mpc_unicycle
from time_series import ts_derivative, ts_derivative2

ROUNDS = 10
SOLVERS = ("ipopt", "uno")
# (solver, problem) pairs not run: Uno took 182 s per solve on mpc_quadcopter_100, at its iteration
# limit, and had not finished mpc_quadcopter_500 after 52 minutes (run of December 14, 2026)
SKIP = {("uno", "mpc_quadcopter_100"), ("uno", "mpc_quadcopter_500")}
COST_TOLERANCE = 1e-6
TOLERANCES = (1e-8, 1e-9, 1e-10, 1e-11, 1e-12)
_parameter = bench_cvxpy._parameter


def _trapezoid(Ts: float, n: int) -> np.ndarray:
    """Weights of the trapezoidal integral of ``n`` samples (``ts_integral``)."""
    return np.concatenate([[Ts / 2], np.full(n - 2, Ts), [Ts / 2]])  # shape: (n,)


def mpc_unicycle_dnlp(problem: bench.Problem) -> tuple[cp.Problem, cp.Expression]:
    """``mpc_unicycle``: trapezoidal dynamics with ``sin`` and ``cos`` of the heading
    (``examples/mpc_unicycle.py``)."""
    data = problem.data
    T = problem.sizes["T"]
    Ts = float(data["Ts"])
    speed_step = float(Ts * data["v"] / 2)  # Ts * v / 2, a constant (a product of parameters)
    x = cp.Variable((mpc_unicycle.NX, T), name="x")
    u = cp.Variable((mpc_unicycle.NU, T - 1), name="u")
    d = _parameter(data["d"])
    xinit = _parameter(data["xinit"])
    max_u = _parameter(data["max_u"])
    heading = x[2, :]
    constraints = [
        x[0, 1:] == x[0, :-1] + speed_step * (cp.nlp.cos(heading[:-1]) + cp.nlp.cos(heading[1:])),
        x[1, 1:] == x[1, :-1] + speed_step * (cp.nlp.sin(heading[:-1]) + cp.nlp.sin(heading[1:])),
        x[2, 1:] == x[2, :-1] + Ts * u[0, :],
        x[3, 1:] == x[3, :-1] + Ts * d[0],
        x[4, 1:] == x[4, :-1] + Ts * d[1],
        x[:, 0] == xinit,
        u >= -max_u,
        u <= max_u,
    ]
    distance2 = cp.sum(cp.square(x[0:2, :] - x[3:5, :]), axis=0)  # shape: (T,)
    cost = _trapezoid(Ts, T) @ distance2
    return cp.Problem(cp.Minimize(cost), constraints), cost


def mpc_quadcopter_dnlp(problem: bench.Problem) -> tuple[cp.Problem, cp.Expression]:
    """``mpc_quadcopter``: linear dynamics in the position, the norm of the thrust between two
    bounds (``examples/mpc_quadcopter.py``); the derivatives of the position are products with
    the differentiation matrices of ``ts_derivative`` and ``ts_derivative2``."""
    data = problem.data
    T = problem.sizes["T"]
    Ts = float(data["Ts"])
    identity = np.eye(T)  # shape: (T, T)
    first = ts_derivative(identity, Ts)  # shape: (T, T); v = p @ first
    second = ts_derivative2(identity, Ts)  # shape: (T, T); a = p @ second
    p = cp.Variable((3, T), name="p")
    u = cp.Variable((3, T), name="u")
    positive2 = cp.Variable(T, name="positive2")
    pinit = _parameter(data["pinit"])
    vinit = _parameter(data["vinit"])
    pdesired = _parameter(data["pdesired"])
    vdesired = _parameter(data["vdesired"])
    b_drag = float(data["b_drag"])
    min_thrust = _parameter(data["min_thrust"])
    max_thrust = _parameter(data["max_thrust"])
    min_altitude = _parameter(data["min_altitude"])
    lambda_v = _parameter(data["lambda_v"], nonneg=True)
    lambda_thrust = _parameter(data["lambda_thrust"], nonneg=True)
    v = p @ first  # shape: (3, T)
    a = p @ second  # shape: (3, T)
    gravity = np.vstack([np.zeros((2, T)), mpc_quadcopter.GRAVITY[2] * np.ones((1, T))])
    m_thrust = cp.sqrt(cp.sum(cp.square(u), axis=0))  # shape: (T,)
    constraints = [
        a == -b_drag * v + gravity + u,
        p[:, 0] == pinit,
        v[:, 0] == vinit,
        m_thrust >= min_thrust,
        max_thrust - m_thrust == positive2,
        positive2 >= 0,
        p[2, :] <= -min_altitude,
    ]
    weights = _trapezoid(Ts, T)  # shape: (T,)
    ones = np.ones((1, T))
    Jp2 = weights @ cp.sum(cp.square(p - cp.reshape(pdesired, (3, 1), order="F") @ ones), axis=0)
    Jv2 = weights @ cp.sum(cp.square(v - cp.reshape(vdesired, (3, 1), order="F") @ ones), axis=0)
    Jthrust = weights @ m_thrust
    cost = Jp2 + lambda_v * Jv2 + lambda_thrust * Jthrust
    return cp.Problem(cp.Minimize(cost), constraints), cost


PROBLEMS: dict[str, tuple[Callable[[], bench.Problem], Callable[..., Any]]] = {
    "mpc_unicycle_200": (lambda: bench.mpc_unicycle_problem(200), mpc_unicycle_dnlp),
    "mpc_quadcopter_100": (lambda: bench.mpc_quadcopter_problem(100), mpc_quadcopter_dnlp),
    "mpc_quadcopter_500": (lambda: bench.mpc_quadcopter_problem(500), mpc_quadcopter_dnlp),
} | bench_cvxpy.PROBLEMS


def set_start(cvx_problem: cp.Problem, data: dict[str, np.ndarray]) -> None:
    """Set the variables' values (DNLP's starting point) from the problem's data.

    Args:
        cvx_problem (cp.Problem): the CVXPY problem; its variables are named as pytenscalc's.
        data (dict[str, np.ndarray]): the initial values, by variable name.
    """
    for variable in cvx_problem.variables():
        variable.value = np.asarray(data[variable.name()], dtype=float).reshape(variable.shape)


def solver_options(solver: str, tol: float) -> dict[str, Any]:
    """The options of a DNLP solve with a given solver and tolerance.

    Args:
        solver (str): ``"ipopt"`` or ``"uno"``.
        tol (float): the tolerance.

    Returns:
        dict[str, Any]: keyword arguments of ``cp.Problem.solve``.
    """
    if solver == "ipopt":
        # CVXPY's defaults otherwise (adaptive mu, exact Hessian, MUMPS)
        return {"nlp": True, "solver": cp.IPOPT, "tol": tol, "print_level": 0, "sb": "yes"}
    return {
        "nlp": True,
        "solver": cp.UNO,
        "preset": "filtersqp",
        "logger": "SILENT",
        "primal_tolerance": tol,
        "dual_tolerance": tol,
    }


def run(name: str, folder: Path) -> dict[str, Any]:
    """Build the solvers of a problem and time their solves, interleaved.

    Args:
        name (str): the problem's name, a key of ``PROBLEMS``.
        folder (Path): where pytenscalc's generated code goes.

    Returns:
        dict[str, Any]: build times, solve times, costs, iterations and the tolerance used.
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
    for solver_name in SOLVERS:
        if (solver_name, name) in SKIP:
            continue
        label = f"dnlp-{solver_name}"
        matched = False
        error = None
        for tol in TOLERANCES:
            start = time.perf_counter()
            cvx_problem, cost = make_cvxpy(problem)
            set_start(cvx_problem, problem.data)
            options = solver_options(solver_name, tol)
            try:
                cvx_problem.solve(**options)
            except (cp.SolverError, ValueError) as caught:
                error = f"{type(caught).__name__}: {caught}"
                break
            build = time.perf_counter() - start
            value = float(cost.value) if cost.value is not None else float("nan")
            matched = abs(value - costs["c"]) <= max(COST_TOLERANCE * abs(costs["c"]), duality_gap)
            if matched:
                break
        if error is not None:
            result["tolerance"][label] = {"tol": tol, "error": error}
        else:
            builds[label] = build
            costs[label] = value
            stats = cvx_problem.solver_stats
            iterations = stats.num_iters if isinstance(stats.num_iters, int) else None
            steps[label] = {"status": cvx_problem.status, "iterations": iterations}
            result["tolerance"][label] = {"tol": tol, "cost_matched": matched}

            def solve_dnlp(
                cvx_problem: cp.Problem = cvx_problem, options: dict[str, Any] = options
            ) -> tuple[float, Any]:
                set_start(cvx_problem, problem.data)
                start = time.perf_counter()
                cvx_problem.solve(**options)
                seconds = time.perf_counter() - start
                return seconds, cvx_problem.solver_stats.solve_time

            solves[label] = solve_dnlp
    times: dict[str, list[float]] = {key: [] for key in solves}
    solver_times: dict[str, list[float]] = {key: [] for key in solves}
    for _ in range(ROUNDS):
        for key, solve in solves.items():
            seconds, outcome = solve()
            times[key].append(seconds)
            if key.startswith("dnlp") and outcome is not None:
                solver_times[key].append(outcome)
    result |= {
        "build": builds,
        "solve_median": {key: statistics.median(t) for key, t in times.items()},
        "solve_min": {key: min(t) for key, t in times.items()},
        "solver_time_median": {key: statistics.median(t) for key, t in solver_times.items() if t},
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
    results = []
    for name in names or list(PROBLEMS):
        result = run(name, code_folder)
        results.append(result)
        median = result["solve_median"]
        print(
            f"{name:20s} "
            + ", ".join(
                f"{key} {1000 * median[key]:9.2f} ms (build {result['build'][key]:6.2f} s)"
                for key in median
            )
            + f"; costs {result['cost']}; {result['tolerance']}",
            flush=True,
        )
        timings = {
            "environment": start_environment,
            "load_at_end": bench.load(),
            "results": results,
        }
        (output / "timings_dnlp.json").write_text(json.dumps(timings, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
