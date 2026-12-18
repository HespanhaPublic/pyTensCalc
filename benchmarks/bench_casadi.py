"""The benchmark problems in CasADi (web.casadi.org), against pytenscalc's ``c`` and ``c-blocks``.

Run from the repository root, after ``uv sync --group bench``::

    uv run python benchmarks/bench_casadi.py OUTPUT_FOLDER [PROBLEM ...]

Each problem is the one of ``bench_pytenscalc.py``, with the same data, sizes and initial values: its
objective and constraints are pytenscalc's own expressions (captured from the call to
``tc.optimize``), evaluated on numpy arrays of CasADi ``SX`` scalars, so the two tools solve the
same problem. Inequalities that bound one variable entry by a constant (``x >= 0``,
``u <= max_u``) become bounds of the variable (``lbx``, ``ubx``), as a CasADi user would write
them; the other constraints go in ``g``.

CasADi solves with ``nlpsol`` (IPOPT, its bundled MUMPS, the exact Hessian), in two variants: its
virtual machine (``casadi-vm``) and its C code compiled with ``-O1`` (``casadi-jit``, the ``jit``
option of ``nlpsol``, the flags of ``c``). The build time is the graph and ``nlpsol``'s
construction, with the generation and compilation of the C code for ``casadi-jit``. IPOPT's
``tol`` starts at its default (1e-8) and is divided by 10, down to 1e-12, until the cost matches
``c``'s, to ``COST_TOLERANCE`` (relative) or to ``c``'s own duality gap
(``desired_duality_gap``), whichever is larger: ``c`` stops when its duality gap is below that
bound, so its cost may be above the optimum by as much, and IPOPT's may be the more accurate; ``casadi-jit`` starts at the tolerance found for
``casadi-vm``, since each try compiles the C code again.

The solves of the four solvers are interleaved, ``ROUNDS`` rounds from the same initial values;
the median and minimum times go to ``OUTPUT_FOLDER/timings_casadi.json``, with IPOPT's iterations
and its own split of the time (``t_wall_*``).

The MPC-MHE problems are equilibria (a min-max with latent variables), not minimizations: CasADi's
``nlpsol`` cannot pose them, so they are left out.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import casadi
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_pytenscalc as bench

import pytenscalc as tc
from pytenscalc.solvers.problem import parse_constraints
from pytenscalc.symbolic.evaluate import _evaluate
from pytenscalc.symbolic.node import Expression

ROUNDS = 20
COST_TOLERANCE = 1e-6
TOLERANCES = (1e-8, 1e-9, 1e-10, 1e-11, 1e-12)
COMPILER_FLAGS = ["-O1"]
PROBLEMS = {
    "sls_box_400_32": lambda: bench.sls_box(400, 32),
    "l2_200": lambda: bench.l2_smoothing(200),
    "l1l2_200": lambda: bench.l1l2_smoothing(200),
    "l1l2_1000": lambda: bench.l1l2_smoothing(1000),
    "mpc_unicycle_200": lambda: bench.mpc_unicycle_problem(200),
    "mpc_dcmotor_30": lambda: bench.mpc_dcmotor_problem(30),
    "mpc_dcmotor_150": lambda: bench.mpc_dcmotor_problem(150),
    "mpc_quadcopter_100": lambda: bench.mpc_quadcopter_problem(100),
    "mpc_quadcopter_500": lambda: bench.mpc_quadcopter_problem(500),
}


class _Captured(Exception):
    """Raised by the stand-in for ``tc.optimize``, with its arguments."""

    arguments: dict[str, Any]

    def __init__(self, arguments: dict[str, Any]) -> None:
        super().__init__("captured")
        self.arguments = arguments


def capture(problem: bench.Problem) -> dict[str, Any]:
    """The arguments that a problem's ``build`` passes to ``tc.optimize``.

    Args:
        problem (bench.Problem): the problem.

    Returns:
        dict[str, Any]: the keyword arguments (``objective``, ``variables``, ``constraints``,
        ``parameters``, ...).
    """

    def stand_in(**arguments: Any) -> None:
        raise _Captured(arguments)

    original = tc.optimize
    tc.optimize = stand_in
    try:
        problem.build("c", Path("."))
    except _Captured as captured:
        return captured.arguments
    finally:
        tc.optimize = original
    raise RuntimeError(f"{problem.name} does not call tc.optimize")


def _symbols(name: str, shape: tuple[int, ...]) -> tuple[casadi.SX, np.ndarray]:
    """A CasADi vector of symbols and the same symbols as a numpy array of the given shape.

    Args:
        name (str): the name.
        shape (tuple[int, ...]): the shape (entries in row-major order).

    Returns:
        tuple[casadi.SX, np.ndarray]: the vector, and the array of ``SX`` scalars.
    """
    size = int(np.prod(shape, dtype=int))
    vector = casadi.SX.sym(name, size)
    array = np.empty(size, dtype=object)
    for k in range(size):
        array[k] = vector[k]
    return vector, array.reshape(shape)


def _flat(array: Any) -> casadi.SX:
    """An array of ``SX`` scalars (or numbers) as a CasADi column, in row-major order."""
    entries = np.asarray(array, dtype=object).reshape(-1)
    return (
        casadi.vertcat(*[casadi.SX(entry) for entry in entries])
        if entries.size
        else casadi.SX(0, 1)
    )


class _ArrayMemo(dict):
    """The evaluator's memo, which keeps every value a numpy array: a node whose value comes out as
    a bare ``SX`` (a sum of a 0-d array of ``SX`` and numpy zeros, say) is stored as a 0-d array
    of objects, which ``np.einsum`` and indexing accept."""

    def __setitem__(self, key: Any, value: Any) -> None:
        if isinstance(value, casadi.SX):
            if value.numel() != 1:
                raise TypeError(f"an SX value of {value.numel()} entries")
            array = np.empty((), dtype=object)
            array[()] = value
            value = array
        super().__setitem__(key, value)


def _values(data: dict[str, np.ndarray], expressions: list[Expression]) -> np.ndarray:
    """The values of variables, flattened in row-major order and stacked."""
    pieces = [np.asarray(data[e.name], dtype=float).reshape(-1) for e in expressions]
    return np.concatenate(pieces) if pieces else np.zeros(0)


class CasadiProblem:
    """A benchmark problem as a CasADi NLP.

    Attributes:
        nlp (dict[str, casadi.SX]): ``x``, ``p``, ``f`` and ``g``.
        x0 (np.ndarray): initial values of the variables.
        p (np.ndarray): values of the parameters.
        lbx (np.ndarray): lower bounds of the variables.
        ubx (np.ndarray): upper bounds of the variables.
        lbg (np.ndarray): lower bounds of ``g``.
        ubg (np.ndarray): upper bounds of ``g``.
        sizes (dict[str, int]): numbers of variables, of bounds, of equalities and of the other
            inequalities.
        seconds (float): time to build the graph (seconds).
    """

    nlp: dict[str, casadi.SX]
    x0: np.ndarray
    p: np.ndarray
    lbx: np.ndarray
    ubx: np.ndarray
    lbg: np.ndarray
    ubg: np.ndarray
    sizes: dict[str, int]
    seconds: float

    def __init__(self, problem: bench.Problem) -> None:
        arguments = capture(problem)
        start = time.perf_counter()
        variables: list[Expression] = list(arguments["variables"])
        parameters: list[Expression] = list(arguments.get("parameters", ()))
        values: dict[str, np.ndarray] = {}
        x_pieces, p_pieces = [], []
        for expressions, pieces in ((variables, x_pieces), (parameters, p_pieces)):
            for expression in expressions:
                vector, array = _symbols(expression.name, expression.shape)
                pieces.append(vector)
                values[expression.name] = array
        x = casadi.vertcat(*x_pieces)
        p = casadi.vertcat(*p_pieces)
        parsed = parse_constraints(list(arguments.get("constraints", ())))
        memo: dict[Any, Any] = _ArrayMemo()

        def translate(expression: Any) -> Any:
            return _evaluate(tc.as_expression(expression), values, memo)

        objective = translate(arguments["objective"])
        if isinstance(objective, np.ndarray):
            objective = objective.reshape(-1)[0]
        f = casadi.SX(objective)
        equalities = casadi.vertcat(
            casadi.SX(0, 1), *[_flat(translate(e)) for e in parsed.equalities]
        )
        inequalities = casadi.vertcat(
            casadi.SX(0, 1), *[_flat(translate(e)) for e in parsed.inequalities]
        )
        self.x0 = _values(problem.data, variables)
        self.p = _values(problem.data, parameters)

        # inequalities a x_i + c(p) >= 0 with a constant become bounds of x_i
        lbx = np.full(x.numel(), -np.inf)
        ubx = np.full(x.numel(), np.inf)
        others = []
        jacobian = casadi.jacobian(inequalities, x)
        offsets = casadi.Function("offsets", [x, p], [inequalities])  # values at x = 0
        offset_values = np.asarray(offsets(np.zeros(x.numel()), self.p)).reshape(-1)
        for row in range(inequalities.numel()):
            entry = jacobian[row, :]
            bound = None
            if entry.nnz() == 1:
                column = entry.sparsity().get_col()[0]
                coefficient = entry[0, column]
                remainder = casadi.simplify(inequalities[row] - coefficient * x[column])
                if coefficient.is_constant() and not casadi.depends_on(remainder, x):
                    bound = (column, float(coefficient), offset_values[row])
            if bound is None:
                others.append(inequalities[row])
                continue
            column, coefficient, offset = bound
            if coefficient > 0:  # coefficient x + offset >= 0
                lbx[column] = max(lbx[column], -offset / coefficient)
            else:
                ubx[column] = min(ubx[column], -offset / coefficient)
        g = casadi.vertcat(equalities, *others)
        self.nlp = {"x": x, "p": p, "f": f, "g": g}
        self.lbx, self.ubx = lbx, ubx
        self.lbg = np.concatenate([np.zeros(equalities.numel()), np.zeros(len(others))])
        self.ubg = np.concatenate([np.zeros(equalities.numel()), np.full(len(others), np.inf)])
        self.sizes = {
            "variables": int(x.numel()),
            "bounds": int(np.isfinite(lbx).sum() + np.isfinite(ubx).sum()),
            "equalities": int(equalities.numel()),
            "inequalities": len(others),
        }
        self.seconds = time.perf_counter() - start

    def solver(self, jit: bool, tol: float) -> tuple[casadi.Function, float]:
        """An IPOPT solver of the NLP.

        Args:
            jit (bool): whether to compile CasADi's C code (``-O1``).
            tol (float): IPOPT's ``tol``.

        Returns:
            tuple[casadi.Function, float]: the solver and the seconds to build it.
        """
        options: dict[str, Any] = {
            "ipopt": {"print_level": 0, "tol": tol, "sb": "yes"},
            "print_time": False,
        }
        if jit:
            options |= {
                "jit": True,
                "compiler": "shell",
                "jit_options": {"flags": COMPILER_FLAGS, "verbose": False},
            }
        start = time.perf_counter()
        solver = casadi.nlpsol("solver", "ipopt", self.nlp, options)
        return solver, time.perf_counter() - start

    def solve(self, solver: casadi.Function) -> tuple[float, float, dict[str, Any]]:
        """One solve from the initial values.

        Returns:
            tuple[float, float, dict[str, Any]]: the seconds, the cost and IPOPT's statistics.
        """
        start = time.perf_counter()
        solution = solver(
            x0=self.x0, p=self.p, lbx=self.lbx, ubx=self.ubx, lbg=self.lbg, ubg=self.ubg
        )
        seconds = time.perf_counter() - start
        return seconds, float(solution["f"]), solver.stats()


def _statistics(stats: dict[str, Any]) -> dict[str, Any]:
    """IPOPT's status, iterations and time split."""
    return {
        "return_status": stats.get("return_status"),
        "success": bool(stats.get("success")),
        "iterations": int(stats.get("iter_count", -1)),
        "t_wall": {
            key.removeprefix("t_wall_"): value
            for key, value in stats.items()
            if key.startswith("t_wall_") and isinstance(value, float)
        },
    }


def run(problem: bench.Problem, folder: Path) -> dict[str, Any]:
    """Build the four solvers of a problem and time their solves, interleaved.

    Args:
        problem (bench.Problem): the problem.
        folder (Path): where pytenscalc's generated code goes.

    Returns:
        dict[str, Any]: build times, solve times, costs, iterations and sizes.
    """
    result: dict[str, Any] = {"problem": problem.name, "sizes": problem.sizes}
    solves: dict[str, Any] = {}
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
    nlp = CasadiProblem(problem)
    result["casadi_sizes"] = nlp.sizes
    result["graph_seconds"] = nlp.seconds
    result["tolerance"] = {}
    tolerances = TOLERANCES
    for name, jit in (("casadi-vm", False), ("casadi-jit", True)):
        for tol in tolerances:
            solver, seconds = nlp.solver(jit, tol)
            _, cost, stats = nlp.solve(solver)
            matched = abs(cost - costs["c"]) <= max(COST_TOLERANCE * abs(costs["c"]), duality_gap)
            if matched:
                break
        builds[name] = nlp.seconds + seconds
        costs[name] = cost
        steps[name] = _statistics(stats)
        result["tolerance"][name] = {"tol": tol, "cost_matched": matched}
        # the compiled variant starts at the virtual machine's tolerance: each try compiles the
        # C code again, which takes minutes on the large problems
        tolerances = TOLERANCES[TOLERANCES.index(tol) :]

        def solve(solver: casadi.Function = solver) -> tuple[float, Any]:
            seconds, _, stats = nlp.solve(solver)
            return seconds, stats

        solves[name] = solve
    times: dict[str, list[float]] = {name: [] for name in solves}
    casadi_stats: dict[str, Any] = {}
    for _ in range(ROUNDS):
        for name, solve in solves.items():
            seconds, outcome = solve()
            times[name].append(seconds)
            if name.startswith("casadi"):
                casadi_stats[name] = outcome
    for name, stats in casadi_stats.items():
        steps[name]["t_wall"] = _statistics(stats)["t_wall"]
    result |= {
        "build": builds,
        "solve_median": {name: statistics.median(t) for name, t in times.items()},
        "solve_min": {name: min(t) for name, t in times.items()},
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
    start_environment["casadi"] = casadi.__version__
    results = []
    for name in names or list(PROBLEMS):
        result = run(PROBLEMS[name](), code_folder)
        results.append(result)
        median = result["solve_median"]
        print(
            f"{name:20s} "
            + ", ".join(
                f"{backend} {1000 * median[backend]:8.2f} ms (build {result['build'][backend]:6.2f} s)"
                for backend in median
            )
            + f"; IPOPT iterations {result['steps']['casadi-vm']['iterations']}"
            f"/{result['steps']['casadi-jit']['iterations']}, tol "
            f"{result['tolerance']['casadi-vm']['tol']:g}/{result['tolerance']['casadi-jit']['tol']:g}",
            flush=True,
        )
        timings = {
            "environment": start_environment,
            "load_at_end": bench.load(),
            "results": results,
        }
        (output / "timings_casadi.json").write_text(json.dumps(timings, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
