"""The examples of the TensCalc paper solved with Ipopt through CasADi, as in the paper's comparison.

Each problem is written with CasADi's ``Opti`` stack, as in the paper's MATLAB scripts
(``Ipopt_lasso_ex.m``, ``Ipopt_smsvm_ex.m``, ``Ipopt_hw_model.m``, ``Ipopt_d_local.m`` and
``Ipopt_mpc_T.m``). It is solved on the same random instances, with the same starts, as the
pytenscalc example (``set_fixed`` and ``set_instance`` of its module, collected by
:class:`common.Collector`).

**Options.** As in the scripts, Ipopt runs with its default options, at most 100 iterations and no
output, and CasADi with its default options (the scripts found them the fastest: no ``expand``, no
just-in-time compilation).

**Statistics.** The solves repeat, as in the paper, until ``--repeats`` solves or ``--seconds``
have passed. Without the first 3 solves and the failures, the script reports the median of Ipopt's
own time (``t_wall_total`` and ``t_proc_total``, the latter the scripts'), the mean number of
iterations, and the number of failures (Ipopt's ``success`` false).

**Comparison of the costs.** Every instance is also solved by the pytenscalc example (``c``
backend). The script reports in how many of Ipopt's successes the cost is above or below
pytenscalc's by more than ``1e-4 (1 + |cost|)`` (pytenscalc stops at a duality gap of ``1e-5``),
and the instances that pytenscalc fails to solve and Ipopt solves. For the convex problems (lasso,
SVM, MPC), a higher cost is a point that is not a minimum. For the two nonconvex ones
(Hougen-Watson, localization), the two solvers may stop at different local minima.

Run from the repository root with (CasADi is in the dependency group ``bench``)::

    uv run --group bench python examples/tenscalc_paper/ipopt_casadi.py OUTPUT_FOLDER
        [--problems lasso svm ...] [--sizes 10 25 63] [--repeats 10000] [--seconds 60]

It writes ``OUTPUT_FOLDER/ipopt_casadi.json`` (updated after each size, and resumed: sizes already
measured are skipped).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import casadi
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import hougen_watson
import lasso
import localization
import mpc_arx
import svm

# (variables, parameters, cost, constraints): CasADi expressions of one problem, by name
Model = tuple[dict[str, Any], dict[str, Any], Any, list[Any]]


def lasso_model(opti: casadi.Opti, N: int) -> Model:
    """The lasso (:mod:`lasso`)."""
    K = lasso.FEATURES
    X = opti.parameter(N, K)
    y = opti.parameter(N)
    bound = opti.parameter()
    beta = opti.variable(K)
    abs_beta = opti.variable(K)
    J = casadi.sumsqr(y - X @ beta)
    constraints = [beta >= -abs_beta, beta <= abs_beta, casadi.sum1(abs_beta) <= bound]
    return {"beta": beta, "abs_beta": abs_beta}, {"X": X, "y": y, "bound": bound}, J, constraints


def svm_model(opti: casadi.Opti, N: int) -> Model:
    """The soft-margin SVM (:mod:`svm`)."""
    K = svm.FEATURES
    y = opti.parameter(N)
    X = opti.parameter(N, K)
    weight = opti.parameter()
    beta = opti.variable(K)
    b = opti.variable()
    zeta = opti.variable(N)
    J = casadi.sum1(zeta) / N + weight * casadi.sumsqr(beta)
    constraints = [y * (X @ beta + b) >= 1 - zeta, zeta >= 0]
    return (
        {"beta": beta, "b": b, "zeta": zeta},
        {"y": y, "X": X, "weight": weight},
        J,
        constraints,
    )


def hougen_watson_model(opti: casadi.Opti, N: int) -> Model:
    """The Hougen-Watson model identification (:mod:`hougen_watson`)."""
    tilde_abc = opti.parameter(N, 3)
    tilde_y = opti.parameter(N)
    weight = opti.parameter()
    beta_bounds = opti.parameter(5, 2)
    abc = opti.variable(N, 3)
    y = opti.variable(N)
    beta = opti.variable(5)
    J = casadi.sumsqr(tilde_y - y) + weight * casadi.sumsqr(tilde_abc - abc)
    a, b, c = abc[:, 0], abc[:, 1], abc[:, 2]
    constraints = [
        (1 + a * beta[1] + b * beta[2] + c * beta[3]) * y == b * beta[0] - c * beta[4],
        beta >= beta_bounds[:, 0],
        beta <= beta_bounds[:, 1],
    ]
    parameters = {
        "tilde_abc": tilde_abc,
        "tilde_y": tilde_y,
        "weight": weight,
        "beta_bounds": beta_bounds,
    }
    return {"abc": abc, "y": y, "beta": beta}, parameters, J, constraints


def localization_model(opti: casadi.Opti, N: int) -> Model:
    """The distance-based localization (:mod:`localization`)."""
    M = localization.M
    B = opti.parameter(3, M)
    tilde_d = opti.parameter(N, M)
    weight = opti.parameter()
    pbox = opti.parameter(3, 2)
    p = opti.variable(3, N)
    distances = casadi.horzcat(
        *[casadi.sqrt(casadi.sum1((p - casadi.repmat(B[:, i], 1, N)) ** 2)).T for i in range(M)]
    )  # shape: (N, M)
    v = p[:, 1:] - p[:, :-1]
    a = v[:, 1:] - v[:, :-1]
    J = casadi.sumsqr(tilde_d - distances) + weight * casadi.sumsqr(a)
    # entry by entry (CasADi reads an inequality between matrices as a semidefinite one)
    constraints = [
        casadi.vec(p) >= casadi.vec(casadi.repmat(pbox[:, 0], 1, N)),
        casadi.vec(p) <= casadi.vec(casadi.repmat(pbox[:, 1], 1, N)),
    ]
    parameters = {"B": B, "tilde_d": tilde_d, "weight": weight, "pbox": pbox}
    return {"p": p}, parameters, J, constraints


def mpc_arx_model(opti: casadi.Opti, N: int) -> Model:
    """The MPC of an ARX model (:mod:`mpc_arx`)."""
    n, T = mpc_arx.ORDER, N
    u_past = opti.parameter(n - 1)
    y0 = opti.parameter(n)
    lambda_u = opti.parameter()
    alpha = opti.parameter(n)
    beta = opti.parameter(n)
    umax = opti.parameter()
    u_future = opti.variable(T)
    y1 = opti.variable(T)
    y = casadi.vertcat(y0, y1)
    u = casadi.vertcat(u_past, u_future)
    J = casadi.sumsqr(y1) + lambda_u * casadi.sumsqr(u_future)
    constraints = [
        -umax <= u_future,
        u_future <= umax,
        y1 == mpc_arx.arx_constraint(y, u, alpha, beta, T, n),
    ]
    parameters = {
        "u_past": u_past,
        "y0": y0,
        "lambda_u": lambda_u,
        "alpha": alpha,
        "beta": beta,
        "umax": umax,
    }
    return {"u_future": u_future, "y1": y1}, parameters, J, constraints


# name -> (module, model, the paper's script)
PROBLEMS: dict[str, tuple[Any, Callable[[casadi.Opti, int], Model], str]] = {
    "lasso": (lasso, lasso_model, "Ipopt_lasso_ex"),
    "svm": (svm, svm_model, "Ipopt_smsvm_ex"),
    "hougen_watson": (hougen_watson, hougen_watson_model, "Ipopt_hw_model"),
    "localization": (localization, localization_model, "Ipopt_d_local"),
    "mpc_arx": (mpc_arx, mpc_arx_model, "Ipopt_mpc_T"),
}
CONVEX = ("lasso", "svm", "mpc_arx")
# costs of Ipopt and pytenscalc differ when they differ by more than COST_TOLERANCE (1 + |cost|):
# pytenscalc stops at a duality gap of 1e-5
COST_TOLERANCE = 1e-4


class IpoptSolver:
    """One problem of one size in CasADi's ``Opti``, with Ipopt.

    Attributes:
        opti (casadi.Opti): the problem.
        variables (dict[str, Any]): the optimization variables, by the example's names.
        parameters (dict[str, Any]): the parameters, by the example's names.
        cost (Any): the cost.
    """

    opti: casadi.Opti
    variables: dict[str, Any]
    parameters: dict[str, Any]
    cost: Any

    def __init__(self, name: str, N: int):
        _, model, _ = PROBLEMS[name]
        self.opti = casadi.Opti()
        self.variables, self.parameters, self.cost, constraints = model(self.opti, N)
        self.opti.minimize(self.cost)
        for constraint in constraints:
            self.opti.subject_to(constraint)
        self.opti.solver(
            "ipopt",
            {"print_time": False, "record_time": True},
            {"max_iter": 100, "print_level": 0, "sb": "yes"},
        )

    def solve(self, values: dict[str, np.ndarray]) -> tuple[bool, int, float, float, float]:
        """Solve from the parameters and start of an instance.

        Args:
            values (dict[str, np.ndarray]): the values given to the method ``set`` of the
                pytenscalc solver, by name.

        Returns:
            tuple[bool, int, float, float, float]: success, iterations, wall time and process
            time of Ipopt (seconds), and the cost at the solution.
        """
        for name, parameter in self.parameters.items():
            self.opti.set_value(parameter, values[name])
        for name, variable in self.variables.items():
            self.opti.set_initial(variable, values[name])
        try:
            solution = self.opti.solve()
            solver_statistics = solution.stats()
            cost = float(solution.value(self.cost))
        except RuntimeError:  # Opti raises when Ipopt does not succeed
            solver_statistics = self.opti.stats()
            cost = float("nan")
        return (
            bool(solver_statistics["success"]),
            int(solver_statistics["iter_count"]),
            float(solver_statistics["t_wall_total"]),
            float(solver_statistics["t_proc_total"]),
            cost,
        )


def instance(module: Any, rng: np.random.Generator, N: int) -> dict[str, np.ndarray]:
    """The parameters and start of a random instance of the pytenscalc example, by name."""
    collector = common.Collector()
    module.set_fixed(collector)
    module.set_instance(collector, rng, N)
    return collector.values


class PytenscalcSolver:
    """The pytenscalc example of one size on the ``c`` backend, for the costs of the same
    instances.

    Attributes:
        solver (Any): an instance of the generated class.
        keywords (dict[str, Any]): the arguments of ``solve``, as in the example.
    """

    solver: Any
    keywords: dict[str, Any]

    def __init__(self, name: str, N: int, folder: Path):
        module, _, _ = PROBLEMS[name]
        self.solver = module.build(N, backend="c", folder=folder)()
        self.keywords = {"mu0": 1.0, "max_iter": 100}
        if getattr(module, "INITIAL_REGULARIZATION", None) is not None:
            self.keywords["initial_regularization"] = module.INITIAL_REGULARIZATION

    def cost(self, values: dict[str, np.ndarray]) -> float:
        """The cost at pytenscalc's solution of an instance (NaN when the solve fails)."""
        self.solver.set(**values)
        result = self.solver.solve(**self.keywords)
        if not result.success:
            return float("nan")
        outputs = self.solver.get_outputs()
        return float(outputs["J"])


def measure(name: str, N: int, repeats: int, seconds: float) -> dict[str, Any]:
    """The timed solves of one problem at one size, each instance also solved by pytenscalc."""
    module, _, _ = PROBLEMS[name]
    start = time.perf_counter()
    ipopt = IpoptSolver(name, N)
    row: dict[str, Any] = {"N": N, "setup_time": time.perf_counter() - start}
    rng = np.random.default_rng(0)
    successes, iterations, wall, process, differences = [], [], [], [], []
    with tempfile.TemporaryDirectory() as folder:
        reference = PytenscalcSolver(name, N, Path(folder))
        end = time.perf_counter() + seconds
        while len(successes) < repeats and time.perf_counter() < end:
            values = instance(module, rng, N)
            success, count, wall_time, process_time, cost = ipopt.solve(values)
            expected = reference.cost(values)
            successes.append(success)
            iterations.append(count)
            wall.append(wall_time)
            process.append(process_time)
            differences.append((cost - expected) / (1 + abs(expected)))
    measured = range(common.IGNORE_FIRST, len(successes))
    kept = [k for k in measured if successes[k]]
    row["solves"] = len(successes)
    row["failures"] = sum(not successes[k] for k in measured)
    # successes whose cost differs from pytenscalc's (NaN where pytenscalc fails): above, for the
    # convex problems, points that are not minima; for the others, possibly other local minima
    row["higher_costs"] = int(sum(differences[k] > COST_TOLERANCE for k in kept))
    row["lower_costs"] = int(sum(differences[k] < -COST_TOLERANCE for k in kept))
    row["pytenscalc_failures"] = int(
        sum(bool(np.isnan(differences[k])) and successes[k] for k in measured)
    )
    row["median_time"] = statistics.median(wall[k] for k in kept) if kept else None
    row["median_process_time"] = statistics.median(process[k] for k in kept) if kept else None
    row["mean_iterations"] = statistics.mean(iterations[k] for k in kept) if kept else None
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="folder of ipopt_casadi.json")
    parser.add_argument("--problems", nargs="+", choices=list(PROBLEMS), default=list(PROBLEMS))
    parser.add_argument("--sizes", nargs="+", type=int, default=common.PAPER_SIZES)
    parser.add_argument("--repeats", type=int, default=10000, help="most solves per size")
    parser.add_argument("--seconds", type=float, default=60.0, help="time limit of the solves")
    arguments = parser.parse_args()

    arguments.output.mkdir(parents=True, exist_ok=True)
    path = arguments.output / "ipopt_casadi.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    results["casadi"] = casadi.__version__
    problems = results.setdefault("problems", {})
    for name in arguments.problems:
        entry = problems.setdefault(name, {"script": PROBLEMS[name][2], "rows": []})
        done = {row["N"] for row in entry["rows"]}
        for N in arguments.sizes:
            if N in done:
                continue
            row = measure(name, N, arguments.repeats, arguments.seconds)
            entry["rows"] = sorted(entry["rows"] + [row], key=lambda r: r["N"])
            print(
                f"{name} N = {N}: {1e6 * (row['median_time'] or float('nan')):.1f} us, "
                f"{row['mean_iterations'] or float('nan'):.1f} iterations, "
                f"{row['failures']} of {row['solves']} failed; costs above pytenscalc's "
                f"{row['higher_costs']}, below {row['lower_costs']}; pytenscalc failed "
                f"{row['pytenscalc_failures']}",
                flush=True,
            )
            path.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
