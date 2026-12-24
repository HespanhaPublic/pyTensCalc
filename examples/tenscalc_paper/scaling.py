"""How the examples of the TensCalc paper scale with their size.

This is the counterpart of the paper's figures of memory and solve time against ``N`` (its
``scalabilityPlots.m``). For each problem and each size ``N`` (default ``common.PAPER_SIZES``, the
paper's), the script builds the solver in a fresh folder and measures:

- the build time (code generation and compilation, seconds);
- the size of the generated C source and of the compiled library (bytes; the paper's "object code
  size" is the library's);
- the data memory: the C state, in doubles (the paper's ``sizeScratchbook``);
- the Newton matrix: its size, its nonzeros and those of its factor (``L``, ``D`` and ``L'`` of
  the LDL, as the paper counts them, or ``L`` and ``U`` of the LU of the equilibrium), with the
  ordering of the ``c`` backend;
- the solves of random instances, as the examples' ``main`` (until ``--repeats`` solves or
  ``--seconds`` have passed, the first 3 left out): median time, mean Newton steps and failures.

Each quantity gets an exponent ``b`` of ``a N^b`` fitted on its last 3 sizes, as the paper's
``complexityFit.m`` (which used MATLAB's robust fit; this one is plain least squares in ``a`` and
``b``).

With ``--paper FOLDER``, the paper's measurements are read from its ``.mat`` files
(``<script>_Ofast_LDL1_sm0_umf0_lp50_in100.mat``, the final figures) and fitted the same way; its
mean iterations become Newton steps (TensCalc's ``iter`` minus 1, as pytenscalc counts them).

Run from the repository root with (the plots need the dependency group ``examples``)::

    uv run --group examples python examples/tenscalc_paper/scaling.py OUTPUT_FOLDER
        [--problems lasso svm ...] [--sizes 10 25 63] [--backend c] [--repeats 10000]
        [--seconds 60] [--paper FOLDER] [--no-plots]

It writes ``OUTPUT_FOLDER/scaling.json`` (updated after each size, so that a long run can be read
while it goes, and resumed: sizes already measured are skipped) and, unless ``--no-plots``,
``OUTPUT_FOLDER/scaling_<problem>.png``, and prints a table of the exponents.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import scipy.optimize

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import hougen_watson
import lasso
import localization
import lqr_sparsity
import mpc_arx
import mpcmhe_arx
import mpcmhe_arx_minmax
import svm

from pytenscalc.codegen.core.factorizations import FactorSparsity
from pytenscalc.codegen.core.scalarization import scalarize
from pytenscalc.debugging.factor_checks import captured_computations


class Problem:
    """One example of the paper, with a uniform interface.

    Attributes:
        name (str): pytenscalc's name.
        script (str): the name of the paper's MATLAB script.
        module (Any): the example's module.
        formulation (str | None): for the LQR, ``"full"`` or ``"sparse"``.
    """

    name: str
    script: str
    module: Any
    formulation: str | None

    def __init__(self, name: str, script: str, module: Any, formulation: str | None = None):
        self.name = name
        self.script = script
        self.module = module
        self.formulation = formulation

    def build(self, N: int, backend: str, folder: Path) -> type:
        """The solver class for the size ``N``, generated in ``folder``."""
        keywords: dict[str, Any] = {"backend": backend, "folder": folder}
        if self.formulation is not None:
            keywords["formulation"] = self.formulation
        return self.module.build(N, classname=f"{self.name}_{N}", **keywords)

    def set_fixed(self, solver: Any) -> None:
        """Set the parameters that are the same for every instance."""
        if hasattr(self.module, "set_fixed"):
            self.module.set_fixed(solver)

    def instance_setter(self, N: int) -> Callable[[Any, np.random.Generator], Any]:
        """Sets a random instance of size ``N``."""
        if self.formulation is not None:
            return lambda s, r: self.module.set_instance(s, r, N, self.formulation)
        return lambda s, r: self.module.set_instance(s, r, N)

    @property
    def initial_regularization(self) -> Any:
        """The initial multiples of the identity given to ``solve`` (None: the default)."""
        value = getattr(self.module, "INITIAL_REGULARIZATION", None)
        if isinstance(value, dict):
            return value[self.formulation]
        return value


PROBLEMS = {
    p.name: p
    for p in (
        Problem("lasso", "lasso_ex", lasso),
        Problem("svm", "smsvm_ex", svm),
        Problem("hougen_watson", "hw_model", hougen_watson),
        Problem("localization", "d_local", localization),
        Problem("mpc_arx", "mpc_T", mpc_arx),
        Problem("mpcmhe_arx", "mpc_mhe_TL", mpcmhe_arx),
        Problem("mpcmhe_arx_minmax", "mpc_mhe_TL", mpcmhe_arx_minmax),
        Problem("lqr_full", "sparsity_full", lqr_sparsity, "full"),
        Problem("lqr_sparse", "sparsity_sparse", lqr_sparsity, "sparse"),
    )
}
# quantity -> (label, fitted)
QUANTITIES = {
    "build_time": ("build time [s]", False),
    "library_bytes": ("object code [bytes]", True),
    "state_doubles": ("data memory [doubles]", True),
    "matrix_size": ("Newton matrix size", False),
    "matrix_nonzeros": ("Newton matrix nonzeros", True),
    "factor_nonzeros": ("factor nonzeros", True),
    "median_time": ("median solve time [s]", True),
    "mean_iterations": ("mean Newton steps", False),
}
FIT_POINTS = 3  # complexityFit.m keeps the last 3 sizes


def newton_matrix(problem: Problem, N: int) -> dict[str, int]:
    """Size and nonzeros of the largest factored matrix of the solver (the Newton matrix), and of
    its factor, with the ordering of the ``c`` backend (minimum degree)."""

    class Adapter:
        def build(self, backend: str, folder: Path) -> type:
            return problem.build(N, backend, folder)

    best: dict[str, int] = {}
    for _, code in captured_computations(Adapter()):
        graph = code.graph()
        result = scalarize(graph, patterns_only=True)
        for k, node in enumerate(graph.nodes):
            factor = result.sparsities[k]
            if not isinstance(factor, FactorSparsity):
                continue
            matrix = result.sparsities[graph.operands[k][0]]
            if factor.n > best.get("matrix_size", -1):
                best = {
                    "matrix_size": int(factor.n),
                    "matrix_nonzeros": len(matrix.indices),
                    # as TensCalc's nnzLDL: L, D and L' (the packed factor holds L and D)
                    "factor_nonzeros": int(
                        2 * len(factor.indices) - factor.n
                        if factor.kind == "ldl"
                        else len(factor.indices)
                    ),
                }
    return best


def measure(problem: Problem, N: int, backend: str, repeats: int, seconds: float) -> dict:
    """The measurements of one problem at one size."""
    row: dict[str, Any] = {"N": N}
    with tempfile.TemporaryDirectory() as folder:
        start = time.perf_counter()
        Solver = problem.build(N, backend, Path(folder))
        row["build_time"] = time.perf_counter() - start
        sources = list(Path(folder).rglob("*.c"))
        libraries = [p for s in ("*.so", "*.dylib", "*.dll") for p in Path(folder).rglob(s)]
        row["source_bytes"] = sum(p.stat().st_size for p in sources) if sources else None
        row["library_bytes"] = sum(p.stat().st_size for p in libraries) if libraries else None
        build = getattr(Solver, "build", None)
        state_size = build.get("state_size") if isinstance(build, dict) else None
        row["state_doubles"] = state_size / 8 if state_size else None
        solver = Solver()
        problem.set_fixed(solver)
        stats = common.run_instances(
            solver,
            problem.instance_setter(N),
            np.random.default_rng(0),
            repeats,
            seconds,
            initial_regularization=problem.initial_regularization,
        )
    row.update(newton_matrix(problem, N))
    row["solves"] = len(stats.reasons)
    row["failures"] = stats.failures
    row["median_time"] = stats.median_time
    row["mean_iterations"] = stats.mean_iterations
    return row


def paper_measurements(folder: Path, script: str) -> list[dict] | None:
    """The paper's measurements of one script, as rows like :func:`measure`'s, or None."""
    import scipy.io

    path = folder / f"{script}_Ofast_LDL1_sm0_umf0_lp50_in100.mat"
    if not path.exists():
        return None
    stats = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)["stats"]
    rows = []
    for i, N in enumerate(np.atleast_1d(stats.N)):
        statistics = np.atleast_1d(stats.statistics)[i]
        row: dict[str, Any] = {"N": int(N)}
        factor = None
        for kind, suffix in (("ldl", "LDL"), ("lu", "LU")):
            entries = getattr(statistics, kind)
            if isinstance(entries, np.ndarray) and entries.size == 0:
                continue
            last = np.atleast_1d(entries)[-1]
            factor = (last, suffix)
            break
        if factor is not None:
            last, suffix = factor
            row["matrix_size"] = int(np.atleast_1d(last.sizeA)[0])
            row["matrix_nonzeros"] = int(last.nnzA)
            row["factor_nonzeros"] = int(getattr(last, f"nnz{suffix}"))
        row["state_doubles"] = float(statistics.sizeScratchbook)
        row["library_bytes"] = float(statistics.createGateway.dFileSize)
        row["build_time"] = float(statistics.time.cmexCS)
        status = np.atleast_1d(np.atleast_1d(stats.status)[i])
        row["solves"] = int(status.size)
        row["failures"] = int(np.count_nonzero(status))
        row["median_time"] = float(np.atleast_1d(stats.medianTime)[i])
        # TensCalc's iter counts the last test of the exit conditions as an iteration: its Newton
        # steps are iter - 1, as pytenscalc reports them
        row["mean_iterations"] = float(np.atleast_1d(stats.meanIter)[i]) - 1
        rows.append(row)
    return rows


def exponent(rows: list[dict], quantity: str) -> float | None:
    """The exponent ``b`` of ``a N^b`` fitted on the last ``FIT_POINTS`` sizes (least squares
    in ``a`` and ``b``, started from the line through the logarithms)."""
    points = [
        (r["N"], r[quantity])
        for r in rows
        if r.get(quantity) is not None and math.isfinite(r[quantity]) and r[quantity] > 0
    ]
    if len(rows) < 4 or len(points) < FIT_POINTS:
        return None  # complexityFit.m needs 4 sizes
    x, y = (np.array(v, dtype=float) for v in zip(*points[-FIT_POINTS:]))
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    scale = np.max(y)
    fit = scipy.optimize.least_squares(
        lambda p: (np.exp(p[0]) * x ** p[1] - y) / scale, [intercept, slope]
    )
    return float(fit.x[1])


def plot(problem: Problem, rows: list[dict], paper: list[dict] | None, folder: Path) -> None:
    """The figure of one problem: each quantity against ``N``, with the paper's."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [q for q in QUANTITIES if q != "matrix_size"]
    figure, axes = plt.subplots(2, 4, figsize=(16, 7), layout="constrained")
    for axis, quantity in zip(axes.flat, names):
        label, _ = QUANTITIES[quantity]
        for data, style, who in ((rows, "o-", "pytenscalc"), (paper, "s--", "TensCalc paper")):
            if not data:
                continue
            points = [(r["N"], r[quantity]) for r in data if r.get(quantity) is not None]
            if points:
                b = exponent(data, quantity) if QUANTITIES[quantity][1] else None
                legend = who + (f" (N^{b:.1f})" if b is not None else "")
                axis.plot(*zip(*points), style, label=legend)
        axis.set_xscale("log")
        if quantity != "mean_iterations":
            axis.set_yscale("log")
        axis.set_xlabel("N")
        axis.set_title(label)
        axis.grid(True, which="both", alpha=0.3)
        axis.legend(fontsize=8)
    for axis in list(axes.flat)[len(names) :]:
        axis.set_visible(False)
    figure.suptitle(f"{problem.name} ({problem.script} in the paper)")
    figure.savefig(folder / f"scaling_{problem.name}.png", dpi=120)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="folder of scaling.json and the plots")
    parser.add_argument("--problems", nargs="+", choices=list(PROBLEMS), default=list(PROBLEMS))
    parser.add_argument("--sizes", nargs="+", type=int, default=common.PAPER_SIZES)
    parser.add_argument("--backend", default="c", help="code generator (default: c)")
    parser.add_argument("--repeats", type=int, default=10000, help="most solves per size")
    parser.add_argument("--seconds", type=float, default=60.0, help="time limit of the solves")
    parser.add_argument("--paper", type=Path, help="folder of the paper's .mat files")
    parser.add_argument("--no-plots", action="store_true", help="write no plots")
    arguments = parser.parse_args()

    arguments.output.mkdir(parents=True, exist_ok=True)
    path = arguments.output / "scaling.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    results.setdefault("backend", arguments.backend)
    problems = results.setdefault("problems", {})
    for name in arguments.problems:
        problem = PROBLEMS[name]
        entry = problems.setdefault(name, {"script": problem.script, "rows": []})
        if arguments.paper is not None:
            entry["paper"] = paper_measurements(arguments.paper, problem.script)
        done = {row["N"] for row in entry["rows"]}
        for N in arguments.sizes:
            if N in done:
                continue
            row = measure(problem, N, arguments.backend, arguments.repeats, arguments.seconds)
            entry["rows"] = sorted(entry["rows"] + [row], key=lambda r: r["N"])
            print(
                f"{name} N = {N}: built in {row['build_time']:.1f} s, "
                f"{1e6 * row['median_time']:.1f} us, {row['mean_iterations']:.1f} steps, "
                f"{row['failures']} of {row['solves']} failed",
                flush=True,
            )
            path.write_text(json.dumps(results, indent=1))
        for who in ("rows", "paper"):
            if entry.get(who):
                entry[f"exponents_{who}"] = {
                    q: exponent(entry[who], q) for q, (_, fitted) in QUANTITIES.items() if fitted
                }
        path.write_text(json.dumps(results, indent=1))
        if not arguments.no_plots:
            plot(problem, entry["rows"], entry.get("paper"), arguments.output)

    fitted = [q for q, (_, f) in QUANTITIES.items() if f]
    print("\nexponents of N (pytenscalc / paper):")
    print(f"{'problem':15s}" + "".join(f"{q:>22s}" for q in fitted))
    for name, entry in problems.items():
        ours = entry.get("exponents_rows") or {}
        theirs = entry.get("exponents_paper") or {}

        def text(value: float | None) -> str:
            return "-" if value is None else f"{value:.1f}"

        print(
            f"{name:15s}"
            + "".join(f"{text(ours.get(q)) + ' / ' + text(theirs.get(q)):>22s}" for q in fitted)
        )


if __name__ == "__main__":
    main()
