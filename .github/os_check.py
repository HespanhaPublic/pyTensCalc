"""Check that the C backend builds and runs on this machine, with a given C compiler.

Run from the repository root: ``uv run python .github/os_check.py <compiler>``. Each check builds
solvers with the C backend and compares them with the Python backend, or the C solver loop with
the Python loop on the same compiled computations:

- a computation (a value and a gradient) against numpy;
- least squares with ``x >= 0`` against the Python backend;
- a matrix game (equilibrium: LU with guarded pivots and refinement);
- a min-max with the inertia check (LDL);
- a larger problem (``l1l2_200`` of the benchmarks: loops, many group functions), with its build
  time;
- the cache and a fixed folder while a library is loaded (Windows locks loaded DLLs);
- the backend ``c-blocks`` (loop nests over blocks): the computation, least squares and the larger
  problem again, and the MPC-MHE of ``examples/mpcmhe_dcmotor.py`` with the equilibrium solver
  (the stage LU) and the min-max solver (the stage LDL), each against ``c``.

Every check runs; the script fails at the end if any of them failed.
"""

from __future__ import annotations

import importlib
import os
import platform
import sys
import tempfile
import time
import traceback
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np

import pytenscalc as tc
from pytenscalc.codegen import Computation, compile_c
from pytenscalc.solvers.cache import cache_entries, clear_cache

ROOT = Path(__file__).resolve().parents[1]
FOLDER = Path(tempfile.mkdtemp(prefix="os_check_"))

# least squares data
N, n = 20, 4
RNG = np.random.default_rng(0)
A1 = RNG.standard_normal((N, n))  # shape: (N, n)
b1 = RNG.standard_normal(N)  # shape: (N,)
A = tc.variable("A", N, n)
b = tc.variable("b", N)
x = tc.variable("x", n)
J = ((A @ x - b) ** 2).sum()


def least_squares(name: str, folder: Path | None = None, cache: bool | Path = False, **kw) -> type:
    """A least-squares solver with ``x >= 0`` on the C backend (or ``kw["backend"]``)."""
    kw.setdefault("backend", "c")
    return tc.optimize(
        J, [x], constraints=[x >= 0], parameters=[A, b], outputs={"x": x}, classname=name,
        folder=folder, cache=cache, **kw,
    )  # fmt: skip


def solve_least_squares(solver_class: type) -> np.ndarray:
    """Solve the least-squares problem; returns ``x``."""
    solver = solver_class()
    solver.set(A=A1, b=b1, x=np.ones(n))
    result = solver.solve(max_iter=50)
    assert result.status == tc.Status.SUCCESS, result.message
    return solver.get_outputs()["x"]


def compare_loops(solver_class: type, data: dict, mu0: float = 1.0, max_iter: int = 100) -> str:
    """Run the Python loop and the C loop on two instances of a C solver; same status and
    steps, outputs within 1e-8. Returns a summary."""
    python_solver = solver_class()
    c_solver = solver_class()
    python_solver.set(**data)
    c_solver.set(**data)
    python_result = python_solver.solve(mu0, max_iter, loop="python")
    c_result = c_solver.solve(mu0, max_iter)
    assert c_result.status == python_result.status, (c_result.message, python_result.message)
    assert c_result.iterations == python_result.iterations
    python_outputs = python_solver.get_outputs()
    c_outputs = c_solver.get_outputs()
    difference = max(
        float(np.max(np.abs(np.asarray(c_outputs[k]) - np.asarray(v)), initial=0.0))
        for k, v in python_outputs.items()
    )
    assert difference <= 1e-8, f"outputs differ by {difference:.1e}"
    return (
        f"{c_result.message}, {c_result.iterations} iterations, "
        f"C and Python loops differ by {difference:.1e}"
    )


def check_computation(compiler: str, blocks: bool = False) -> str:
    M = tc.variable("M", 3, 3)
    y = tc.variable("y", 3)
    f = ((M @ y) ** 2).sum()
    code = Computation()
    code.declare_set(M)
    code.declare_set(y)
    code.declare_get(f, "get_f")
    code.declare_get(f.gradient(y), "get_g")
    name = "check_blocks" if blocks else "check"
    computation = compile_c(code, name, FOLDER / name, compiler=compiler, blocks=blocks)()
    M0 = np.arange(9.0).reshape(3, 3) + np.eye(3)  # shape: (3, 3)
    y0 = np.array([1.0, -2.0, 0.5])  # shape: (3,)
    computation.set_M(M0)
    computation.set_y(y0)
    np.testing.assert_allclose(computation.get_f(), np.sum((M0 @ y0) ** 2))
    np.testing.assert_allclose(computation.get_g(), 2 * M0.T @ (M0 @ y0))
    return "value and gradient match numpy"


def check_least_squares(compiler: str, backend: str = "c") -> str:
    python_x = solve_least_squares(least_squares("sls_python", backend="python"))
    name = f"sls_{backend.replace('-', '_')}"
    c_x = solve_least_squares(least_squares(name, FOLDER / name, backend=backend))
    np.testing.assert_allclose(c_x, python_x, atol=1e-6)
    return f"matches the Python backend ({np.max(np.abs(c_x - python_x)):.1e})"


def check_equilibrium(compiler: str) -> str:
    rows, columns = 8, 5
    M0 = np.random.default_rng(1).random((rows, columns))  # shape: (rows, columns)
    M = tc.variable("M", rows, columns)
    u = tc.variable("u", rows)
    d = tc.variable("d", columns)
    cost = u @ M @ d
    solver_class = tc.equilibrium(
        objective1=cost, objective2=-cost, variables1=[u], variables2=[d],
        constraints1=[tc.sum(u) == 1, u >= 0], constraints2=[tc.sum(d) == 1, d >= 0],
        parameters=[M], outputs={"u": u, "d": d, "J": cost},
        options=tc.EquilibriumOptions(verbose_level=0),
        backend="c", classname="game", folder=FOLDER / "game",
    )  # fmt: skip
    data = {"M": M0, "u": np.full(rows, 1 / rows), "d": np.full(columns, 1 / columns)}
    return compare_loops(solver_class, data)


def check_minmax(compiler: str) -> str:
    u = tc.variable("u")
    d = tc.variable("d")
    w = tc.variable("w")
    objective = w**2 - 2 * (d + 2) ** 2
    solver_class = tc.minmax(
        objective, [u], [d, w], [u > -2, u < 2], [d > -1, d < 1, w == u + d],
        outputs={"u": u, "d": d, "J": objective},
        options=tc.MinmaxOptions(
            verbose_level=0, regularization="inertia_refinement", scale_inequalities=False
        ),
        backend="c", classname="minmax", folder=FOLDER / "minmax",
    )  # fmt: skip
    return compare_loops(solver_class, {"u": 0.1, "d": 0.1, "w": 0.1})


def check_large(compiler: str, backend: str = "c") -> str:
    sys.path.insert(0, str(ROOT / "benchmarks"))
    bench = importlib.import_module("bench_pytenscalc")
    problem = bench.l1l2_smoothing(200)
    start = time.perf_counter()
    solver_class = problem.build(backend, FOLDER / f"large_{backend}")
    seconds = time.perf_counter() - start
    build = solver_class().get_parameters()["build"]
    summary = compare_loops(solver_class, problem.data, problem.mu0, problem.max_iter)
    return f"built in {seconds:.1f} s ({build['operands']} operands, {build['flags']}); {summary}"


def check_loaded_libraries(compiler: str) -> str:
    """Rebuild and remove libraries while they are loaded."""
    outcomes = []
    # the cache: a hit loads the entry's library again
    cache = FOLDER / "cache"
    first = least_squares("cached", cache=cache)
    loaded = first()
    second = least_squares("cached", cache=cache)
    solve_least_squares(second)
    outcomes.append(f"cache hit with the library loaded: ok ({len(cache_entries(cache))} entry)")
    # a fixed folder: a different problem built into it under the same name must run its own
    # code (a library is never loaded twice from the same path)
    folder = FOLDER / "fixed"
    y = tc.variable("y", 2)
    kept = None
    for shift in (0.0, 5.0):
        try:
            solver_class = tc.optimize(
                ((y - 1) ** 2).sum() + shift, [y], outputs={"J": ((y - 1) ** 2).sum() + shift},
                options=tc.OptimizeOptions(verbose_level=0), classname="same", folder=folder,
                backend="c",
            )  # fmt: skip
        except Exception as error:  # noqa: BLE001 (report every failure)
            outcomes.append(f"rebuild into a folder: FAILS ({_short(error)})")
            break
        solver = solver_class()
        solver.set(y=np.zeros(2))
        solver.solve()
        cost = float(solver.get_outputs()["J"])
        if shift == 0.0:
            kept = solver
        elif abs(cost - shift) < 1e-6:
            outcomes.append("rebuild into a folder with the library loaded: ok, new code")
        else:
            outcomes.append(f"rebuild into a folder: FAILS (runs the old code, J={cost})")
    # clearing the cache with the library loaded: entries in use are kept on Windows
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            removed = clear_cache(cache)
        left = len(cache_entries(cache))
        note = f"; {caught[0].message}" if caught else ""
        outcomes.append(
            f"clear the cache with the library loaded: ok ({removed} removed, {left} left{note})"
        )
    except Exception as error:  # noqa: BLE001 (report every failure)
        outcomes.append(f"clear the cache with the library loaded: FAILS ({_short(error)})")
    del loaded, kept
    failed = [o for o in outcomes if "FAILS" in o]
    assert not failed, "; ".join(outcomes)
    return "; ".join(outcomes)


def check_stages(compiler: str) -> str:
    """The first solve of the MPC-MHE (T = 10, L = 20) on ``c-blocks``, whose Newton matrices are
    factored on stages (LU for the equilibrium solver, LDL for the min-max solver), against
    ``c``: status 0 on both, the same Newton steps, outputs within 1e-6."""
    sys.path.insert(0, str(ROOT / "examples"))
    example = importlib.import_module("mpcmhe_dcmotor")
    horizon, backward = 10, 20
    times = example.SAMPLING_TIME * np.arange(backward)  # shape: (backward,)
    u_past = 2 * np.sin(times)[None, :]  # shape: (1, backward)
    y_past = (0.2 + 0.3 * times + 0.01 * np.cos(7 * times))[None, :]  # shape: (1, backward)
    summaries = []
    for formulation in ("equilibrium", "minmax"):
        results = {}
        for backend in ("c", "c-blocks"):
            name = f"mpcmhe_{formulation}_{backend.replace('-', '_')}"
            solver_class = example.build_solver(
                FOLDER / name, backend, horizon, backward, name, formulation=formulation
            )
            solver = solver_class()
            example.set_data(solver)
            start = example.cold_start(np.random.RandomState(5489), horizon, backward)
            t = backward * example.SAMPLING_TIME
            results[backend] = example.solve(solver, start, u_past, y_past, t, horizon)
        (c_result, c_outputs), (blocks_result, blocks_outputs) = results.values()
        assert c_result.status == 0 and blocks_result.status == 0, (
            c_result.message, blocks_result.message,
        )  # fmt: skip
        assert blocks_result.iterations == c_result.iterations
        difference = max(
            float(np.max(np.abs(np.asarray(blocks_outputs[k]) - np.asarray(v)), initial=0.0))
            for k, v in c_outputs.items()
        )
        assert difference <= 1e-6, f"{formulation}: outputs differ by {difference:.1e}"
        summaries.append(
            f"{formulation} {blocks_result.iterations} iterations, differ by {difference:.1e}"
        )
    return "; ".join(summaries)


def _short(error: Exception) -> str:
    """The first line of an error, with its type."""
    lines = str(error).strip().splitlines()
    return f"{type(error).__name__}: {lines[0] if lines else ''}"[:300]


CHECKS: dict[str, Callable[[str], str]] = {
    "computation": check_computation,
    "least squares": check_least_squares,
    "equilibrium": check_equilibrium,
    "minmax": check_minmax,
    "large": check_large,
    "loaded libraries": check_loaded_libraries,
    "computation (c-blocks)": lambda compiler: check_computation(compiler, blocks=True),
    "least squares (c-blocks)": lambda compiler: check_least_squares(compiler, "c-blocks"),
    "large (c-blocks)": lambda compiler: check_large(compiler, "c-blocks"),
    "stages (c-blocks)": check_stages,
}


def main(compiler: str) -> int:
    print(f"platform: {platform.platform()}, Python {platform.python_version()}")
    print(f"compiler: {compiler}")
    os.environ["CC"] = compiler  # for the solvers built without a compiler argument
    failures = 0
    for name, check in CHECKS.items():
        try:
            print(f"{name}: ok, {check(compiler)}", flush=True)
        except Exception as error:  # noqa: BLE001 (report every failure)
            failures += 1
            print(f"{name}: FAILED, {_short(error)}", flush=True)
            traceback.print_exc()
    print(f"{failures} of {len(CHECKS)} checks failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "cc"))
