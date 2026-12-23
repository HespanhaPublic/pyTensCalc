"""Timings of pytenscalc on problems from TensCalc's examples, for comparison with
``bench_tenscalc.m``.

Run from the repository root::

    uv run python benchmarks/bench_pytenscalc.py OUTPUT_FOLDER

It writes the problem data to ``OUTPUT_FOLDER/data_<problem>.mat`` (read by ``bench_tenscalc.m``),
the generated code to ``OUTPUT_FOLDER/code``, and the timings to
``OUTPUT_FOLDER/timings_pytenscalc.json``: ``{"environment": ..., "load_at_end": ...,
"results": [...]}``, where the environment records the machine, the power source, the CPU load, the
compiler, the versions and the git commit, and each result the load before its build and its
solves and the solver's ``get_parameters()``.

For each problem and backend it measures the time to build the solver (generation and, for C,
compilation), the median time of repeated solves, the time spent inside the generated methods
during one solve, and the time of a call to a generated method with nothing to compute, which
estimates the cost of one call from the Python loop.
"""

from __future__ import annotations

import datetime
import importlib.util
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io

import pytenscalc as tc
from pytenscalc.solvers.ipm_solver import ADD_EYE_DEFAULT, ipm_solve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import mpc_dcmotor
import mpc_quadcopter
import mpc_unicycle
import mpcmhe_dcmotor
import mpcmhe_unicycle

# the JAX backend, when JAX is installed (it has no recent version for macOS on Intel: there the
# script runs in an environment with Python 3.13 and JAX 0.4.38)
HAS_JAX = importlib.util.find_spec("jax") is not None
MAX_REPEATS = 20
MIN_REPEATS = 3
SECONDS_OF_REPEATS = 2.0


@dataclass
class Problem:
    """A benchmark problem: its data, and a function that declares it.

    Attributes:
        name (str): name of the problem (also the generated class's name).
        data (dict[str, np.ndarray]): parameters and initial values, by variable name.
        build (Callable[..., type]): ``build(backend, folder)`` returns the solver class.
        mu0 (float): initial barrier parameter.
        max_iter (int): maximum number of Newton steps.
        sizes (dict[str, int]): sizes of the problem, saved with the data.
        backends (tuple[str, ...]): the backends to time (the dense formats, ``python`` and
            ``jax``, are too slow for large sparse problems); ``jax`` only when JAX is installed.
    """

    name: str
    data: dict[str, np.ndarray]
    build: Callable[..., type]
    mu0: float = 1.0
    max_iter: int = 100
    sizes: dict[str, int] = field(default_factory=dict)
    backends: tuple[str, ...] = (
        ("python", "python-sparse", "python-scipy", "jax", "c")
        if HAS_JAX
        else ("python", "python-sparse", "python-scipy", "c")
    )


# the rule of TensCalc, to compare the same method (the default is "inertia_refinement")
REGULARIZATION = "curvature"


def sls_box(N: int, n: int) -> Problem:
    """``sls.m``: least squares with box constraints, ``min |Ax-b|^2/N, 0 <= x <= 0.05``."""
    rng = np.random.default_rng(0)
    data = {"A": rng.random((N, n)), "b": rng.random(N), "x": 0.02 * rng.random(n)}
    A = tc.variable("A", N, n)
    b = tc.variable("b", N)
    x = tc.variable("x", n)
    cost = tc.sum_squares(A @ x - b) / N

    def build(backend: str, folder: Path) -> type:
        return tc.optimize(
            objective=cost, variables=[x], constraints=[x >= 0, x <= 0.05], parameters=[A, b],
            outputs={"J": cost, "x": x}, options=tc.OptimizeOptions(verbose_level=0, regularization=REGULARIZATION),
            backend=backend, classname=f"sls_box_{N}_{n}", folder=folder,
        )  # fmt: skip

    return Problem(f"sls_box_{N}_{n}", data, build, 1.0, 30, {"N": N, "n": n})


def _smoothing_data(N: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(1)
    times = np.cumsum(np.ceil(rng.random(N)))
    measured = np.round(5 * np.sin(np.abs(times - 100) / 5) + rng.standard_normal(N))
    outliers = rng.random(N) < 0.1
    measured[outliers] = np.round(10 * rng.standard_normal(outliers.sum()))
    return {"measurement": measured, "dt1": 1 / np.diff(times)}


def l2_smoothing(N: int) -> Problem:
    """L2 part of ``l1l2estimationCS.m``: unconstrained smoothing."""
    data = _smoothing_data(N) | {"weight2acceleration": np.array(10.0), "position": np.zeros(N)}
    measurement = tc.variable("measurement", N)
    dt1 = tc.variable("dt1", N - 1)
    weight2 = tc.variable("weight2acceleration", nonneg=True)
    position = tc.variable("position", N)
    velocity = (position[1:] - position[:-1]) * dt1
    acceleration = (velocity[1:] - velocity[:-1]) * dt1[:-1]
    cost = tc.sum_squares(measurement - position) + weight2 * tc.sum_squares(acceleration)

    def build(backend: str, folder: Path) -> type:
        return tc.optimize(
            objective=cost, variables=[position], parameters=[measurement, dt1, weight2],
            outputs={"J": cost, "position": position},
            options=tc.OptimizeOptions(verbose_level=0, regularization=REGULARIZATION),
            backend=backend, classname=f"l2_{N}", folder=folder,
        )  # fmt: skip

    return Problem(f"l2_{N}", data, build, 0.1, 100, {"N": N})


def l1l2_smoothing(N: int) -> Problem:
    """L1-L2 part of ``l1l2estimationCS.m``: smoothing with L1 terms as constraints."""
    rng = np.random.default_rng(2)
    data = _smoothing_data(N) | {
        "weight1acceleration": np.array(1.0),
        "weight2acceleration": np.array(10.0),
        "weight1noise": np.array(1.0),
        "position": rng.random(N),
        "noise1": rng.random(N),
        "acceleration1": rng.random(N - 2),
        "noise1abs": np.full(N, 10.0),
        "acceleration1abs": np.full(N - 2, 10.0),
    }
    measurement = tc.variable("measurement", N)
    dt1 = tc.variable("dt1", N - 1)
    weight1acceleration = tc.variable("weight1acceleration", nonneg=True)
    weight2 = tc.variable("weight2acceleration", nonneg=True)
    weight1noise = tc.variable("weight1noise", nonneg=True)
    position = tc.variable("position", N)
    noise1 = tc.variable("noise1", N)
    acceleration1 = tc.variable("acceleration1", N - 2)
    noise1abs = tc.variable("noise1abs", N)
    acceleration1abs = tc.variable("acceleration1abs", N - 2)
    velocity = (position[1:] - position[:-1]) * dt1
    acceleration = (velocity[1:] - velocity[:-1]) * dt1[:-1]
    cost = (
        tc.sum_squares(measurement - position - noise1)
        + weight2 * tc.sum_squares(acceleration - acceleration1)
        + weight1noise * tc.sum(noise1abs)
        + weight1acceleration * tc.sum(acceleration1abs)
    )

    def build(backend: str, folder: Path) -> type:
        return tc.optimize(
            objective=cost,
            variables=[position, noise1, acceleration1, noise1abs, acceleration1abs],
            constraints=[noise1 <= noise1abs, noise1 >= -noise1abs,
                         acceleration1 <= acceleration1abs, acceleration1 >= -acceleration1abs],
            parameters=[measurement, dt1, weight1acceleration, weight2, weight1noise],
            outputs={"J": cost, "position": position},
            options=tc.OptimizeOptions(verbose_level=0, regularization=REGULARIZATION, scale_cost=1, gap_tolerance=1e-3),
            backend=backend, classname=f"l1l2_{N}", folder=folder,
        )  # fmt: skip

    return Problem(f"l1l2_{N}", data, build, 1.0, 100, {"N": N})


def mpc_unicycle_problem(T: int) -> Problem:
    """``mpcmhe/mpc_unicycle.m``: the first MPC solve, from the cold start, with a horizon of
    ``T`` samples (``examples/mpc_unicycle.py``); its Newton matrix is block banded."""
    x, u = mpc_unicycle.cold_start(T)
    data = {
        "Ts": np.array(mpc_unicycle.SAMPLING_TIME),
        "v": np.array(mpc_unicycle.SPEED),
        "d": mpc_unicycle.TARGET_VELOCITY,
        "xinit": mpc_unicycle.X_INIT,
        "max_u": np.array(mpc_unicycle.MAX_U),
        "x": x,
        "u": u,
    }

    def build(backend: str, folder: Path) -> type:
        # the MATLAB example's rule, as in the published timings
        return mpc_unicycle.build_solver(
            folder, backend, T, f"mpc_unicycle_{T}", regularization="inertia"
        )

    return Problem(
        f"mpc_unicycle_{T}",
        data,
        build,
        mpc_unicycle.MU0,
        mpc_unicycle.MAX_ITER,
        {"T": T},
        ("python-sparse", "python-scipy", "c"),
    )


class _Recorder:
    """Stands for a solver in an example's ``set_data``: records the values it sets."""

    values: dict[str, np.ndarray]

    def __init__(self) -> None:
        self.values = {}

    def set(self, **values: Any) -> None:
        self.values.update({name: np.asarray(value, dtype=float) for name, value in values.items()})


def _fixed_data(example: Any) -> dict[str, np.ndarray]:
    """The parameters that an example's ``set_data`` sets.

    Args:
        example (Any): the example's module.

    Returns:
        dict[str, np.ndarray]: the values, by variable name.
    """
    recorder = _Recorder()
    example.set_data(recorder)
    return recorder.values


# the backends of the MPC problems (the dense formats are too slow for them)
MPC_BACKENDS = ("python-sparse", "python-scipy", "c")


def mpc_dcmotor_problem(T: int) -> Problem:
    """``mpcmhe/mpc_dcmotor.m``: the first MPC solve, from the cold start, with a horizon of ``T``
    samples (``examples/mpc_dcmotor.py``); a linear-quadratic problem."""
    example = mpc_dcmotor
    x, u = example.cold_start(T)
    data = _fixed_data(example) | {
        "xinit": example.X_INIT,
        "ref": example.reference_angle(example.SAMPLING_TIME * np.arange(T)),
        "x": x,
        "u": u,
    }

    def build(backend: str, folder: Path) -> type:
        return example.build_solver(
            folder, backend, T, f"mpc_dcmotor_{T}", regularization=REGULARIZATION
        )

    return Problem(
        f"mpc_dcmotor_{T}",
        data,
        build,
        example.MU0,
        example.MAX_ITER,
        {"T": T},
        MPC_BACKENDS,
    )


def mpc_quadcopter_problem(T: int) -> Problem:
    """``mpcmhe/mpc_quadcopter.m``: the first MPC solve, from the example's starting point, with a
    horizon of ``T`` samples (``examples/mpc_quadcopter.py``); nonlinear through the thrust."""
    example = mpc_quadcopter
    p, u, positive2 = example.initial_values(example.P_INIT, example.V_INIT, T)
    data = _fixed_data(example) | {
        "pinit": example.P_INIT,
        "vinit": example.V_INIT,
        "p": p,
        "u": u,
        "positive2": positive2,
    }

    def build(backend: str, folder: Path) -> type:
        return example.build_solver(
            folder, backend, T, f"mpc_quadcopter_{T}", regularization=REGULARIZATION
        )

    return Problem(
        f"mpc_quadcopter_{T}",
        data,
        build,
        example.MU0,
        example.MAX_ITER,
        {"T": T},
        MPC_BACKENDS,
    )


def mpcmhe_dcmotor_problem(T: int, L: int) -> Problem:
    """``mpcmhe/mpcmhe_dcmotor.m``: the first MPC-MHE solve (an equilibrium with latent states),
    with horizons ``T`` forward and ``L`` backward (``examples/mpcmhe_dcmotor.py``). The past
    comes from the example's first ``L`` steps (zero control, its random disturbances and noises
    from the seeded stream), the starting point from its cold start."""
    example = mpcmhe_dcmotor
    stream = np.random.RandomState(5489)
    start = example.cold_start(stream, T, L)
    state = example.X_INIT.copy()
    y_past = []
    for _ in range(L):
        disturbance = 0.1 * stream.standard_normal()
        noise = 0.2 * stream.standard_normal()
        y_past.append(state[0] + noise)  # measured at the start of the interval
        state = example.simulate(state, disturbance)
    Ts = example.SAMPLING_TIME
    data = (
        _fixed_data(example)
        | {
            "ref": example.reference_angle(L * Ts + Ts * np.arange(T)),
            "uPast": np.zeros((example.NU, L)),
            "yPast": np.array(y_past)[None, :],
        }
        | start
    )

    def build(backend: str, folder: Path) -> type:
        return example.build_solver(folder, backend, T, L, f"mpcmhe_dcmotor_{T}_{L}")

    return Problem(
        f"mpcmhe_dcmotor_{T}_{L}",
        data,
        build,
        example.MU0,
        example.MAX_ITER,
        {"T": T, "L": L},
        MPC_BACKENDS,
    )


def mpcmhe_unicycle_problem(T: int, L: int) -> Problem:
    """``mpcmhe/mpcmhe_unicycle.m``: the first MPC-MHE solve (a nonlinear equilibrium with latent
    states), with horizons ``T`` forward and ``L`` backward (``examples/mpcmhe_unicycle.py``,
    which factors with LDL, ``factorization="normal_equations"``). The past comes from the example's first ``L`` steps
    (the pursuer still, the evader moving at ``(max_d, 0)``, noises from the seeded generator),
    the starting point from its last random draw."""
    example = mpcmhe_unicycle
    rng = np.random.default_rng(0)
    Ts = example.SAMPLING_TIME
    state = np.array([0.0, 0.0, 0.0, 2 + L * Ts * example.SPEED, 2.0])
    y_past = []
    start = None
    for step in range(L):
        start = example.cold_start(rng, state, T, L)
        disturbance = np.array([example.MAX_D, 0.0]) if step + 1 < L else np.zeros(example.ND)
        noise = example.NOISE * rng.standard_normal(example.NY)
        y_past.append(state[[0, 1, 3, 4]] + noise)  # measured at the start of the interval
        state = example.simulate(state, 0.0, disturbance)
    data = (
        _fixed_data(example)
        | {"uPast": np.zeros((example.NU, L)), "yPast": np.array(y_past).T}
        | start
    )

    def build(backend: str, folder: Path) -> type:
        return example.build_solver(folder, backend, T, L, f"mpcmhe_unicycle_{T}_{L}")

    return Problem(
        f"mpcmhe_unicycle_{T}_{L}",
        data,
        build,
        example.MU0,
        example.MAX_ITER,
        {"T": T, "L": L},
        MPC_BACKENDS,
    )


def mpc_problems() -> list[Problem]:
    """The MPC and MPC-MHE examples at their sizes and at larger ones, as functions of the horizons
    (the example's and about 5 times larger; 2 times for ``mpcmhe_unicycle``,
    which does not converge in 500 Newton steps at T = 400 and L = 150); the larger sizes run on
    ``c`` only.

    Returns:
        list[Problem]: the problems.
    """
    problems = [
        mpc_dcmotor_problem(30),
        mpc_quadcopter_problem(100),
        mpcmhe_dcmotor_problem(60, 40),
        mpcmhe_unicycle_problem(80, 30),
    ]
    large = [
        mpc_dcmotor_problem(150),
        mpc_quadcopter_problem(500),
        mpcmhe_dcmotor_problem(300, 200),
        mpcmhe_unicycle_problem(160, 60),
    ]
    for problem in large:
        problem.backends = ("c",)
    return problems + large


class _TimedProxy:
    """Forwards attribute access to a solver, timing the calls to its generated methods."""

    _target: Any
    calls: int
    seconds: float

    def __init__(self, target: Any) -> None:
        self._target = target
        self.calls = 0
        self.seconds = 0.0

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._target, name)
        if not callable(attribute):
            return attribute

        def timed(*args: Any) -> Any:
            start = time.perf_counter()
            value = attribute(*args)
            self.seconds += time.perf_counter() - start
            self.calls += 1
            return value

        return timed


def _command(*arguments: str) -> str | None:
    """Output of a command, stripped, or ``None`` if it fails."""
    try:
        completed = subprocess.run(
            arguments, check=False, capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def load() -> dict[str, Any]:
    """Load of the machine now: load averages and, on macOS, the CPU utilization over one
    second (``top``) and the power source (``pmset``)."""
    state: dict[str, Any] = {"load_average": list(os.getloadavg())}
    if sys.platform == "darwin":
        top = _command("top", "-l", "2", "-n", "0", "-s", "1")
        usage = [line for line in (top or "").splitlines() if line.startswith("CPU usage")]
        state["cpu_usage"] = usage[-1].removeprefix("CPU usage: ").strip() if usage else None
        battery = _command("pmset", "-g", "batt")
        state["power"] = battery.splitlines()[0] if battery else None
    return state


def environment() -> dict[str, Any]:
    """The machine, the software and the code the benchmark runs on (no host name)."""
    root = Path(__file__).resolve().parents[1]
    machine: dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
    }
    if sys.platform == "darwin":
        for key, name in [
            ("model", "hw.model"),
            ("cpu", "machdep.cpu.brand_string"),
            ("physical_cpus", "hw.physicalcpu"),
            ("memory_bytes", "hw.memsize"),
            ("l3_cache_bytes", "hw.l3cachesize"),
        ]:
            machine[key] = _command("sysctl", "-n", name)
    status = _command("git", "-C", str(root), "status", "--porcelain")
    return {
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "machine": machine,
        "compiler": (_command("cc", "--version") or "").split("\n")[0] or None,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "jax": _jax_version(),
        "pytenscalc_commit": _command("git", "-C", str(root), "rev-parse", "HEAD"),
        "uncommitted_changes": None if status is None else bool(status),
        "load": load(),
    }


def run(problem: Problem, backend: str, folder: Path) -> dict[str, Any]:
    """Build and time one problem on one backend.

    Args:
        problem (Problem): the problem.
        backend (str): ``"python"``, ``"python-sparse"``, ``"python-scipy"``, ``"jax"``, ``"c"``
            or ``"c-blocks"``.
        folder (Path): where the generated code goes.

    Returns:
        dict[str, Any]: the timings (seconds; ``solve_first`` is the first solve, which on the
            JAX backend includes the compilation of its loop), the exit reason, the number of Newton
            steps, the load of the machine before the build and before the solves, and the
            solver's ``get_parameters()``.
    """
    load_before_build = load()
    start = time.perf_counter()
    solver_class = problem.build(backend, folder)
    build_seconds = time.perf_counter() - start
    solver = solver_class()
    solver.set(**problem.data)
    load_before_solves = load()
    start = time.perf_counter()
    solver.solve(mu0=problem.mu0, max_iter=problem.max_iter)
    first = time.perf_counter() - start
    repeats = int(min(MAX_REPEATS, max(MIN_REPEATS, SECONDS_OF_REPEATS / first)))
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = solver.solve(mu0=problem.mu0, max_iter=problem.max_iter)
        times.append(time.perf_counter() - start)
    # time spent inside the generated methods, during one solve
    proxy = _TimedProxy(solver)
    start = time.perf_counter()
    ipm_solve(
        proxy,
        solver.options,
        solver.sizes,
        problem.mu0,
        problem.max_iter,
        ADD_EYE_DEFAULT,
        solver.variant,
    )
    proxied_seconds = time.perf_counter() - start
    # cost of a call to a generated method with nothing to compute (the value is cached)
    solver._get_norminf_gradient()
    start = time.perf_counter()
    for _ in range(1000):
        solver._get_norminf_gradient()
    empty_call = (time.perf_counter() - start) / 1000
    outputs = solver.get_outputs()
    return {
        "problem": problem.name,
        "sizes": problem.sizes,
        "backend": backend,
        "build": build_seconds,
        "solve_first": first,
        "solve_median": statistics.median(times),
        "solve_min": min(times),
        "repeats": repeats,
        "reason": int(result.reason),
        "newton_steps": result.iterations,
        "cost": float(outputs["J"]),
        "calls_per_solve": proxy.calls,
        "seconds_in_generated_methods": proxy.seconds,
        "seconds_proxied_solve": proxied_seconds,
        "empty_call": empty_call,
        "load_before_build": load_before_build,
        "load_before_solves": load_before_solves,
        "parameters": solver.get_parameters(),
    }


def _jax_version() -> str | None:
    """Version of JAX, ``None`` when it is not installed."""
    if not HAS_JAX:
        return None
    import jax

    return jax.__version__


def main(output: Path) -> None:
    """Run every problem on its backends, with ``c-blocks`` wherever ``c`` runs, and save the
    data and timings.

    Args:
        output (Path): output folder.
    """
    output.mkdir(parents=True, exist_ok=True)
    code_folder = output / "code"
    shutil.rmtree(code_folder, ignore_errors=True)
    code_folder.mkdir()
    large = l1l2_smoothing(1000)
    large.backends = ("python-sparse", "python-scipy", "c")  # not the dense ones
    problems = [
        sls_box(400, 32),
        l2_smoothing(200),
        l1l2_smoothing(200),
        large,
        mpc_unicycle_problem(200),
        *mpc_problems(),
    ]
    for problem in problems:
        # c-blocks wherever c runs, right after it
        if "c" in problem.backends and "c-blocks" not in problem.backends:
            backends = list(problem.backends)
            backends.insert(backends.index("c") + 1, "c-blocks")
            problem.backends = tuple(backends)
    start_environment = environment()
    results = []
    for problem in problems:
        scipy.io.savemat(output / f"data_{problem.name}.mat", problem.data | problem.sizes)
        for backend in problem.backends:
            result = run(problem, backend, code_folder)
            results.append(result)
            print(
                f"{problem.name:16s} {backend:13s} build {result['build']:8.2f} s, "
                f"solve {1000 * result['solve_median']:8.2f} ms, "
                f"{result['newton_steps']:3d} steps, exit reason {result['reason']}, "
                f"in generated methods {1000 * result['seconds_in_generated_methods']:8.2f} ms "
                f"({result['calls_per_solve']} calls, "
                f"{1e6 * result['empty_call']:.1f} us per empty call)",
                flush=True,
            )
    timings = {"environment": start_environment, "load_at_end": load(), "results": results}
    (output / "timings_pytenscalc.json").write_text(json.dumps(timings, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
