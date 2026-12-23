"""The C backends ``c`` (scalar instructions) and ``c-blocks`` (loop nests over blocks) on the
benchmarks.

Run from the repository root::

    uv run python benchmarks/compare_c_blocks.py OUTPUT_FOLDER [PROBLEM ...]

For each problem and backend it measures the generation of the C code (Python) and its compilation
separately, the size of the C source and of the machine code (``__text`` on macOS, ``.text``
elsewhere), the size of the state, and, on the same data, the Newton steps, the cost and the solve
time (solves of the two backends interleaved, ``ROUNDS`` rounds; median and minimum), and the median
time per Newton step, the one to compare when the backends take different Newton steps or reach
different points (their paths then differ, not their speed). Results go to
``OUTPUT_FOLDER/compare_c_blocks.json``.
"""

from __future__ import annotations

import functools
import importlib
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_pytenscalc as bench

from pytenscalc.codegen.backends.c import c_backend, c_blocks

optimize_module = importlib.import_module("pytenscalc.solvers.optimize_solver")

# the variants compared: (name, backend, compiler flags or None for the default)
VARIANTS = (("c", "c", None), ("c-blocks", "c-blocks", None), ("c-blocks -O2", "c-blocks", "-O2"))
BACKENDS = tuple(name for name, _, _ in VARIANTS)
ROUNDS = 30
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
    "mpcmhe_dcmotor_60_40": lambda: bench.mpcmhe_dcmotor_problem(60, 40),
    "mpcmhe_dcmotor_300_200": lambda: bench.mpcmhe_dcmotor_problem(300, 200),
    "mpcmhe_unicycle_80_30": lambda: bench.mpcmhe_unicycle_problem(80, 30),
    "mpcmhe_unicycle_160_60": lambda: bench.mpcmhe_unicycle_problem(160, 60),
}


def text_bytes(library: Path) -> int | None:
    """Size of the machine code of a library (``__text`` or ``.text``), None if unknown."""
    try:
        if sys.platform == "darwin":
            output = subprocess.run(
                ["size", "-m", str(library)], capture_output=True, text=True, check=True
            ).stdout
            found = re.search(r"Section __text: (\d+)", output)
        else:
            output = subprocess.run(
                ["size", "-A", str(library)], capture_output=True, text=True, check=True
            ).stdout
            found = re.search(r"^\.text\s+(\d+)", output, re.MULTILINE)
    except (OSError, subprocess.CalledProcessError):
        return None
    return int(found.group(1)) if found else None


def build(
    problem: bench.Problem, backend: str, folder: Path, flags: str | None = None
) -> tuple[type, dict[str, Any]]:
    """Build a solver, timing the generation of the C code apart from the rest of the build
    (with the compiler flag ``flags`` instead of the default, when given)."""
    generation = {"seconds": 0.0}
    generators = {"c": c_backend.generate_c, "c-blocks": c_blocks.generate_c_blocks}
    original = generators[backend]

    def timed(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        generated = original(*args, **kwargs)
        generation["seconds"] += time.perf_counter() - start
        generation["generated"] = generated
        return generated

    if backend == "c":
        c_backend.generate_c = timed
    else:
        c_blocks.generate_c_blocks = timed
    build_c = optimize_module.build_c
    if flags is not None:
        optimize_module.build_c = functools.partial(build_c, flags=(flags,))
    try:
        start = time.perf_counter()
        solver_class = problem.build(backend, folder / backend)
        seconds = time.perf_counter() - start
    finally:
        c_backend.generate_c = generators["c"]
        c_blocks.generate_c_blocks = generators["c-blocks"]
        optimize_module.build_c = build_c
    generated = generation.get("generated")
    library = solver_class._library._name
    info = {
        "build": seconds,
        "generation": generation["seconds"],
        "source_bytes": len(generated.source) if generated is not None else None,
        "text_bytes": text_bytes(Path(library)),
        "state_bytes": solver_class.build["state_size"],
        "groups": solver_class.build["groups"],
        "instructions": solver_class.build["instructions"],
        "flags": solver_class.build["flags"],
    }
    if backend == "c-blocks" and generated is not None:
        info["loop_nests"] = generated.loop_nests
        info["scalar_instructions"] = generated.scalar_instructions
    return solver_class, info


def main(output: Path, names: list[str]) -> None:
    """Build and time the problems on both backends.

    Args:
        output (Path): output folder.
        names (list[str]): the problems (all when empty).
    """
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for name in names or list(PROBLEMS):
        problem = PROBLEMS[name]()
        solvers = {}
        row: dict[str, Any] = {"problem": name}
        for variant, backend, flags in VARIANTS:
            # a new folder each time: the cache of solvers would skip the build
            folder = output / "code" / f"{name}-{time.time_ns()}"
            solver_class, info = build(problem, backend, folder, flags)
            solver = solver_class()
            solver.set(**problem.data)
            result = solver.solve(mu0=problem.mu0, max_iter=problem.max_iter)
            info["newton_steps"] = result.iterations
            info["reason"] = int(result.reason)
            info["cost"] = float(solver.get_outputs()["J"])
            solvers[variant] = solver
            row[variant] = info
        times: dict[str, list[float]] = {backend: [] for backend in BACKENDS}
        for _ in range(ROUNDS):
            for backend in BACKENDS:
                start = time.perf_counter()
                solvers[backend].solve(mu0=problem.mu0, max_iter=problem.max_iter)
                times[backend].append(time.perf_counter() - start)
        for backend in BACKENDS:
            row[backend]["solve_median"] = statistics.median(times[backend])
            row[backend]["solve_min"] = min(times[backend])
            row[backend]["step_median"] = row[backend]["solve_median"] / max(
                row[backend]["newton_steps"], 1
            )
        first, second = (solvers[backend].get_outputs() for backend in BACKENDS[:2])
        row["max_output_difference"] = max(
            float(np.max(np.abs(np.asarray(first[k]) - np.asarray(second[k])))) for k in first
        )
        results.append(row)
        for backend in BACKENDS:
            info = row[backend]
            text = info["text_bytes"]
            print(
                f"{name:18s} {backend:12s} build {info['build']:7.2f} s "
                f"(generation {info['generation']:6.2f} s), "
                f"source {info['source_bytes'] / 1e6:6.2f} MB, "
                f"__text {'?' if text is None else f'{text / 1e6:6.2f}'} MB, "
                f"state {info['state_bytes'] / 1e6:6.2f} MB, "
                f"solve {1000 * info['solve_median']:8.3f} ms ({1000 * info['solve_min']:8.3f}), "
                f"per step {1000 * info['step_median']:8.4f} ms, "
                f"{info['newton_steps']:3d} steps, exit reason {info['reason']}, "
                f"cost {info['cost']:.10g}",
                flush=True,
            )
        print(f"{name:18s} largest difference of the outputs {row['max_output_difference']:.2e}")
        (output / "compare_c_blocks.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
