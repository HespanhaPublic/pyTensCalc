"""How large a problem ``c-blocks`` (and ``c``, as far as it builds) can solve: the MPC problems at
10 and 100 times the examples' horizons and ``l1l2`` at N = 10000 and 100000.

Each run goes in a process of its own, with a time limit, smallest first; the results (build time,
solve times, time per Newton step, size of the state, peak memory, exit reason) are appended to
``benchmarks/results/limits_c_blocks.json`` as they come. Run from the repository root::

    uv run python benchmarks/limits_c_blocks.py [--limit SECONDS] [--only NAME ...]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import re
import resource
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_pytenscalc as bench

RESULTS = Path(__file__).resolve().parent / "results" / "limits_c_blocks.json"

# (name, problem expression, backends), smallest first within each family
RUNS: list[tuple[str, str, tuple[str, ...]]] = [
    ("l1l2_10000", "l1l2_smoothing(10000)", ("c-blocks", "c")),
    ("mpc_dcmotor_300", "mpc_dcmotor_problem(300)", ("c-blocks", "c")),
    ("mpc_quadcopter_1000", "mpc_quadcopter_problem(1000)", ("c-blocks", "c")),
    ("mpcmhe_dcmotor_600_400", "mpcmhe_dcmotor_problem(600, 400)", ("c-blocks", "c")),
    ("mpcmhe_unicycle_800_300", "mpcmhe_unicycle_problem(800, 300)", ("c-blocks",)),
    ("l1l2_100000", "l1l2_smoothing(100000)", ("c-blocks",)),
    ("mpc_dcmotor_3000", "mpc_dcmotor_problem(3000)", ("c-blocks",)),
    ("mpc_quadcopter_10000", "mpc_quadcopter_problem(10000)", ("c-blocks",)),
    ("mpcmhe_dcmotor_6000_4000", "mpcmhe_dcmotor_problem(6000, 4000)", ("c-blocks",)),
    ("mpcmhe_unicycle_8000_3000", "mpcmhe_unicycle_problem(8000, 3000)", ("c-blocks",)),
]


def _child(expression: str, backend: str, queue: Any) -> None:
    """Build and time one problem; put the result (or the error) in ``queue``."""
    try:
        problem = eval(f"bench.{expression}")
        folder = Path(tempfile.mkdtemp())
        built: list[type] = []
        build = problem.build

        def capture(*args: Any) -> type:
            built.append(build(*args))
            return built[-1]

        problem.build = capture
        result = bench.run(problem, backend, folder)
        # the solver's sizes: unknowns, equalities, inequalities, ...
        result["solver_sizes"] = [int(n) for n in built[0].sizes]
        headers = list(folder.rglob("*.h")) + list(folder.rglob("*.c"))
        state = None
        for path in headers:
            found = re.search(r"double m\[(\d+)\];", path.read_text(errors="ignore"))
            if found:
                state = int(found.group(1))
                break
        result["state_doubles"] = state
        result["per_newton_step"] = result["solve_median"] / max(result["newton_steps"], 1)
        result.pop("parameters", None)
        result["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        queue.put(result)
    except Exception as error:  # noqa: BLE001 (reported, not raised: the next run goes on)
        queue.put({"error": f"{type(error).__name__}: {error}"[:500]})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=float, default=3600, help="seconds per run")
    parser.add_argument("--only", nargs="*", help="names of the runs")
    arguments = parser.parse_args()
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else []
    for name, expression, backends in RUNS:
        if arguments.only and name not in arguments.only:
            continue
        for backend in backends:
            queue: Any = multiprocessing.Queue()
            process = multiprocessing.Process(target=_child, args=(expression, backend, queue))
            start = time.perf_counter()
            process.start()
            process.join(arguments.limit)
            elapsed = time.perf_counter() - start
            if process.is_alive():
                process.kill()
                process.join()
                result: dict[str, Any] = {"error": f"over the limit of {arguments.limit:.0f} s"}
            else:
                result = queue.get() if not queue.empty() else {"error": "no result (crashed?)"}
            result |= {"name": name, "backend": backend, "elapsed": elapsed}
            results.append(result)
            RESULTS.write_text(json.dumps(results, indent=1, default=str))
            if "error" in result:
                print(f"{name:26s} {backend:9s} {result['error']} ({elapsed:.0f} s)", flush=True)
            else:
                print(
                    f"{name:26s} {backend:9s} build {result['build']:8.1f} s, solve "
                    f"{1e3 * result['solve_median']:9.2f} ms, {result['newton_steps']} steps, "
                    f"{1e3 * result['per_newton_step']:8.3f} ms/step, state "
                    f"{result['state_doubles']}, peak {result['peak_rss_mb']:.0f} MB, exit reason "
                    f"{result['reason']}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
