"""Experiments that tell apart the causes of a failing solve (the guide's Step 3).

Run with ``python -m pytenscalc.debugging`` (see :mod:`pytenscalc.debugging`):

- ``backends``: one solve on each backend, from the same values: status and its flags, Newton
  steps, the scalar outputs, and the largest difference of each backend's outputs from the first
  backend's.
- ``starts``: solves from the values perturbed by ``scale`` (relative, a different seed each
  time): status, steps, the scalar outputs and the largest difference of the outputs from the
  unperturbed solve. Different solutions from starts this close mean that rounding alone decides
  the Newton path.
- ``trace``: solves with ``max_iter`` 1, 2, ..., ``steps`` from the same values on two backends,
  and the largest difference of their outputs after each number of steps: differences that stay
  small then a sudden split are rounding.

Every build goes to a new temporary folder, so the solver cache is not used.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

# the benchmarks of a checkout of the repository (not installed with the package)
BENCHMARKS = Path(__file__).resolve().parents[3] / "benchmarks"


def load_problem(spec: str) -> Any:
    """The problem returned by ``path/to/module.py:function`` (a function with no arguments), or,
    in a checkout of the repository, a benchmark problem by name
    (``benchmarks/compare_c_blocks.py``).

    Args:
        spec (str): ``path/to/module.py:function``, or a benchmark name.

    Returns:
        Any: the problem: ``name``, ``data`` (the values to set, by variable name),
        ``build(backend, folder)`` (returns the solver class), ``mu0`` and ``max_iter``.
    """
    if ":" in spec:
        path, function = spec.rsplit(":", 1)
        module_spec = importlib.util.spec_from_file_location(Path(path).stem, path)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        return getattr(module, function)()
    if not (BENCHMARKS / "compare_c_blocks.py").exists():
        raise SystemExit(f"{spec!r}: give the problem as path/to/module.py:function")
    sys.path.insert(0, str(BENCHMARKS))
    import compare_c_blocks

    if spec not in compare_c_blocks.PROBLEMS:
        names = ", ".join(compare_c_blocks.PROBLEMS)
        raise SystemExit(f"unknown problem {spec!r}: one of {names}, or module.py:function")
    return compare_c_blocks.PROBLEMS[spec]()


def build_solver(problem: Any, backend: str) -> Any:
    """A solver of the problem on a backend, built in a new folder, with its values set."""
    folder = Path(tempfile.mkdtemp(prefix=f"debug-{backend}-"))
    solver_class = problem.build(backend, folder)
    solver = solver_class()
    solver.set(**problem.data)
    return solver


def solve(solver: Any, problem: Any, data: dict[str, Any], max_iter: int | None = None) -> Any:
    """Set the values and solve; the result, with the outputs."""
    solver.set(**data)
    limit = problem.max_iter if max_iter is None else max_iter
    return solver.solve(mu0=problem.mu0, max_iter=limit)


def outputs_of(solver: Any) -> dict[str, np.ndarray]:
    """The solver's outputs, as arrays of floats."""
    outputs = solver.get_outputs()
    return {name: np.asarray(value, dtype=float) for name, value in outputs.items()}


def largest_difference(first: dict[str, np.ndarray], second: dict[str, np.ndarray]) -> float:
    """The largest absolute difference between two sets of outputs."""
    return max(float(np.max(np.abs(first[k] - second[k]), initial=0.0)) for k in first)


def describe(result: Any, outputs: dict[str, np.ndarray]) -> str:
    """One line: the status and its flags, the Newton steps and the scalar outputs."""
    flags = "+".join(result.as_dict()["flags"])
    scalars = ", ".join(
        f"{name} {float(value):.10g}" for name, value in outputs.items() if value.size == 1
    )
    return f"status {int(result.status)} ({flags}), {result.iterations} steps; {scalars}"


def backends(problem: Any, names: list[str]) -> None:
    """Solve on each backend in ``names`` and print one line per backend."""
    reference: dict[str, np.ndarray] | None = None
    for backend in names:
        solver = build_solver(problem, backend)
        result = solve(solver, problem, problem.data)
        outputs = outputs_of(solver)
        difference = (
            ""
            if reference is None
            else f"; outputs differ by {largest_difference(reference, outputs):.2e}"
        )
        print(f"{backend:14s} {describe(result, outputs)}{difference}", flush=True)
        reference = reference if reference is not None else outputs


def perturbed(data: dict[str, Any], scale: float, seed: int) -> dict[str, Any]:
    """The values multiplied by ``1 + scale * N(0, 1)``, entry by entry."""
    rng = np.random.default_rng(seed)
    result = {}
    for name, value in data.items():
        array = np.asarray(value, dtype=float)
        result[name] = array * (1 + scale * rng.standard_normal(array.shape))
    return result


def starts(problem: Any, backend: str, seeds: int, scale: float) -> None:
    """Solve from the values and from ``seeds`` perturbations of relative size ``scale``."""
    solver = build_solver(problem, backend)
    result = solve(solver, problem, problem.data)
    reference = outputs_of(solver)
    print(f"{'unperturbed':14s} {describe(result, reference)}", flush=True)
    for seed in range(seeds):
        result = solve(solver, problem, perturbed(problem.data, scale, seed))
        outputs = outputs_of(solver)
        print(
            f"{f'seed {seed}':14s} {describe(result, outputs)}; "
            f"outputs differ by {largest_difference(reference, outputs):.2e}",
            flush=True,
        )


def trace(problem: Any, names: list[str], steps: int) -> None:
    """Compare two backends after 1, 2, ..., ``steps`` Newton steps from the same values."""
    if len(names) != 2:
        raise SystemExit("trace compares two backends (--backends A,B)")
    solvers = [build_solver(problem, backend) for backend in names]
    print(f"steps  {names[0]} status / {names[1]} status  outputs differ by")
    for k in range(1, steps + 1):
        results, outputs = [], []
        for solver in solvers:
            results.append(solve(solver, problem, problem.data, max_iter=k))
            outputs.append(outputs_of(solver))
        difference = largest_difference(outputs[0], outputs[1])
        print(
            f"{k:5d}  {int(results[0].status):6d} / {int(results[1].status):6d}  {difference:.2e}",
            flush=True,
        )
        if all(r.iterations < k for r in results):
            break  # both converged before k steps
