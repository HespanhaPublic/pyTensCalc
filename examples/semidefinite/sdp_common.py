"""Helpers of the examples with semidefinite constraints: the command line, the solve and the
printed summary."""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from typing import Any

import pytenscalc as tc

# matrix inequalities need skip_affine=True and coupled_alphas=True (the defaults)
OPTIONS = tc.OptimizeOptions(verbose_level=0)


def solve(solver: Any, max_iter: int = 100) -> tuple[tc.SolveResult, dict[str, Any], float]:
    """Solve from the values set, and time the solve.

    Args:
        solver (Any): an instance of a generated class, with its parameters and start set.
        max_iter (int): the largest number of Newton steps.

    Returns:
        tuple[tc.SolveResult, dict[str, Any], float]: the result, the outputs and the wall time
        of the solve in seconds.

    Raises:
        RuntimeError: when the solver does not succeed.
    """
    start = time.perf_counter()
    result = solver.solve(mu0=1.0, max_iter=max_iter)
    elapsed = time.perf_counter() - start
    if result.status != tc.Status.SUCCESS:
        raise RuntimeError(f"the solver failed: {result.message}")
    return result, solver.get_outputs(), elapsed


def run(description: str, example: Callable[..., dict[str, Any]], default_size: int) -> None:
    """The command line of an example: ``[SIZE] [--backend BACKEND] [--seed SEED]``; prints the
    summary that the example returns.

    Args:
        description (str): what the example solves.
        example (Callable[..., dict[str, Any]]): the example's function, called with the size,
            the backend and the seed; it returns the values to print.
        default_size (int): the size when none is given.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("size", nargs="?", type=int, default=default_size, help="problem size")
    parser.add_argument("--backend", default="c", help="code generator (default c)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the random data")
    arguments = parser.parse_args()
    print(description)
    summary = example(arguments.size, arguments.backend, arguments.seed)
    for name, value in summary.items():
        print(f"  {name}: {value:.6g}" if isinstance(value, float) else f"  {name}: {value}")
