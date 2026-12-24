"""Helpers of the examples with semidefinite constraints: the command line, the solve and the
printed summary."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytenscalc as tc

EXAMPLES = Path(__file__).resolve().parents[1]
if str(EXAMPLES) not in sys.path:  # plotting.py is in the examples folder
    sys.path.insert(0, str(EXAMPLES))
import plotting

# with same_step=False, some instances of max cut and of the H-infinity norm fail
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
    if not result.success:
        raise RuntimeError(f"the solver failed: {result.message}")
    return result, solver.get_outputs(), elapsed


def run(
    description: str,
    example: Callable[..., dict[str, Any]],
    default_size: int,
    plot_name: str | None = None,
) -> None:
    """The command line of an example: ``[SIZE] [--backend BACKEND] [--seed SEED]``, and
    ``[--plot [FOLDER]] [--show]`` for those with figures; prints the summary that the example
    returns.

    Args:
        description (str): what the example solves.
        example (Callable[..., dict[str, Any]]): the example's function, called with the size,
            the backend and the seed; it returns the values to print.
        default_size (int): the size when none is given.
        plot_name (str | None): for an example with figures, the name of their default folder; the
            example then takes the figures as its argument ``plots``.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("size", nargs="?", type=int, default=default_size, help="problem size")
    parser.add_argument("--backend", default="c", help="code generator (default c)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the random data")
    if plot_name is not None:
        plotting.add_arguments(parser)
    arguments = parser.parse_args()
    print(description)
    if plot_name is None:
        print_summary(example(arguments.size, arguments.backend, arguments.seed))
        return
    plots = plotting.Plots(plot_name, arguments.plot, arguments.show)
    print_summary(example(arguments.size, arguments.backend, arguments.seed, plots=plots))
    plots.finish()


def print_summary(summary: dict[str, Any]) -> None:
    """Print the values that an example returns, one per line.

    Args:
        summary (dict[str, Any]): the values, by name.
    """
    for name, value in summary.items():
        print(f"  {name}: {value:.6g}" if isinstance(value, float) else f"  {name}: {value}")
