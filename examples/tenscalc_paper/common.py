"""Helpers shared by the examples of the TensCalc paper: repeated solves of random instances, as
the paper's MATLAB scripts do, and the command-line arguments of each example.

The paper is J. P. Hespanha, "TensCalc: A toolbox to generate fast code to solve nonlinear
constrained minimizations and compute Nash equilibria", Mathematical Programming Computation
14:451-496, 2022 (DOI 10.1007/s12532-022-00216-2). Its MATLAB scripts solve each problem on many
random instances (up to 10,000, or 60 seconds) and report the median solve time and the mean number
of Newton steps over the solves that succeed, leaving out the first 3 solves.
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# sizes of the paper's figures: N = round(logspace(log10(10), log10(1000), 6))
PAPER_SIZES = [round(n) for n in np.logspace(1, 3, 6).tolist()]  # [10, 25, 63, 158, 398, 1000]
IGNORE_FIRST = 3  # solves left out of the statistics, as in the MATLAB scripts


class Collector:
    """Stands for a solver instance and collects the values given to its ``set_<name>`` methods,
    by name: the parameters and start of an instance, for another solver or for
    ``typical_instance`` of :func:`tc.equilibrium`.

    Attributes:
        values (dict[str, np.ndarray]): the values set, by name.
    """

    values: dict[str, np.ndarray]

    def __init__(self) -> None:
        self.values = {}

    def __getattr__(self, name: str) -> Any:
        if not name.startswith("set_"):
            raise AttributeError(name)
        return lambda value: self.values.__setitem__(name[4:], np.asarray(value, dtype=float))


@dataclass
class RunStatistics:
    """Results of the repeated solves of one solver.

    Attributes:
        reasons (list[int]): why each solve stopped (:class:`pytenscalc.ExitReason`).
        iterations (list[int]): Newton steps of each solve.
        times (list[float]): time of each solve (seconds), as the solver reports it.
    """

    reasons: list[int] = field(default_factory=list)
    iterations: list[int] = field(default_factory=list)
    times: list[float] = field(default_factory=list)

    def _kept(self) -> list[int]:
        """Indices of the solves in the statistics: successes after the first ``IGNORE_FIRST``."""
        start = IGNORE_FIRST if len(self.reasons) > IGNORE_FIRST else 0
        return [i for i in range(start, len(self.reasons)) if self.reasons[i] == 0]

    @property
    def median_time(self) -> float:
        """Median time of the successful solves (seconds), NaN when there are none."""
        kept = self._kept()
        return statistics.median(self.times[i] for i in kept) if kept else float("nan")

    @property
    def mean_iterations(self) -> float:
        """Mean number of Newton steps of the successful solves, NaN when there are none."""
        kept = self._kept()
        return statistics.mean(self.iterations[i] for i in kept) if kept else float("nan")

    @property
    def failures(self) -> int:
        """Number of solves that failed."""
        return sum(reason != 0 for reason in self.reasons)

    def summary(self) -> str:
        """One line with the number of solves, failures, median time and mean iterations."""
        return (
            f"{len(self.reasons)} solves, {self.failures} failed, median time "
            f"{1e6 * self.median_time:.1f} us, mean iterations {self.mean_iterations:.1f}"
        )


def run_instances(
    solver: Any,
    set_instance: Callable[[Any, np.random.Generator], Any],
    rng: np.random.Generator,
    repeats: int,
    seconds: float = 60.0,
    mu0: float = 1.0,
    max_iter: int = 100,
    initial_regularization: float | tuple[float, ...] | None = None,
) -> RunStatistics:
    """Solve random instances until ``repeats`` solves or ``seconds`` have passed.

    Args:
        solver (Any): an instance of a generated solver class, with its fixed parameters set.
        set_instance (Callable[[Any, np.random.Generator], Any]): sets the parameters and the
            initial values of one random instance.
        rng (np.random.Generator): the random generator of the instances.
        repeats (int): largest number of solves.
        seconds (float): the solves stop once this time has passed (60 in the MATLAB scripts).
        mu0 (float): initial barrier parameter.
        max_iter (int): largest number of Newton steps of a solve (100 in the paper).
        initial_regularization (float | tuple[float, ...] | None): initial multiples of the identity
            given to ``solve``, or ``None`` for the solver's default.

    Returns:
        RunStatistics: the exit reason, iterations and time of each solve.
    """
    keywords: dict[str, Any] = {"mu0": mu0, "max_iter": max_iter}
    if initial_regularization is not None:
        keywords["initial_regularization"] = initial_regularization
    stats = RunStatistics()
    end = time.perf_counter() + seconds
    while len(stats.reasons) < repeats and time.perf_counter() < end:
        set_instance(solver, rng)
        result = solver.solve(**keywords)
        stats.reasons.append(int(result.reason))
        stats.iterations.append(result.iterations)
        stats.times.append(result.time)
    return stats


def parse_arguments(description: str, default_size: int = 100) -> argparse.Namespace:
    """Command-line arguments of an example: its size, the backend and the number of solves.

    Args:
        description (str): the description shown by ``--help``.
        default_size (int): the default of ``N``.

    Returns:
        argparse.Namespace: ``N``, ``backend``, ``repeats``, ``seconds`` and ``seed``.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("N", type=int, nargs="?", default=default_size, help="size of the problem")
    parser.add_argument("--backend", default="c", help="code generator (default: c)")
    parser.add_argument("--repeats", type=int, default=1000, help="number of random instances")
    parser.add_argument("--seconds", type=float, default=60.0, help="time limit of the solves")
    parser.add_argument("--seed", type=int, default=0, help="seed of the random instances")
    return parser.parse_args()


def run_example(module: Any, description: str, default_size: int = 100) -> RunStatistics:
    """The ``main`` of an example: build its solver for the size given on the command line and
    solve random instances.

    Args:
        module (Any): the example's module, with ``build``, ``set_fixed``, ``set_instance`` and,
            optionally, ``INITIAL_REGULARIZATION``.
        description (str): the description shown by ``--help``.
        default_size (int): the default of ``N``.

    Returns:
        RunStatistics: the results of the solves.
    """
    arguments = parse_arguments(description, default_size)
    start = time.perf_counter()
    Solver = module.build(arguments.N, backend=arguments.backend)
    print(f"N = {arguments.N}: solver built in {time.perf_counter() - start:.2f} s")
    solver = Solver()
    module.set_fixed(solver)
    rng = np.random.default_rng(arguments.seed)
    stats = run_instances(
        solver,
        lambda s, r: module.set_instance(s, r, arguments.N),
        rng,
        arguments.repeats,
        arguments.seconds,
        initial_regularization=getattr(module, "INITIAL_REGULARIZATION", None),
    )
    print(stats.summary())
    return stats
