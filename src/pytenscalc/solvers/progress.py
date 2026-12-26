"""The messages that a solver generator prints while it builds a solver: one line per stage, with
the times, and what was found about the problem's convexity. They start with ``info:`` and are
printed at ``verbose_level`` 2 (the default) and more, as the summary of each solve.
"""

from __future__ import annotations

import time
from contextvars import ContextVar
from pathlib import Path

from .convexity import Convexity
from .options import OptimizeOptions

# the build in progress, from the generator to the loading of the class
_CURRENT: ContextVar[BuildProgress | None] = ContextVar("pytenscalc_build", default=None)

# the message of a solver whose iterations compute the affine step
AFFINE_STEP = "each iteration computes the affine step (option affine_step)"
# the message of a solver whose steps are chosen by the filter
FILTER = "the filter chooses the length of the steps (option line_search)"


class BuildProgress:
    """The progress of the build of one solver.

    Attributes:
        name (str): the name of the class.
        enabled (bool): whether to print.
        started (float): when the build started (``time.perf_counter``).
    """

    name: str
    enabled: bool
    started: float

    def __init__(self, name: str, options: OptimizeOptions) -> None:
        self.name = name
        self.enabled = options.verbose_level >= 2
        self.started = time.perf_counter()

    @property
    def seconds(self) -> float:
        """float: the time since the start of the build."""
        return time.perf_counter() - self.started

    def info(self, message: str) -> None:
        """Print one line (at once, also when the output goes to a file)."""
        if self.enabled:
            print(f"info: {self.name}: {message}", flush=True)


def start_build(name: str, backend: str, options: OptimizeOptions) -> BuildProgress:
    """Announce the build of a solver.

    Args:
        name (str): the name of the class.
        backend (str): the backend.
        options (OptimizeOptions): the options (``verbose_level``).

    Returns:
        BuildProgress: the progress, for the next messages.
    """
    progress = BuildProgress(name, options)
    _CURRENT.set(progress)
    progress.info(f'generating a solver (backend "{backend}")')
    return progress


def current_build(name: str) -> BuildProgress | None:
    """The build in progress of a class, ``None`` when its code was generated before. (By name: the
    cache moves the folder when the code is complete.)"""
    progress = _CURRENT.get()
    return progress if progress is not None and progress.name == name else None


def end_build(
    folder: Path, name: str, options: OptimizeOptions, convexity: Convexity | None
) -> None:
    """Announce that the class is ready, or that it was loaded from the cache (then with its
    convexity, which a build has announced already)."""
    progress = current_build(name)
    _CURRENT.set(None)
    if progress is not None:
        progress.info(f"ready in {progress.seconds:.2f} s, saved in {folder}")
        return
    progress = BuildProgress(name, options)
    progress.info(f"loaded from the cache ({folder})")
    if convexity is not None:
        progress.info(convexity.describe())
    if options.affine_step:
        progress.info(AFFINE_STEP)
    if options.line_search == "filter":
        progress.info(FILTER)
