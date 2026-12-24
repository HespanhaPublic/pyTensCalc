"""Plots of the examples, with matplotlib (the dependency group ``examples``:
``uv sync --group examples``).

An example takes ``--plot [FOLDER]`` (:func:`add_arguments`): its figures are saved as PNG files in
``FOLDER`` (default ``plots/<example>``), with their grids on, and, with ``--show`` as well, shown
in windows when matplotlib has an interactive backend. matplotlib is imported only when plots are asked for, so the
examples run without it, and without a display.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add ``--plot [FOLDER]`` and ``--show`` to an example's arguments."""
    parser.add_argument(
        "--plot",
        nargs="?",
        const="",
        default=None,
        metavar="FOLDER",
        help="save the figures as PNG files in FOLDER (default plots/<example>)",
    )
    parser.add_argument(
        "--show", action="store_true", help="with --plot, also show the figures in windows"
    )


class Plots:
    """The figures of one run of an example.

    Attributes:
        folder (Path | None): where the figures are saved; ``None`` when no plots are asked for.
        show (bool): show the figures at the end (:meth:`finish`).
        saved (list[Path]): the files saved so far.
    """

    folder: Path | None
    show: bool
    saved: list[Path]

    def __init__(self, example: str, plot: str | None, show: bool = False) -> None:
        """
        Args:
            example (str): the example's name, for the default folder ``plots/<example>``.
            plot (str | None): the value of ``--plot``: ``None`` for no plots, ``""`` for the
                default folder, else the folder.
            show (bool): the value of ``--show``.
        """
        self.folder = None if plot is None else Path(plot or Path("plots") / example)
        self.show = show and plot is not None
        self.saved = []
        if self.folder is not None:
            import matplotlib

            if not self.show:
                matplotlib.use("Agg")  # files only: no display needed
            matplotlib.rcParams["axes.grid"] = True  # every plot with its grid
            self.folder.mkdir(parents=True, exist_ok=True)

    @property
    def enabled(self) -> bool:
        """Whether plots are asked for."""
        return self.folder is not None

    def figure(self, **kwargs: Any) -> Any:
        """A new figure (``matplotlib.pyplot.figure``), with a constrained layout."""
        import matplotlib.pyplot as plt

        return plt.figure(layout="constrained", **kwargs)

    def subplots(self, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
        """``matplotlib.pyplot.subplots``, with a constrained layout."""
        import matplotlib.pyplot as plt

        return plt.subplots(*args, layout="constrained", **kwargs)

    def save(self, figure: Any, name: str) -> Path:
        """Save a figure as ``<folder>/<name>.png``; close it unless it is to be shown.

        Args:
            figure (Any): the matplotlib figure.
            name (str): the file's name, without the extension.

        Returns:
            Path: the file.
        """
        import matplotlib.pyplot as plt

        assert self.folder is not None, "no plots were asked for"
        path = self.folder / f"{name}.png"
        figure.savefig(path, dpi=150)
        self.saved.append(path)
        if not self.show:
            plt.close(figure)
        return path

    def solver_statistics(self, t: Any, costs: dict[str, Any], iterations: Any, times: Any) -> Path:
        """Save the figure ``solver_statistics``: the costs of the solves of a closed loop, over
        the Newton steps (left axis) and the time (right axis) that each solve took.

        Args:
            t (Any): the times of the solves in the simulation, shape (number of solves,).
            costs (dict[str, Any]): the costs to plot, by name; each with one value per solve.
            iterations (Any): the Newton steps of each solve.
            times (Any): the time that each solve took, in seconds.

        Returns:
            Path: the file.
        """
        figure, (top, bottom) = self.subplots(2, 1, sharex=True, figsize=(7, 6))
        figure.suptitle("Solver statistics")
        for name, values in costs.items():
            top.plot(t, values, ".-", label=name)
        top.legend(loc="best")
        top.grid(True)
        left = bottom.plot(t, iterations, ".-", color="C0")
        bottom.set_ylabel("# solver iter", color="C0")
        bottom.set_xlabel("t [s]")
        bottom.grid(True)
        right_axis = bottom.twinx()
        milliseconds = [1e3 * time for time in times]
        right = right_axis.plot(t, milliseconds, ".-", color="C1")
        right_axis.set_ylabel("solver time [ms]", color="C1")
        right_axis.grid(False)  # one grid, that of the left axis
        bottom.legend([*left, *right], ["Newton steps", "solve time"], loc="best")
        return self.save(figure, "solver_statistics")

    def finish(self) -> None:
        """Print the files saved, and show the figures with ``--show``."""
        if not self.enabled:
            return
        for path in self.saved:
            print(f"saved {path}")
        if self.show:
            import matplotlib
            import matplotlib.pyplot as plt

            if matplotlib.get_backend().lower() == "agg":
                print("no interactive matplotlib backend: the figures are in the files above")
            else:
                plt.show()
