"""A problem in the form ``python -m pytenscalc.debugging`` takes (``path/to/module.py:function``):
copy this file and declare your own solver in ``build``, with its values in ``problem``::

    python -m pytenscalc.debugging backends my_problem.py:problem
    python -m pytenscalc.debugging factors my_problem.py:problem

The problem here is the matrix game of TensCalc's ``TCgames.m`` written as a linear program
(player 1 minimizes ``u' A d``).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

import pytenscalc as tc

ROWS, COLUMNS = 12, 6


def build(backend: str, folder: Path) -> type:
    """The solver class on a backend, built in ``folder`` (``folder`` turns the cache off)."""
    A = tc.variable("A", ROWS, COLUMNS)
    u = tc.variable("u", ROWS)
    v = tc.variable("v")
    return tc.optimize(
        backend=backend,
        classname="game",
        folder=folder,
        objective=v,
        variables=[u, v],
        constraints=[tc.sum(u) == 1, u >= 0, A.T @ u <= v * tc.ones(COLUMNS)],
        parameters=[A],
        outputs={"u": u, "v": v},
        options=tc.OptimizeOptions(verbose_level=0),
    )


def problem() -> SimpleNamespace:
    """The problem: ``name``, ``data`` (values to set, by variable name), ``build``, ``mu0`` and
    ``max_iter``."""
    A0 = np.random.default_rng(5).random((ROWS, COLUMNS))
    data = {"A": A0, "u": np.full(ROWS, 1 / ROWS), "v": A0.max() + 1}
    return SimpleNamespace(name="game", data=data, build=build, mu0=1.0, max_iter=100)
