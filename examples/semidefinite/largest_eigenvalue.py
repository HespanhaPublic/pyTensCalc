"""The largest eigenvalue of a symmetric matrix as a semidefinite program.

The largest eigenvalue of ``A`` is the smallest ``t`` that solves::

    min t    subject to  t I - A positive definite

At the solution, the dual matrix ``Lambda`` of the constraint (the output ``Lambda1_``) is the
projection ``v v'`` on the unit eigenvector ``v`` of the largest eigenvalue.

The script draws a random symmetric matrix and checks both against ``numpy.linalg.eigh``.

Run from the repository root with (``n`` defaults to 20)::

    uv run python examples/semidefinite/largest_eigenvalue.py [n] [--backend c] [--seed 0]

Reference: L. Vandenberghe and S. Boyd, "Semidefinite Programming", SIAM Review 38(1):49-95, 1996
(DOI 10.1137/1038003).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdp_common import OPTIONS, run, solve

import pytenscalc as tc


def build_solver(n: int, backend: str) -> type:
    """Generate the solver.

    Args:
        n (int): the size of the matrix.
        backend (str): the code generator.

    Returns:
        type: the solver class.
    """
    A = tc.variable("A", n, n)
    t = tc.variable("t")
    Lambda1 = tc.variable("Lambda1_", n, n)  # the dual matrix of the matrix inequality
    return tc.optimize(
        objective=t,
        variables=[t],
        constraints=[tc.matrix_ge(t * tc.eye(n, n), A)],
        parameters=[A],
        outputs={"t": t, "Lambda": Lambda1},
        options=OPTIONS,
        backend=backend,
        classname=f"sdp_largest_eigenvalue_{n}",
    )


def example(n: int = 20, backend: str = "c", seed: int = 0) -> dict[str, Any]:
    """Solve for a random symmetric ``n x n`` matrix and check the solution.

    Args:
        n (int): the size of the matrix.
        backend (str): the code generator.
        seed (int): the seed of the random matrix.

    Returns:
        dict[str, Any]: the summary: Newton steps, solve time, the eigenvalue and the errors.
    """
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))  # shape: (n, n)
    A = (A + A.T) / 2
    Solver = build_solver(n, backend)
    solver = Solver()
    # a strictly feasible start: t above every eigenvalue
    solver.set(A=A, t=np.abs(A).sum() + 1)
    result, outputs, elapsed = solve(solver)
    values, vectors = np.linalg.eigh(A)
    projection = np.outer(vectors[:, -1], vectors[:, -1])  # shape: (n, n)
    return {
        "Newton steps": result.iterations,
        "solve time (ms)": 1e3 * elapsed,
        "largest eigenvalue": float(outputs["t"]),
        "error of the eigenvalue": abs(float(outputs["t"]) - values[-1]),
        "error of the dual matrix": float(np.abs(outputs["Lambda"] - projection).max()),
    }


if __name__ == "__main__":
    run("Largest eigenvalue of a symmetric matrix", example, 20)
