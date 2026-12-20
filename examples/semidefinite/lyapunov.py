"""A Lyapunov certificate as a semidefinite program: for a Hurwitz matrix ``A``::

    min trace(P)  subject to  A'P + PA + I negative definite

whose solution is the solution of the Lyapunov equation ``A'P + PA + I = 0`` (the barrier keeps the
inequality strict, so the solver approaches it from inside). ``P`` is a symmetric matrix built from
its free entries (``tc.symmetric``), with ``n (n + 1) / 2`` free entries. Checked against
``scipy.linalg.solve_continuous_lyapunov``.

Run from the repository root with (``n`` defaults to 10)::

    uv run python examples/semidefinite/lyapunov.py [n] [--backend c] [--seed 0]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdp_common import OPTIONS, run, solve

import pytenscalc as tc


def hurwitz_matrix(rng: np.random.Generator, n: int) -> np.ndarray:
    """A random ``n x n`` matrix whose eigenvalues have real parts at most -1.

    Args:
        rng (np.random.Generator): the random generator.
        n (int): the size.

    Returns:
        np.ndarray: the matrix, shape (n, n).
    """
    A = rng.standard_normal((n, n)) / np.sqrt(n)  # shape: (n, n)
    shift = max(np.linalg.eigvals(A).real) + 1
    return A - shift * np.eye(n)


def example(n: int = 10, backend: str = "c", seed: int = 0) -> dict[str, Any]:
    """Solve for a random Hurwitz ``n x n`` matrix and check the solution.

    Args:
        n (int): the size of the matrix.
        backend (str): the code generator.
        seed (int): the seed of the random matrix.

    Returns:
        dict[str, Any]: the summary: Newton steps, solve time, the trace and the error.
    """
    A = tc.variable("A", n, n)
    p, P = tc.symmetric("P", n)  # the free entries and the matrix
    Solver = tc.optimize(
        objective=tc.trace(P),
        variables=[p],
        constraints=[tc.matrix_le(A.T @ P + P @ A + tc.eye(n, n), tc.zeros(n, n))],
        parameters=[A],
        outputs={"P": P},
        options=OPTIONS,
        backend=backend,
        classname=f"sdp_lyapunov_{n}",
    )
    A0 = hurwitz_matrix(np.random.default_rng(seed), n)
    expected = scipy.linalg.solve_continuous_lyapunov(A0.T, -np.eye(n))  # shape: (n, n)
    solver = Solver()
    # a strictly feasible start: A'P + PA + I = -I at twice the solution
    solver.set(A=A0, P=2 * expected)
    result, outputs, elapsed = solve(solver)
    return {
        "Newton steps": result.iterations,
        "solve time (ms)": 1e3 * elapsed,
        "trace(P)": float(np.trace(outputs["P"])),
        "error of P": float(np.abs(outputs["P"] - expected).max()),
    }


if __name__ == "__main__":
    run("Lyapunov certificate of a Hurwitz matrix", example, 10)
