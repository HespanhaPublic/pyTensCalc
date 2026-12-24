"""A certificate that a linear system is stable (a Lyapunov matrix), as a semidefinite program.

The system ``dx/dt = A x`` is stable when some positive definite matrix ``P`` makes ``x' P x``
decrease along every trajectory. The program finds the smallest such ``P`` with a given rate of
decrease::

    min trace(P)    subject to  A'P + PA + I negative definite

Its solution is that of the Lyapunov equation ``A'P + PA + I = 0``. The solver keeps the inequality
strict, so it approaches that solution from inside.

The matrix ``P`` is symmetric and built from its ``n (n + 1) / 2`` free entries (``tc.symmetric``),
which are the optimization variables.

The script draws a random stable matrix ``A`` and checks ``P`` against
``scipy.linalg.solve_continuous_lyapunov``.

Run from the repository root with (``n`` defaults to 10)::

    uv run python examples/semidefinite/lyapunov.py [n] [--backend c] [--seed 0]

Reference: S. Boyd, L. El Ghaoui, E. Feron and V. Balakrishnan, "Linear Matrix Inequalities in
System and Control Theory", SIAM, 1994 (DOI 10.1137/1.9781611970777), Section 1.2 (the Lyapunov
inequality).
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


def build_solver(n: int, backend: str) -> type:
    """Generate the solver.

    Args:
        n (int): the size of the matrix.
        backend (str): the code generator.

    Returns:
        type: the solver class.
    """
    A = tc.variable("A", n, n)
    p, P = tc.symmetric("P", n)  # the free entries and the matrix
    return tc.optimize(
        objective=tc.trace(P),
        variables=[p],
        constraints=[tc.matrix_le(A.T @ P + P @ A + tc.eye(n, n), tc.zeros(n, n))],
        parameters=[A],
        outputs={"P": P},
        options=OPTIONS,
        backend=backend,
        classname=f"sdp_lyapunov_{n}",
    )


def example(n: int = 10, backend: str = "c", seed: int = 0) -> dict[str, Any]:
    """Solve for a random Hurwitz ``n x n`` matrix and check the solution.

    Args:
        n (int): the size of the matrix.
        backend (str): the code generator.
        seed (int): the seed of the random matrix.

    Returns:
        dict[str, Any]: the summary: Newton steps, solve time, the trace and the error.
    """
    A = hurwitz_matrix(np.random.default_rng(seed), n)
    expected = scipy.linalg.solve_continuous_lyapunov(A.T, -np.eye(n))  # shape: (n, n)
    Solver = build_solver(n, backend)
    solver = Solver()
    # a strictly feasible start: A'P + PA + I = -I at twice the solution
    solver.set(A=A, P=2 * expected)
    result, outputs, elapsed = solve(solver)
    return {
        "Newton steps": result.iterations,
        "solve time (ms)": 1e3 * elapsed,
        "trace(P)": float(np.trace(outputs["P"])),
        "error of P": float(np.abs(outputs["P"] - expected).max()),
    }


if __name__ == "__main__":
    run("Lyapunov certificate of a Hurwitz matrix", example, 10)
