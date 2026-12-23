"""The nearest correlation matrix: for a symmetric matrix ``G`` (for example a correlation matrix
estimated from incomplete data, which need not be positive semidefinite)::

    min |X - G|^2  subject to  diag(X) = 1,  X positive semidefinite

``X`` is a symmetric matrix with a constant unit diagonal (``tc.symmetric_from``): its unknowns are
the entries below the diagonal, and ``diag(X) = 1`` needs no constraint. Checked against Higham's
alternating projections with Dykstra's correction (N. J. Higham, "Computing the nearest
correlation matrix: a problem from finance", IMA J. Numer. Anal., 2002), run to a tight
tolerance.

Run from the repository root with (``n`` defaults to 10)::

    uv run python examples/semidefinite/nearest_correlation.py [n] [--backend c] [--seed 0]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdp_common import OPTIONS, run, solve

import pytenscalc as tc


def higham(G: np.ndarray, tolerance: float = 1e-12, max_iter: int = 100_000) -> np.ndarray:
    """The nearest correlation matrix by alternating projections with Dykstra's correction.

    Args:
        G (np.ndarray): the symmetric matrix, shape (n, n).
        tolerance (float): the largest change of the iterate at the end.
        max_iter (int): the largest number of iterations.

    Returns:
        np.ndarray: the nearest correlation matrix, shape (n, n).
    """
    Y = G.copy()
    correction = np.zeros_like(G)  # shape: (n, n)
    for _ in range(max_iter):
        R = Y - correction
        values, vectors = np.linalg.eigh(R)
        X = (vectors * np.maximum(values, 0)) @ vectors.T  # projection on the semidefinite cone
        correction = X - R
        previous = Y
        Y = X.copy()
        np.fill_diagonal(Y, 1)  # projection on the unit diagonal
        if np.abs(Y - previous).max() < tolerance:
            break
    return Y


def example(n: int = 10, backend: str = "c", seed: int = 0) -> dict[str, Any]:
    """Solve for a random symmetric matrix with unit diagonal and check the solution.

    Args:
        n (int): the size of the matrix.
        backend (str): the code generator.
        seed (int): the seed of the random matrix.

    Returns:
        dict[str, Any]: the summary: Newton steps, solve time, the smallest eigenvalue of ``G``,
        the distance and the error of ``X``.
    """
    G = tc.variable("G", n, n)
    x = tc.variable("x", n * (n - 1) // 2)  # the entries below the diagonal
    X = tc.symmetric_from(tc.ones(n), x)  # the matrix, with unit diagonal
    Solver = tc.optimize(
        objective=tc.sum_squares(X - G),
        variables=[x],
        constraints=[tc.matrix_ge(X, tc.zeros(n, n))],
        parameters=[G],
        outputs={"X": X},
        options=OPTIONS,
        backend=backend,
        classname=f"sdp_nearest_correlation_{n}",
    )
    rng = np.random.default_rng(seed)
    G0 = rng.uniform(-1, 1, (n, n))
    G0 = (G0 + G0.T) / 2  # shape: (n, n), symmetric
    np.fill_diagonal(G0, 1)
    expected = higham(G0)
    solver = Solver()
    solver.set(G=G0, x=np.zeros(n * (n - 1) // 2))  # X = I is strictly feasible
    result, outputs, elapsed = solve(solver)
    return {
        "Newton steps": result.iterations,
        "solve time (ms)": 1e3 * elapsed,
        "smallest eigenvalue of G": float(np.linalg.eigvalsh(G0)[0]),
        "distance |X - G|": float(np.linalg.norm(outputs["X"] - G0)),
        "error of X": float(np.abs(outputs["X"] - expected).max()),
    }


if __name__ == "__main__":
    run("Nearest correlation matrix", example, 10)
