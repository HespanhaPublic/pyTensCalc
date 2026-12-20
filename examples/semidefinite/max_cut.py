"""The semidefinite relaxation of max-cut (Goemans and Williamson): for a graph with weights
``W`` and Laplacian ``L = diag(W 1) - W``::

    max trace(L X) / 4  subject to  diag(X) = 1,  X positive semidefinite

bounds the weight of the largest cut from above, and is within a factor 0.878 of it. ``X`` is a
symmetric matrix with a constant unit diagonal (``tc.symmetric_from``): its unknowns are the
entries below the diagonal, and ``diag(X) = 1`` needs no constraint. Two checks, independent of
the solver's convergence test:

- the dual certificate: with the dual matrix ``Lambda`` of ``X >= 0`` (output ``Lambda1_``),
  ``y = diag(Lambda + L / 4)`` is feasible for the dual ``min sum(y)`` subject to
  ``diag(y) - L / 4 >= 0`` when ``Lambda`` is positive semidefinite, and ``sum(y)`` matches the
  primal value when the gap ``trace(Lambda X)`` vanishes;
- brute force: the largest cut, over every split of the nodes, lies between 0.878 times the bound
  and the bound.

Run from the repository root with (``n`` nodes, default 12; brute force takes ``2^(n-1)`` cuts)::

    uv run python examples/semidefinite/max_cut.py [n] [--backend c] [--seed 0]
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdp_common import OPTIONS, run, solve

import pytenscalc as tc


def largest_cut(W: np.ndarray) -> float:
    """The weight of the largest cut, by brute force.

    Args:
        W (np.ndarray): the symmetric weights, zero diagonal, shape (n, n).

    Returns:
        float: the largest ``sum(W[i, j])`` over ``i`` in a set and ``j`` outside it, each edge
        counted once.
    """
    n = W.shape[0]
    # node 0 on the side +1, the others on either side
    signs = np.array(
        [(1, *s) for s in itertools.product((1, -1), repeat=n - 1)]
    )  # shape: (2^(n-1), n)
    quadratic = np.einsum("ki,ij,kj->k", signs, W, signs)  # shape: (2^(n-1),)
    return float((W.sum() - quadratic.min()) / 4)


def example(n: int = 12, backend: str = "c", seed: int = 0) -> dict[str, Any]:
    """Solve for a random weighted graph with ``n`` nodes and check the bound.

    Args:
        n (int): the number of nodes.
        backend (str): the code generator.
        seed (int): the seed of the random graph.

    Returns:
        dict[str, Any]: the summary: Newton steps, solve time, the bound, the dual gap, the
        smallest eigenvalue of the dual matrix and the ratio of the largest cut to the bound.
    """
    L = tc.variable("L", n, n)
    x = tc.variable("x", n * (n - 1) // 2)  # the entries below the diagonal
    X = tc.symmetric_from(tc.ones(n), x)  # the matrix, with unit diagonal
    Lambda1 = tc.variable("Lambda1_", n, n)  # the dual matrix of the matrix inequality
    Solver = tc.optimize(
        objective=-tc.trace(L @ X) / 4,
        variables=[x],
        constraints=[tc.matrix_ge(X, tc.zeros(n, n))],
        parameters=[L],
        outputs={"X": X, "Lambda": Lambda1},
        options=OPTIONS,
        backend=backend,
        classname=f"sdp_max_cut_{n}",
    )
    rng = np.random.default_rng(seed)
    W0 = np.triu(rng.uniform(0, 1, (n, n)) * (rng.uniform(0, 1, (n, n)) < 0.5), 1)
    W0 = W0 + W0.T  # shape: (n, n), symmetric with zero diagonal
    L0 = np.diag(W0.sum(axis=1)) - W0  # shape: (n, n)
    solver = Solver()
    solver.set(L=L0, x=np.zeros(n * (n - 1) // 2))  # X = I is strictly feasible
    result, outputs, elapsed = solve(solver)
    X1, Lambda = outputs["X"], outputs["Lambda"]
    bound = float(np.trace(L0 @ X1) / 4)
    dual = float(np.sum(np.diag(Lambda + L0 / 4)))
    return {
        "Newton steps": result.iterations,
        "solve time (ms)": 1e3 * elapsed,
        "bound": bound,
        "relative gap to the dual value": abs(dual - bound) / bound,
        "smallest eigenvalue of the dual matrix": float(np.linalg.eigvalsh(Lambda)[0]),
        "largest cut / bound": largest_cut(W0) / bound,
    }


if __name__ == "__main__":
    run("Semidefinite relaxation of max-cut", example, 12)
