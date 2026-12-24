"""The semidefinite relaxation of max-cut (Goemans and Williamson).

A cut splits the nodes of a graph into two sets, and its weight is the sum of the weights of the
edges between them. The heaviest cut is hard to find, but a semidefinite program bounds its weight.
With the weights ``W`` of the edges and the Laplacian ``L = diag(W 1) - W``::

    max trace(L X) / 4    subject to  diag(X) = 1,  X positive semidefinite

The optimal value is at least the weight of the largest cut, and that weight is at least 0.878
times the optimal value.

The matrix ``X`` is symmetric with a constant unit diagonal (``tc.symmetric_from``): the variables
are the entries below the diagonal, and ``diag(X) = 1`` needs no constraint.

The script draws a random graph and makes two checks that do not depend on the solver's convergence
test.

- The dual certificate. With the dual matrix ``Lambda`` of ``X >= 0`` (the output ``Lambda1_``),
  the vector ``y = diag(Lambda + L / 4)`` is feasible for the dual problem::

      min sum(y)    subject to  diag(y) - L / 4 >= 0

  when ``Lambda`` is positive semidefinite, and ``sum(y)`` equals the optimal value when the gap
  ``trace(Lambda X)`` is zero.

- Brute force. The largest cut, over every split of the nodes, lies between 0.878 times the bound
  and the bound.

Run from the repository root with (``n`` nodes, default 12; brute force takes ``2^(n-1)`` cuts)::

    uv run python examples/semidefinite/max_cut.py [n] [--backend c] [--seed 0]

Reference: M. X. Goemans and D. P. Williamson, "Improved approximation algorithms for maximum cut
and satisfiability problems using semidefinite programming", Journal of the ACM 42(6):1115-1145,
1995 (DOI 10.1145/227683.227684).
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


def build_solver(n: int, backend: str) -> type:
    """Generate the solver.

    Args:
        n (int): the number of nodes.
        backend (str): the code generator.

    Returns:
        type: the solver class.
    """
    L = tc.variable("L", n, n)
    x = tc.variable("x", n * (n - 1) // 2)  # the entries below the diagonal
    X = tc.symmetric_from(tc.ones(n), x)  # the matrix, with unit diagonal
    Lambda1 = tc.variable("Lambda1_", n, n)  # the dual matrix of the matrix inequality
    return tc.optimize(
        objective=-tc.trace(L @ X) / 4,
        variables=[x],
        constraints=[tc.matrix_ge(X, tc.zeros(n, n))],
        parameters=[L],
        outputs={"X": X, "Lambda": Lambda1},
        options=OPTIONS,
        backend=backend,
        classname=f"sdp_max_cut_{n}",
    )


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
    rng = np.random.default_rng(seed)
    W = np.triu(rng.uniform(0, 1, (n, n)) * (rng.uniform(0, 1, (n, n)) < 0.5), 1)
    W = W + W.T  # shape: (n, n), symmetric with zero diagonal
    L = np.diag(W.sum(axis=1)) - W  # shape: (n, n)
    Solver = build_solver(n, backend)
    solver = Solver()
    solver.set(L=L, x=np.zeros(n * (n - 1) // 2))  # X = I is strictly feasible
    result, outputs, elapsed = solve(solver)
    X, Lambda = outputs["X"], outputs["Lambda"]
    bound = float(np.trace(L @ X) / 4)
    dual = float(np.sum(np.diag(Lambda + L / 4)))
    return {
        "Newton steps": result.iterations,
        "solve time (ms)": 1e3 * elapsed,
        "bound": bound,
        "relative gap to the dual value": abs(dual - bound) / bound,
        "smallest eigenvalue of the dual matrix": float(np.linalg.eigvalsh(Lambda)[0]),
        "largest cut / bound": largest_cut(W) / bound,
    }


if __name__ == "__main__":
    run("Semidefinite relaxation of max-cut", example, 12)
