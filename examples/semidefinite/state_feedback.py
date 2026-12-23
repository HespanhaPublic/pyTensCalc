"""A stabilizing state feedback ``u = K x`` for ``dx/dt = A x + B u`` by a linear matrix
inequality: with ``Q = inv(P)`` and ``Y = K Q``, ``A + B K`` is stable when::

    A Q + Q A' + B Y + Y' B' negative definite,   Q positive definite

This example finds the most negative ``t`` with ``A Q + Q A' + B Y + Y' B' <= t I`` and
``I <= Q <= 100 I`` (the bounds on ``Q`` keep ``t`` finite), with ``rho |Y|^2`` in the cost to keep
the gain moderate; ``Q`` is a symmetric matrix built from its free entries (``tc.symmetric``). The
check is independent of the solver: ``A + B K`` is stable, with ``K = Y inv(Q)``, and the
inequality holds at the solution.

Run from the repository root with (``n`` states, default 6, with 2 inputs)::

    uv run python examples/semidefinite/state_feedback.py [n] [--backend c] [--seed 0]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdp_common import OPTIONS, run, solve

import pytenscalc as tc

INPUTS = 2
Q_MAX = 100.0  # Q <= Q_MAX I
RHO = 1e-4  # weight of |Y|^2


def example(n: int = 6, backend: str = "c", seed: int = 0) -> dict[str, Any]:
    """Solve for a random unstable system with ``n`` states and check the feedback.

    Args:
        n (int): the number of states.
        backend (str): the code generator.
        seed (int): the seed of the random system.

    Returns:
        dict[str, Any]: the summary: Newton steps, solve time, the bound ``t`` and the largest
        real part of the eigenvalues of ``A`` and ``A + B K``.
    """
    A = tc.variable("A", n, n)
    B = tc.variable("B", n, INPUTS)
    q, Q = tc.symmetric("Q", n)  # the free entries and the matrix
    Y = tc.variable("Y", INPUTS, n)
    t = tc.variable("t")
    eye = tc.eye(n, n)
    lyapunov = A @ Q + Q @ A.T + B @ Y + Y.T @ B.T
    Solver = tc.optimize(
        objective=t + RHO * tc.sum_squares(Y),
        variables=[q, Y, t],
        constraints=[
            tc.matrix_le(lyapunov, t * eye),
            tc.matrix_ge(Q, eye),
            tc.matrix_le(Q, Q_MAX * eye),
        ],
        parameters=[A, B],
        outputs={"Q": Q, "Y": Y, "t": t},
        options=OPTIONS,
        backend=backend,
        classname=f"sdp_state_feedback_{n}",
    )
    rng = np.random.default_rng(seed)
    A0 = rng.standard_normal((n, n)) + 0.5 * np.eye(n)  # shape: (n, n), unstable
    B0 = rng.standard_normal((n, INPUTS))  # shape: (n, INPUTS)
    # a strictly feasible start: Q = 2 I, Y = 0, t above the largest eigenvalue
    Q0 = 2 * np.eye(n)
    t0 = np.linalg.eigvalsh(A0 @ Q0 + Q0 @ A0.T)[-1] + 1
    solver = Solver()
    solver.set(A=A0, B=B0, Q=Q0, Y=np.zeros((INPUTS, n)), t=t0)
    result, outputs, elapsed = solve(solver)
    Q1, Y1 = outputs["Q"], outputs["Y"]
    K = Y1 @ np.linalg.inv(Q1)  # shape: (INPUTS, n)
    lmi = A0 @ Q1 + Q1 @ A0.T + B0 @ Y1 + Y1.T @ B0.T
    return {
        "Newton steps": result.iterations,
        "solve time (ms)": 1e3 * elapsed,
        "t": float(outputs["t"]),
        "largest real part, open loop": float(max(np.linalg.eigvals(A0).real)),
        "largest real part, closed loop": float(max(np.linalg.eigvals(A0 + B0 @ K).real)),
        "largest eigenvalue of the inequality minus t": float(
            np.linalg.eigvalsh((lmi + lmi.T) / 2)[-1] - outputs["t"]
        ),
    }


if __name__ == "__main__":
    run("Stabilizing state feedback by a linear matrix inequality", example, 6)
