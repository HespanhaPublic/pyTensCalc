"""A state feedback that stabilizes a linear system, by a linear matrix inequality.

For the system ``dx/dt = A x + B u``, the feedback ``u = K x`` is stabilizing when ``A + B K`` is
stable. In the variables ``Q`` (the inverse of a Lyapunov matrix) and ``Y = K Q``, the condition is
linear::

    A Q + Q A' + B Y + Y' B' negative definite,    Q positive definite

Many pairs satisfy it. This example looks for one that makes the first matrix as negative as
possible, with a moderate gain::

    min_{t, Q, Y}  t + rho |Y|^2
    subject to     A Q + Q A' + B Y + Y' B' <= t I,    I <= Q <= 100 I

where the bounds on ``Q`` keep ``t`` finite. The matrix ``Q`` is symmetric and built from its free
entries (``tc.symmetric``).

The script draws a random unstable system and checks, independently of the solver, that ``A + B K``
is stable, with ``K = Y inv(Q)``, and that the inequality holds.

Run from the repository root with (``n`` states, default 6, with 2 inputs)::

    uv run python examples/semidefinite/state_feedback.py [n] [--backend c] [--seed 0]

Reference: S. Boyd, L. El Ghaoui, E. Feron and V. Balakrishnan, "Linear Matrix Inequalities in
System and Control Theory", SIAM, 1994 (DOI 10.1137/1.9781611970777), Section 7.2.1 (the change of
variables ``Y = K Q``).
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


def build_solver(n: int, backend: str) -> type:
    """Generate the solver.

    Args:
        n (int): the number of states.
        backend (str): the code generator.

    Returns:
        type: the solver class.
    """
    A = tc.variable("A", n, n)
    B = tc.variable("B", n, INPUTS)
    q, Q = tc.symmetric("Q", n)  # the free entries and the matrix
    Y = tc.variable("Y", INPUTS, n)
    t = tc.variable("t")
    eye = tc.eye(n, n)
    lyapunov = A @ Q + Q @ A.T + B @ Y + Y.T @ B.T
    return tc.optimize(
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
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n)) + 0.5 * np.eye(n)  # shape: (n, n), unstable
    B = rng.standard_normal((n, INPUTS))  # shape: (n, INPUTS)
    # a strictly feasible start: Q = 2 I, Y = 0, t above the largest eigenvalue
    Q0 = 2 * np.eye(n)
    t0 = np.linalg.eigvalsh(A @ Q0 + Q0 @ A.T)[-1] + 1
    Solver = build_solver(n, backend)
    solver = Solver()
    solver.set(A=A, B=B, Q=Q0, Y=np.zeros((INPUTS, n)), t=t0)
    result, outputs, elapsed = solve(solver)
    Q, Y = outputs["Q"], outputs["Y"]
    K = Y @ np.linalg.inv(Q)  # shape: (INPUTS, n)
    lmi = A @ Q + Q @ A.T + B @ Y + Y.T @ B.T
    return {
        "Newton steps": result.iterations,
        "solve time (ms)": 1e3 * elapsed,
        "t": float(outputs["t"]),
        "largest real part, open loop": float(max(np.linalg.eigvals(A).real)),
        "largest real part, closed loop": float(max(np.linalg.eigvals(A + B @ K).real)),
        "largest eigenvalue of the inequality minus t": float(
            np.linalg.eigvalsh((lmi + lmi.T) / 2)[-1] - outputs["t"]
        ),
    }


if __name__ == "__main__":
    run("Stabilizing state feedback by a linear matrix inequality", example, 6)
