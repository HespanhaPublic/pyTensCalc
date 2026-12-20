"""The H-infinity norm of a stable system ``dx/dt = A x + B w``, ``z = C x`` by the bounded-real
lemma: ``|G|_inf < gamma`` if and only if some ``P`` gives::

    [ A'P + PA + C'C   PB          ]
    [ B'P              -gamma^2 I  ]   negative definite

so the smallest ``g = gamma^2`` with such a ``P`` is the square of the norm (the barrier keeps the
inequality strict). ``P`` is a symmetric matrix built from its free entries (``tc.symmetric``).
Checked against the peak over frequency of the largest singular value of ``C (jw I - A)^-1 B``: a
sweep, refined with ``scipy.optimize.minimize_scalar``.

Run from the repository root with (``n`` states, default 8, with 2 inputs and 2 outputs)::

    uv run python examples/semidefinite/hinf_norm.py [n] [--backend c] [--seed 0]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg
import scipy.optimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lyapunov import hurwitz_matrix
from sdp_common import OPTIONS, run, solve

import pytenscalc as tc

INPUTS = 2
OUTPUTS = 2


def peak_gain(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> float:
    """The H-infinity norm by a frequency sweep, refined around the peak.

    Args:
        A (np.ndarray): the state matrix, shape (n, n).
        B (np.ndarray): the input matrix, shape (n, m).
        C (np.ndarray): the output matrix, shape (p, n).

    Returns:
        float: the largest singular value of ``C (jw I - A)^-1 B`` over ``w >= 0``.
    """
    n = A.shape[0]

    def gain(w: float) -> float:
        response = C @ np.linalg.solve(1j * w * np.eye(n) - A, B)  # shape: (p, m)
        return float(np.linalg.svd(response, compute_uv=False)[0])

    frequencies = np.concatenate([[0.0], np.logspace(-3, 3, 2000)])
    gains = [gain(w) for w in frequencies]
    k = int(np.argmax(gains))
    if k == 0:
        return gains[0]
    low, high = frequencies[max(k - 1, 0)], frequencies[min(k + 1, len(frequencies) - 1)]
    refined = scipy.optimize.minimize_scalar(
        lambda w: -gain(w), bounds=(low, high), method="bounded", options={"xatol": 1e-12}
    )
    return max(gains[k], -float(refined.fun))


def example(n: int = 8, backend: str = "c", seed: int = 0) -> dict[str, Any]:
    """Solve for a random stable system with ``n`` states and check the norm.

    Args:
        n (int): the number of states.
        backend (str): the code generator.
        seed (int): the seed of the random system.

    Returns:
        dict[str, Any]: the summary: Newton steps, solve time, the norm and its error.
    """
    A = tc.variable("A", n, n)
    B = tc.variable("B", n, INPUTS)
    C = tc.variable("C", OUTPUTS, n)
    p, P = tc.symmetric("P", n)  # the free entries and the matrix
    g = tc.variable("g")  # gamma^2
    matrix = tc.vstack(
        [
            tc.hstack([A.T @ P + P @ A + C.T @ C, P @ B]),
            tc.hstack([B.T @ P, -g * tc.eye(INPUTS, INPUTS)]),
        ]
    )
    Solver = tc.optimize(
        objective=g,
        variables=[p, g],
        constraints=[tc.matrix_le(matrix, tc.zeros(n + INPUTS, n + INPUTS))],
        parameters=[A, B, C],
        outputs={"g": g},
        options=OPTIONS,
        backend=backend,
        classname=f"sdp_hinf_norm_{n}",
    )
    rng = np.random.default_rng(seed)
    A0 = hurwitz_matrix(rng, n)
    B0 = rng.standard_normal((n, INPUTS))  # shape: (n, INPUTS)
    C0 = rng.standard_normal((OUTPUTS, n))  # shape: (OUTPUTS, n)
    # a strictly feasible start: A'P + PA + C'C = -I, and g above |P B|^2 (Schur complement)
    P0 = scipy.linalg.solve_continuous_lyapunov(A0.T, -(C0.T @ C0 + np.eye(n)))
    g0 = 2 * np.linalg.norm(P0 @ B0, 2) ** 2 + 1
    solver = Solver()
    solver.set(A=A0, B=B0, C=C0, P=P0, g=g0)
    result, outputs, elapsed = solve(solver)
    gamma = float(np.sqrt(outputs["g"]))
    expected = peak_gain(A0, B0, C0)
    return {
        "Newton steps": result.iterations,
        "solve time (ms)": 1e3 * elapsed,
        "H-infinity norm": gamma,
        "relative error of the norm": abs(gamma - expected) / expected,
    }


if __name__ == "__main__":
    run("H-infinity norm by the bounded-real lemma", example, 8)
