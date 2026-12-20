"""The minimum-volume ellipsoid ``{x : |A x + b| <= 1}`` that contains ``m`` points ``x_1``, ...,
``x_m`` of dimension ``d``::

    min -log det(A)  subject to  |A x_k + b|^2 <= 1,  k = 1, ..., m

The volume is proportional to ``1 / det(A)``. ``A`` is a symmetric matrix built from its free
entries (``tc.symmetric``): ``Q A`` describes the same ellipsoid for any rotation ``Q``, and the
symmetric positive definite ``A`` is the one of them that the problem then determines. The cost is a
log-determinant barrier of ``A`` itself, so no matrix inequality is needed: the cost grows without
bound as ``A`` approaches a singular matrix. Checked against Khachiyan's algorithm (with the step of
Todd and Yildirim), which gives the ellipsoid as ``(x - c)' E (x - c) <= 1``, so ``E = A'A`` and
``c = -inv(A) b``.

Run from the repository root with (``m`` points, default 50, in dimension 3)::

    uv run python examples/semidefinite/min_volume_ellipsoid.py [m] [--backend c] [--seed 0]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdp_common import run, solve

import pytenscalc as tc

DIMENSION = 3
# no matrix inequality here, so the affine (predictor) step can be used: it lowers the barrier
# parameter much faster than the default, which takes over 100 Newton steps on this problem
OPTIONS = tc.OptimizeOptions(verbose_level=0, skip_affine=False)


def khachiyan(
    points: np.ndarray, tolerance: float = 1e-12, max_iter: int = 1_000_000
) -> tuple[np.ndarray, np.ndarray]:
    """The minimum-volume ellipsoid by Khachiyan's algorithm.

    Args:
        points (np.ndarray): the points, as columns, shape (d, m).
        tolerance (float): the largest step at the end.
        max_iter (int): the largest number of iterations.

    Returns:
        tuple[np.ndarray, np.ndarray]: ``E``, shape (d, d), and the center ``c``, shape (d,), of
        the ellipsoid ``(x - c)' E (x - c) <= 1``.
    """
    d, m = points.shape
    lifted = np.vstack([points, np.ones(m)])  # shape: (d + 1, m)
    weights = np.full(m, 1 / m)  # shape: (m,)
    for _ in range(max_iter):
        M = (lifted * weights) @ lifted.T  # shape: (d + 1, d + 1)
        distances = np.einsum("ik,ij,jk->k", lifted, np.linalg.inv(M), lifted)  # shape: (m,)
        k = int(np.argmax(distances))
        step = (distances[k] - d - 1) / ((d + 1) * (distances[k] - 1))
        if step < tolerance:
            break
        weights *= 1 - step
        weights[k] += step
    center = points @ weights  # shape: (d,)
    scatter = (points * weights) @ points.T - np.outer(center, center)  # shape: (d, d)
    return np.linalg.inv(scatter) / d, center


def example(m: int = 50, backend: str = "c", seed: int = 0) -> dict[str, Any]:
    """Solve for ``m`` random points and check the ellipsoid.

    Args:
        m (int): the number of points.
        backend (str): the code generator.
        seed (int): the seed of the random points.

    Returns:
        dict[str, Any]: the summary: Newton steps, solve time, the volume ratio to the unit ball
        and the errors of ``E`` and of the center.
    """
    points = tc.variable("points", DIMENSION, m)
    a, A = tc.symmetric("A", DIMENSION)  # the free entries and the matrix
    b = tc.variable("b", DIMENSION, 1)
    image = A @ points + b @ tc.ones(1, m)  # shape: (DIMENSION, m)
    Solver = tc.optimize(
        objective=-tc.logdet(tc.ldl(A)),
        variables=[a, b],
        constraints=[tc.sum(image * image, axis=0) <= tc.ones(m)],
        parameters=[points],
        outputs={"A": A, "b": b},
        options=OPTIONS,
        backend=backend,
        classname=f"sdp_min_volume_ellipsoid_{m}",
    )
    rng = np.random.default_rng(seed)
    points0 = rng.standard_normal((DIMENSION, m)) * np.array([[3.0], [1.0], [0.5]])  # shape: (3, m)
    # a strictly feasible start: a ball around the mean that contains every point
    mean = points0.mean(axis=1)  # shape: (3,)
    radius = 1.1 * np.linalg.norm(points0 - mean[:, None], axis=0).max()
    A0 = np.eye(DIMENSION) / radius
    solver = Solver()
    solver.set(points=points0, A=A0, b=-A0 @ mean[:, None])
    result, outputs, elapsed = solve(solver)
    A1, b1 = outputs["A"], outputs["b"][:, 0]
    E, center = khachiyan(points0)
    return {
        "Newton steps": result.iterations,
        "solve time (ms)": 1e3 * elapsed,
        "volume / volume of the unit ball": float(1 / np.linalg.det(A1)),
        "relative error of E": float(np.abs(A1.T @ A1 - E).max() / np.abs(E).max()),
        "error of the center": float(np.abs(-np.linalg.solve(A1, b1) - center).max()),
    }


if __name__ == "__main__":
    run("Minimum-volume ellipsoid around points", example, 50)
