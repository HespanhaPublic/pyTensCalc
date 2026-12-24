"""The ellipsoid of minimum volume that contains a set of points.

The points are ``x_1``, ..., ``x_m``, of dimension ``d``, and the ellipsoid is ``{x : |A x + b| <=
1}``. Its volume is proportional to ``1 / det(A)``, so the problem is::

    min -log det(A)    subject to  |A x_k + b|^2 <= 1,  k = 1, ..., m

The matrix ``A`` is symmetric and built from its free entries (``tc.symmetric``). Nothing is lost:
``Q A`` describes the same ellipsoid for any rotation ``Q``, and one of these matrices is symmetric
and positive definite.

The cost grows without bound as ``A`` approaches a singular matrix, so it keeps ``A`` positive
definite without a matrix inequality.

The script draws random points and checks the ellipsoid against Khachiyan's algorithm (with the
step of Todd and Yildirim), which gives it in the form ``(x - c)' E (x - c) <= 1``, so ``E = A'A``
and ``c = -inv(A) b``.

Run from the repository root with (``m`` points, default 50, in dimension 3)::

    uv run python examples/semidefinite/min_volume_ellipsoid.py [m] [--backend c] [--seed 0]
        [--plot [FOLDER]] [--show]

With ``--plot``, it also saves a figure of the points and the ellipsoid (``examples/plotting.py``).

References:

- S. Boyd and L. Vandenberghe, "Convex Optimization", Cambridge University Press, 2004, Section
  8.4.1 (the formulation, problem (8.11)).
- L. G. Khachiyan, "Rounding of polytopes in the real number model of computation", Mathematics of
  Operations Research 21(2):307-320, 1996 (DOI 10.1287/moor.21.2.307).
- M. J. Todd and E. A. Yildirim, "On Khachiyan's algorithm for the computation of minimum-volume
  enclosing ellipsoids", Discrete Applied Mathematics 155(13):1731-1744, 2007 (DOI
  10.1016/j.dam.2007.02.013).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdp_common import plotting, run, solve

import pytenscalc as tc

DIMENSION = 3
# the affine (predictor) step lowers the barrier parameter much faster than the default, which
# takes over 100 Newton steps on this problem
OPTIONS = tc.OptimizeOptions(verbose_level=0, affine_step=True)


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


def build_solver(m: int, backend: str) -> type:
    """Generate the solver.

    Args:
        m (int): the number of points.
        backend (str): the code generator.

    Returns:
        type: the solver class.
    """
    points = tc.variable("points", DIMENSION, m)
    a, A = tc.symmetric("A", DIMENSION)  # the free entries and the matrix
    b = tc.variable("b", DIMENSION, 1)
    image = A @ points + b @ tc.ones(1, m)  # shape: (DIMENSION, m)
    return tc.optimize(
        objective=-tc.logdet(tc.ldl(A)),
        variables=[a, b],
        constraints=[tc.sum(image * image, axis=0) <= tc.ones(m)],
        parameters=[points],
        outputs={"A": A, "b": b},
        options=OPTIONS,
        backend=backend,
        classname=f"sdp_min_volume_ellipsoid_{m}",
    )


def example(
    m: int = 50, backend: str = "c", seed: int = 0, plots: plotting.Plots | None = None
) -> dict[str, Any]:
    """Solve for ``m`` random points and check the ellipsoid.

    Args:
        m (int): the number of points.
        backend (str): the code generator.
        seed (int): the seed of the random points.
        plots (plotting.Plots | None): the figure to save; ``None`` for no figure.

    Returns:
        dict[str, Any]: the summary: Newton steps, solve time, the volume ratio to the unit ball
        and the errors of ``E`` and of the center.
    """
    rng = np.random.default_rng(seed)
    points = rng.standard_normal((DIMENSION, m)) * np.array([[3.0], [1.0], [0.5]])  # shape: (3, m)
    # a strictly feasible start: a ball around the mean that contains every point
    mean = points.mean(axis=1)  # shape: (3,)
    radius = 1.1 * np.linalg.norm(points - mean[:, None], axis=0).max()
    A0 = np.eye(DIMENSION) / radius
    Solver = build_solver(m, backend)
    solver = Solver()
    solver.set(points=points, A=A0, b=-A0 @ mean[:, None])
    result, outputs, elapsed = solve(solver)
    A, b = outputs["A"], outputs["b"][:, 0]
    E, center = khachiyan(points)
    if plots is not None and plots.enabled:
        plot(plots, points, A, b)
    return {
        "Newton steps": result.iterations,
        "solve time (ms)": 1e3 * elapsed,
        "volume / volume of the unit ball": float(1 / np.linalg.det(A)),
        "relative error of E": float(np.abs(A.T @ A - E).max() / np.abs(E).max()),
        "error of the center": float(np.abs(-np.linalg.solve(A, b) - center).max()),
    }


def plot(plots: plotting.Plots, points: np.ndarray, A: np.ndarray, b: np.ndarray) -> None:
    """The points and the ellipsoid ``{x : |A x + b| <= 1}`` in space.

    Args:
        plots (plotting.Plots): where the figure goes.
        points (np.ndarray): the points, as columns, shape (3, m).
        A (np.ndarray): the matrix of the ellipsoid, shape (3, 3).
        b (np.ndarray): its vector, shape (3,).
    """
    longitude, latitude = np.meshgrid(np.linspace(0, 2 * np.pi, 41), np.linspace(0, np.pi, 21))
    sphere = np.array(
        [
            np.sin(latitude) * np.cos(longitude),
            np.sin(latitude) * np.sin(longitude),
            np.cos(latitude),
        ]
    )  # shape: (3, 21, 41)
    surface = np.linalg.solve(A, sphere.reshape(3, -1) - b[:, None]).reshape(sphere.shape)
    touching = np.linalg.norm(A @ points + b[:, None], axis=0) > 1 - 1e-3  # shape: (m,)
    figure = plots.figure(figsize=(8, 5.5))
    axis = figure.add_subplot(projection="3d")
    axis.plot_wireframe(*surface, color="C0", linewidth=0.5, alpha=0.5)
    axis.scatter(*points[:, ~touching], color="0.4", s=15, label="points inside")
    axis.scatter(*points[:, touching], color="C3", s=40, label="points on the ellipsoid")
    axis.set_xlabel("$x_1$", labelpad=22)
    axis.set_ylabel("$x_2$", labelpad=8)
    axis.set_zlabel("$x_3$")
    axis.locator_params(axis="y", nbins=4)
    axis.locator_params(axis="z", nbins=3)
    axis.set_title("The ellipsoid of minimum volume that contains the points")
    axis.set_aspect("equal")
    axis.legend(loc="upper left")
    plots.save(figure, "ellipsoid")


if __name__ == "__main__":
    run("Minimum-volume ellipsoid around points", example, 50, "min_volume_ellipsoid")
