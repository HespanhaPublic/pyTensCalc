"""Localization of a moving point from distances, from Section 8 of the TensCalc paper.

The point's positions ``p(t)``, ``t = 1, ..., N``, are reconstructed from noisy measurements
``tilde d_i(t)`` of its distances to ``M = 5`` beacons at the fixed positions ``b_i``, by maximum
likelihood::

    minimize    sum_t sum_i (|p(t) - b_i| - tilde d_i(t))^2 + weight sum_t |a(t)|^2
    w.r.t.      p(t) in R^3, t = 1, ..., N
    subject to  p_min <= p(t) <= p_max

where the velocity and the acceleration of the point are::

    v(t) = p(t + 1) - p(t),    a(t) = v(t + 1) - v(t)

The problem is not convex.

The paper times it against ``N``. As in its MATLAB script ``d_local.m``:

- the beacons are at 5 corners of the cube ``[-2, 2]^3``, the box is ``[-1, 1]^3``, and ``weight =
  1`` (the paper's ``lambda``);
- each instance draws a trajectory centered at the origin, with a constant velocity ``1 / N`` in
  each coordinate and accelerations of standard deviation ``0.1 / N``, and distances with noise of
  standard deviation 0.1;
- the solver starts from ``p = 0``;
- it adds no multiple of the identity to the Hessian, and takes an affine step
  (``affine_step=True``).

Run from the repository root with (``N`` defaults to 100)::

    uv run python examples/tenscalc_paper/localization.py [N] [--backend c] [--repeats 1000]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

import pytenscalc as tc

BEACONS = 2 * np.array(
    [
        [+1, +1, +1, -1, -1],
        [+1, +1, -1, -1, -1],
        [+1, -1, -1, -1, +1],
    ],
    dtype=float,
)  # shape: (3, M), one beacon per column
M = BEACONS.shape[1]
LAMBDA = 1.0  # the weight of the accelerations
BOX = np.array([[-1.0, 1.0]] * 3)  # shape: (3, 2), columns p_min and p_max
OPTIONS = tc.OptimizeOptions(
    affine_step=True,
    weight_correction=False,  # as TensCalc
    regularization="none",
    verbose_level=0,
)


def distances(p: np.ndarray, beacons: np.ndarray) -> np.ndarray:
    """Distances from the positions to the beacons.

    Args:
        p (np.ndarray): positions, one per column; shape: (3, N).
        beacons (np.ndarray): beacons, one per column; shape: (3, M).

    Returns:
        np.ndarray: the distances; shape: (N, M).
    """
    return np.linalg.norm(p.T[:, None, :] - beacons.T[None, :, :], axis=2)


def build(
    N: int,
    backend: str = "c",
    folder: str | Path | None = None,
    options: tc.OptimizeOptions = OPTIONS,
    classname: str | None = None,
) -> type:
    """Generate the solver for ``N`` times.

    Args:
        N (int): number of times.
        backend (str): the code generator.
        folder (str | Path | None): folder of the generated code (``None``: pytenscalc's cache).
        options (tc.OptimizeOptions): the solver's options.
        classname (str | None): name of the class (default ``localization_<N>``).

    Returns:
        type: the solver class; parameters ``B`` (3 x M), ``tilde_d`` (N x M), ``weight`` and
        ``pbox`` (3 x 2); variable ``p`` (3 x N); outputs ``J`` and ``p``.
    """
    # parameters
    B = tc.variable("B", 3, M)
    tilde_d = tc.variable("tilde_d", N, M)
    weight = tc.variable("weight")
    pbox = tc.variable("pbox", 3, 2)
    # optimization variables
    p = tc.variable("p", 3, N)
    # criteria
    pB = tc.tile(tc.reshape(p, (3, N, 1)), (1, 1, M)) - tc.tile(
        tc.reshape(B, (3, 1, M)), (1, N, 1)
    )  # vectors from the beacons to the point; shape: (3, N, M)
    d = tc.sqrt(tc.tprod(pB, [-1, 1, 2], pB, [-1, 1, 2]))  # distances; shape: (N, M)
    v = p[:, 1:] - p[:, :-1]  # velocity
    a = v[:, 1:] - v[:, :-1]  # acceleration
    # the errors of the distances, plus the penalty on the acceleration
    J = tc.sum_squares(tilde_d - d) + weight * tc.sum_squares(a)
    # constraints
    constraints = [
        p >= tc.tile(pbox[:, 0:1], (1, N)),
        p <= tc.tile(pbox[:, 1:2], (1, N)),
    ]
    return tc.optimize(
        objective=J,
        variables=[p],
        constraints=constraints,
        parameters=[B, tilde_d, weight, pbox],
        outputs={"J": J, "p": p},
        options=options,
        backend=backend,
        classname=classname or f"localization_{N}",
        folder=folder,
    )


def set_fixed(solver: Any) -> None:
    """Set the parameters that are the same for every instance.

    Args:
        solver (Any): an instance of the solver class.
    """
    solver.set(B=BEACONS, weight=LAMBDA, pbox=BOX)


def set_instance(solver: Any, rng: np.random.Generator, N: int) -> dict[str, np.ndarray]:
    """Set the data and the initial values of a random instance.

    Args:
        solver (Any): an instance of the solver class.
        rng (np.random.Generator): the random generator.
        N (int): number of times.

    Returns:
        dict[str, np.ndarray]: the true positions ``p`` and the measured distances ``tilde_d``.
    """
    a = 0.1 / N * rng.standard_normal((3, N - 2))  # shape: (3, N - 2)
    v = np.hstack([np.zeros((3, 1)), np.cumsum(a, axis=1)])  # shape: (3, N - 1)
    v = v - v.mean(axis=1, keepdims=True) + 1 / N  # velocity bias
    p = np.hstack([np.zeros((3, 1)), np.cumsum(v, axis=1)])  # shape: (3, N)
    p = p - p.mean(axis=1, keepdims=True)
    tilde_d = distances(p, BEACONS) + 0.1 * rng.standard_normal((N, M))  # shape: (N, M)
    solver.set(tilde_d=tilde_d, p=np.zeros((3, N)))
    return {"p": p, "tilde_d": tilde_d}


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import common

    common.run_example(sys.modules[__name__], "Distance-based localization of the TensCalc paper")


if __name__ == "__main__":
    main()
