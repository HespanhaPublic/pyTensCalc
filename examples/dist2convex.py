"""The distance from a point to the convex hull of others, by a quadratic program.

The point is ``b``, with ``d = 9`` coordinates, and the others are the ``N = 100`` columns of the
matrix ``A``. Every point of their convex hull is a combination ``A x`` whose weights ``x`` are
nonnegative and sum to 1, so the closest one solves::

    minimize    |A x - b|^2
    subject to  sum(x) == 1,  x >= 0

The norm is written expanded, without the constant ``b' b``::

    J(x) = x' AA x - bA2' x,    AA = A' A,    bA2 = 2 A' b

so the parameters of the solver are ``AA`` (``N x N``) and ``bA2`` (``N``), and the number of
coordinates ``d`` does not affect its size.

The script generates one solver in C, calls it 1000 times from the same initial value to time it,
and checks the result against SciPy's ``minimize`` (SLSQP).

This is a port of TensCalc's ``examples/dist2convex.m``, with the same formulation and
``regularization="fixed"``, but without its affine step. MATLAB's ``randn`` cannot be reproduced in
numpy, so the data, and the cost, differ from MATLAB's.

Run from the repository root with::

    uv run python examples/dist2convex.py
"""

from __future__ import annotations

import io
import sys
import tempfile
import time

import numpy as np
import scipy.optimize

import pytenscalc as tc

BACKEND = "c"  # cmex2optimizeCS
# MATLAB's solverVerboseLevel=2 prints a summary of each of the 1000 solves; 1 prints only errors
OPTIONS = tc.OptimizeOptions(
    regularization="fixed",
    verbose_level=1,
)


def build_solver(N: int) -> type:
    """Generate the solver.

    Args:
        N (int): number of points.

    Returns:
        type: the solver class; parameters ``AA`` (N x N) and ``bA2`` (N); variable ``x`` (N);
        outputs ``J`` and ``x``.
    """
    # using an equality constraint
    x = tc.variable("x", N)
    constraints = [tc.sum(x) == 1, x >= 0]

    # expanding the norm: J = (x' A' - b') (A x - b) = x' (A' A) x - 2 b' A x + b' b
    AA = tc.variable("AA", N, N)
    bA2 = tc.variable("bA2", N)
    J = x @ AA @ x - bA2 @ x

    return tc.optimize(
        objective=J,
        variables=[x],
        constraints=constraints,
        parameters=[AA, bA2],
        outputs={"J": J, "x": x},
        options=OPTIONS,
        backend=BACKEND,
        classname="tmp_mind2cvx",
        folder=tempfile.mkdtemp(prefix="pytenscalc_dist2convex_"),
    )


def main() -> None:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)
    N = 100
    d = 9

    start = time.perf_counter()
    Solver = build_solver(N)
    print(f"done generating the solver ({time.perf_counter() - start:.3f} sec)")

    rng = np.random.default_rng(0)
    A = rng.standard_normal((d, N))  # shape: (d, N)
    b = rng.standard_normal(d)  # shape: (d,)

    solver = Solver()
    solver.set(AA=A.T @ A, bA2=2 * A.T @ b)
    solver.set(x=1 / 2 / N * np.ones(N))  # the initial value

    # solve the optimization, many times, to time it
    repeats = 1000
    iterations = np.zeros(repeats)
    times = np.zeros(repeats)
    for i in range(repeats):
        result = solver.solve(mu0=1.0, max_iter=30)
        assert result.success
        iterations[i] = result.iterations
        times[i] = result.time
    print(
        f"iter:   mean={iterations.mean():.2f}, min={iterations.min():.2f}, "
        f"max={iterations.max():.2f}"
    )
    print(
        f"time [us]:   median={1e6 * np.median(times):.2f}, min={1e6 * times.min():.2f}, "
        f"max={1e6 * times.max():.2f}"
    )

    outputs = solver.get_outputs()
    J, x = outputs["J"], outputs["x"]
    print(f"cost = {J:.6g}, distance = {np.sqrt(J + b @ b):.6g}")
    print(f"sum(x) = {x.sum():.6g}, min(x) = {x.min():.3g}")

    # the same quadratic program with SciPy
    reference = scipy.optimize.minimize(
        lambda z: z @ A.T @ A @ z - 2 * b @ A @ z,
        np.full(N, 1 / N),
        method="SLSQP",
        bounds=[(0, None)] * N,
        constraints=[{"type": "eq", "fun": lambda z: z.sum() - 1}],
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    print(f"SciPy's SLSQP: cost = {reference.fun:.6g}")
    assert abs(J - reference.fun) < 1e-4


if __name__ == "__main__":
    main()
