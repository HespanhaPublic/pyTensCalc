"""Port of TensCalc's example ``examples/dist2convex.m``: distance from a point to the convex hull
of others.

Finds the convex combination ``x`` (``sum(x) == 1``, ``x >= 0``, size ``N = 100``) that minimizes
``|A x - b|^2``, with ``A`` of size ``d x N`` (``d = 9``), written with the norm expanded, as the
MATLAB example does by default: ``J(x) = x' (A' A) x - (2 A' b)' x``, with the parameters
``AA = A' A`` and ``bA2 = 2 A' b``. The solver is called 1000 times, from the same initial value, to
time it. The result is checked against SciPy's ``minimize`` (SLSQP).

The C backend is used (``cmex2optimizeCS``), with the MATLAB example's options:
``add_eye_to_hessian=True``, ``adjust_add_eye_to_hessian=False``. MATLAB's ``randn`` cannot be
reproduced in numpy, so the data, and the cost, differ from MATLAB's.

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
    add_eye_to_hessian=True,
    adjust_add_eye_to_hessian=False,
    verbose_level=1,
)


def main() -> None:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)
    N = 100
    d = 9

    # using an equality constraint
    x = tc.variable("x", N)
    constraints = [tc.sum(x) == 1, x >= 0]

    # expanding the norm: J = (x' A' - b') (A x - b) = x' (A' A) x - 2 b' A x + b' b
    AA = tc.variable("AA", N, N)
    bA2 = tc.variable("bA2", N)
    J = x @ AA @ x - bA2 @ x

    start = time.perf_counter()
    Solver = tc.optimize(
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
    print(f"done generating the solver ({time.perf_counter() - start:.3f} sec)")

    rng = np.random.default_rng(0)
    A = rng.standard_normal((d, N))  # shape: (d, N)
    b = rng.standard_normal(d)  # shape: (d,)

    solver = Solver()
    solver.set(AA=A.T @ A, bA2=2 * A.T @ b)
    x0 = 1 / 2 / N * np.ones(N)  # shape: (N,)
    solver.set_x(x0)

    # solve the optimization, many times, to time it
    repeats = 1000
    iterations = np.zeros(repeats)
    times = np.zeros(repeats)
    for i in range(repeats):
        result = solver.solve(mu0=1.0, max_iter=30)
        assert result.status == tc.Status.SUCCESS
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
    print(f"cost = {outputs['J']:.6g}, distance = {np.sqrt(outputs['J'] + b @ b):.6g}")
    print(f"sum(x) = {outputs['x'].sum():.6g}, min(x) = {outputs['x'].min():.3g}")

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
    assert abs(outputs["J"] - reference.fun) < 1e-4


if __name__ == "__main__":
    main()
