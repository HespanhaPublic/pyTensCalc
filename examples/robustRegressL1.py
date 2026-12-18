"""Port of TensCalc's example ``examples/robustRegressL1.m``: L1-regularized (square-root lasso)
regression.

Generates a solver for

    minimize  |y - theta0 ones(m) - H theta|_2 + lambda |theta|_1
    w.r.t.    theta0 in R, theta in R^n

with ``m = 1000`` data points and ``n = 15`` independent variables, writing ``|theta|_1`` as
``sum(absTheta)`` with the slack variables ``absTheta > theta`` and ``absTheta > -theta``. The
solver is generated once and then used on three sets of synthetic data (a sparse ``theta``), each
result checked against SciPy's ``minimize`` (SLSQP) on the same problem.

The C backend is used (``cmex2optimizeCS``), with ``scale_cost=1`` as in MATLAB. The MATLAB example
asks whether to create the solver; this script always does, in a temporary folder. MATLAB's
``randn`` cannot be reproduced in numpy, so the data, and the results, differ from MATLAB's.

Run from the repository root with::

    uv run python examples/robustRegressL1.py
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
OPTIONS = tc.OptimizeOptions(scale_cost=1, verbose_level=2)


def reference_solution(
    y: np.ndarray, H: np.ndarray, weight: float, theta0: float, theta: np.ndarray
) -> scipy.optimize.OptimizeResult:
    """Solve the same problem, in ``(theta0, theta, absTheta)``, with SciPy's SLSQP.

    Args:
        y (np.ndarray): the measurements, shape ``(m,)``.
        H (np.ndarray): the independent variables, shape ``(m, n)``.
        weight (float): the weight ``lambda`` of the L1 norm.
        theta0 (float): initial value of ``theta0``.
        theta (np.ndarray): initial value of ``theta``, shape ``(n,)``.

    Returns:
        scipy.optimize.OptimizeResult: the result; ``x`` packs ``theta0``, ``theta`` and
        ``absTheta``.
    """
    n = H.shape[1]

    def cost(z: np.ndarray) -> float:
        return np.linalg.norm(y - z[0] - H @ z[1 : n + 1]) + weight * z[n + 1 :].sum()

    return scipy.optimize.minimize(
        cost,
        np.concatenate([[theta0], theta, np.abs(theta) + 1]),
        method="SLSQP",
        constraints=[
            {"type": "ineq", "fun": lambda z: z[n + 1 :] - z[1 : n + 1]},
            {"type": "ineq", "fun": lambda z: z[n + 1 :] + z[1 : n + 1]},
        ],
        options={"ftol": 1e-14, "maxiter": 1000},
    )


def main() -> None:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)
    np.set_printoptions(precision=4, suppress=True, linewidth=100)
    m = 1000  # size of the training data
    n = 15  # number of independent variables

    # generate the solver
    lambda_ = tc.variable("lambda")
    theta0 = tc.variable("theta0")
    theta = tc.variable("theta", n)
    abs_theta = tc.variable("absTheta", n)
    y = tc.variable("y", m)
    H = tc.variable("H", m, n)

    v2 = tc.norm2(y - theta0 * tc.ones(m) - H @ theta)
    J = tc.sqrt(v2) + lambda_ * tc.sum(abs_theta)

    start = time.perf_counter()
    Solver = tc.optimize(
        objective=J,
        variables=[theta0, theta, abs_theta],
        constraints=[abs_theta > theta, abs_theta > -theta],
        parameters=[lambda_, y, H],
        outputs={"theta": theta, "theta0": theta0, "J": J},
        options=OPTIONS,
        backend=BACKEND,
        classname="tmp_lasso",
        folder=tempfile.mkdtemp(prefix="pytenscalc_robustRegressL1_"),
    )
    print(f"done generating the solver ({time.perf_counter() - start:.3f} sec)")

    # use the solver
    solver = Solver()
    rng = np.random.default_rng(0)  # fixed seed for reproducibility

    weight = 10.0
    solver.set_lambda(weight)

    for _ in range(3):
        # generate synthetic training data
        this_theta = rng.standard_normal(n)  # shape: (n,)
        this_theta[rng.random(n) < 0.5] = 0
        this_theta0 = rng.standard_normal()
        this_H = rng.standard_normal((m, n))  # shape: (m, n)
        this_y = this_theta0 + this_H @ this_theta + 0.2 * rng.standard_normal(m)  # shape: (m,)

        # set the parameters
        solver.set_y(this_y)
        solver.set_H(this_H)

        # random initial value for the solver
        start_theta = 0.01 * rng.standard_normal(n)  # shape: (n,)
        start_theta0 = np.mean(this_y - this_H @ start_theta)
        solver.set_theta0(start_theta0)
        solver.set_theta(start_theta)
        solver.set_absTheta(np.abs(start_theta) + 1)

        # solve the optimization
        result = solver.solve(mu0=0.001, max_iter=100)
        outputs = solver.get_outputs()
        print(f"Cost = {outputs['J']:.2f}, theta0 = {outputs['theta0']:.3f}, theta =")
        print(outputs["theta"])
        print(f"(true theta0 = {this_theta0:.3f}, theta =\n{this_theta})")
        if result.status != tc.Status.SUCCESS:
            raise RuntimeError("Solver failed")

        reference = reference_solution(this_y, this_H, weight, start_theta0, start_theta)
        print(f"SciPy's SLSQP: cost = {reference.fun:.2f}\n")
        assert abs(outputs["J"] - reference.fun) < 1e-4 * abs(reference.fun)
        np.testing.assert_allclose(outputs["theta"], reference.x[1 : n + 1], atol=1e-3)


if __name__ == "__main__":
    main()
