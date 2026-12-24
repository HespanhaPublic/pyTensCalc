"""L1-regularized regression with a norm that is not squared (the square-root lasso).

The data are ``m = 1000`` values ``y`` and the ``n = 15`` independent variables of each, the rows
of the matrix ``H``. The regression finds the offset ``theta0`` and the coefficients ``theta``::

    minimize  |y - theta0 - H theta|_2 + weight |theta|_1

The first norm is not squared, so an outlier costs less than in least squares, and the 1-norm
drives the coefficients that do not matter to zero. To avoid the absolute values, the 1-norm is
written with slack variables ``abs_theta``::

    |theta|_1 = sum(abs_theta)    with  abs_theta > theta,  abs_theta > -theta

The solver is generated once, in C, and solves three sets of synthetic data, with a sparse
``theta``. Each result is checked against SciPy's ``minimize`` (SLSQP) on the same problem.

This is a port of TensCalc's ``examples/robustRegressL1.m``, with its ``scale_cost=1``. MATLAB's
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
    """Solve the same problem, in ``(theta0, theta, abs_theta)``, with SciPy's SLSQP.

    Args:
        y (np.ndarray): the measurements, shape ``(m,)``.
        H (np.ndarray): the independent variables, shape ``(m, n)``.
        weight (float): the weight ``lambda`` of the L1 norm.
        theta0 (float): initial value of ``theta0``.
        theta (np.ndarray): initial value of ``theta``, shape ``(n,)``.

    Returns:
        scipy.optimize.OptimizeResult: the result; ``x`` packs ``theta0``, ``theta`` and
        ``abs_theta``.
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


def build_solver(m: int, n: int) -> type:
    """Generate the solver.

    Args:
        m (int): size of the training data.
        n (int): number of independent variables.

    Returns:
        type: the solver class; parameters ``weight``, ``y`` (m) and ``H`` (m x n); variables
        ``theta0``, ``theta`` (n) and ``abs_theta`` (n); outputs ``theta``, ``theta0`` and ``J``.
    """
    weight = tc.variable("weight")
    theta0 = tc.variable("theta0")
    theta = tc.variable("theta", n)
    abs_theta = tc.variable("abs_theta", n)
    y = tc.variable("y", m)
    H = tc.variable("H", m, n)

    v2 = tc.sum_squares(y - theta0 * tc.ones(m) - H @ theta)
    J = tc.sqrt(v2) + weight * tc.sum(abs_theta)

    return tc.optimize(
        objective=J,
        variables=[theta0, theta, abs_theta],
        constraints=[abs_theta > theta, abs_theta > -theta],
        parameters=[weight, y, H],
        outputs={"theta": theta, "theta0": theta0, "J": J},
        options=OPTIONS,
        backend=BACKEND,
        classname="tmp_lasso",
        folder=tempfile.mkdtemp(prefix="pytenscalc_robustRegressL1_"),
    )


def main() -> None:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)
    np.set_printoptions(precision=4, suppress=True, linewidth=100)
    m = 1000  # size of the training data
    n = 15  # number of independent variables

    start = time.perf_counter()
    Solver = build_solver(m, n)
    print(f"done generating the solver ({time.perf_counter() - start:.3f} sec)")

    # use the solver
    solver = Solver()
    rng = np.random.default_rng(0)  # fixed seed for reproducibility

    weight = 10.0
    solver.set(weight=weight)

    for _ in range(3):
        # generate synthetic training data
        true_theta = rng.standard_normal(n)  # shape: (n,)
        true_theta[rng.random(n) < 0.5] = 0
        true_theta0 = rng.standard_normal()
        H = rng.standard_normal((m, n))  # shape: (m, n)
        y = true_theta0 + H @ true_theta + 0.2 * rng.standard_normal(m)  # shape: (m,)
        solver.set(y=y, H=H)

        # random initial value for the solver
        theta = 0.01 * rng.standard_normal(n)  # shape: (n,)
        theta0 = np.mean(y - H @ theta)
        solver.set(theta0=theta0, theta=theta, abs_theta=np.abs(theta) + 1)

        # solve the optimization
        result = solver.solve(mu0=0.001, max_iter=100)
        outputs = solver.get_outputs()
        print(f"Cost = {outputs['J']:.2f}, theta0 = {outputs['theta0']:.3f}, theta =")
        print(outputs["theta"])
        print(f"(true theta0 = {true_theta0:.3f}, theta =\n{true_theta})")
        if not result.success:
            raise RuntimeError("Solver failed")

        reference = reference_solution(y, H, weight, theta0, theta)
        print(f"SciPy's SLSQP: cost = {reference.fun:.2f}\n")
        assert abs(outputs["J"] - reference.fun) < 1e-4 * abs(reference.fun)
        np.testing.assert_allclose(outputs["theta"], reference.x[1 : n + 1], atol=1e-3)


if __name__ == "__main__":
    main()
