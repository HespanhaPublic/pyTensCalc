"""Port of TensCalc's example ``examples/slseq.m``: least squares with equality and inequality
constraints.

Finds the vector ``x`` (size ``n = 800``) that minimizes ``J(x) = |A x - b|^2``, with ``A`` of size
``N x n`` (``N = 10000``):

1. unconstrained, with numpy's least squares (MATLAB's ``\\``) and with a pytenscalc solver;
2. subject to ``C x == d`` (``m = 40`` equalities), checked against the KKT system;
3. subject to ``-0.02 <= x <= 0.02``;
4. subject to ``C x == d`` and ``-0.02 <= x <= 0.02``;

checked against SciPy's ``lsq_linear`` (3) and ``minimize`` (trust-constr) (4).

The data are the same as in MATLAB: ``RandomState(5489)`` is MATLAB's ``mt19937ar`` stream with
seed 0, and MATLAB fills matrices column by column. As in the MATLAB example, which uses
``class2optimizeCS``, the solvers run on a Python backend, and each is called twice; here on
``python-sparse``, 3 times faster per Newton step than the dense ``python``.

Run from the repository root with::

    uv run python examples/slseq.py [--plot [FOLDER]] [--show]

With ``--plot``, the script also saves the MATLAB example's figure: the entries of the solution with
equality constraints against those of the solutions with inequality constraints, and with both.
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
import scipy.optimize

import pytenscalc as tc
from pytenscalc.solvers import OptimizerMixin

EXAMPLES = Path(__file__).resolve().parent
if str(EXAMPLES) not in sys.path:  # run by runpy, which does not add the folder
    sys.path.insert(0, str(EXAMPLES))
import plotting

BACKEND = "python-sparse"  # class2optimizeCS is dense
OPTIONS = tc.OptimizeOptions(verbose_level=3)


def matlab_rand(stream: np.random.RandomState, *shape: int) -> np.ndarray:
    """Uniform random numbers in the order of MATLAB's ``rand(shape)`` (column by column).

    Args:
        stream (np.random.RandomState): the Mersenne-Twister stream.
        *shape (int): the shape of the array.

    Returns:
        np.ndarray: the array, of the given shape.
    """
    return stream.random_sample(shape[::-1]).T


def solve_twice(solver: OptimizerMixin, max_iter: int) -> tc.SolveResult:
    """Solve twice, as the MATLAB example, and print the result of the second solve.

    Args:
        solver (OptimizerMixin): the solver, with its parameters and initial values set.
        max_iter (int): maximum number of iterations.

    Returns:
        tc.SolveResult: the result of the second solve.
    """
    results = [solver.solve(mu0=1.0, max_iter=max_iter) for _ in range(2)]
    result = results[-1]
    print(
        f"{result.reason.name}, iterations = {result.iterations}, time = {1000 * result.time:.1f}ms"
    )
    assert result.success
    return result


def plot_solutions(
    plots: plotting.Plots,
    x_equality: np.ndarray,
    x_inequality: np.ndarray,
    x_both: np.ndarray,
) -> None:
    """The MATLAB example's figure: the entries of the solution with equality constraints, on top
    against the solution with inequality constraints, below against the solution with both.

    MATLAB's legends call the solution with equality constraints "unconstrained": the variable
    ``xustar`` it plots was overwritten by that solution.

    Args:
        plots (plotting.Plots): where the figure goes.
        x_equality (np.ndarray): the solution with ``C x == d``, shape (n,).
        x_inequality (np.ndarray): the solution with ``-0.02 <= x <= 0.02``, shape (n,).
        x_both (np.ndarray): the solution with both constraints, shape (n,).
    """
    figure, axes = plots.subplots(2, 1, figsize=(9, 8), sharex=True)
    index = np.arange(1, len(x_equality) + 1)  # MATLAB's 1-based indices
    for axis, x_constrained, label in (
        (axes[0], x_inequality, "constrained inequality"),
        (axes[1], x_both, "constrained equality & inequality"),
    ):
        axis.plot(index, x_equality, ".", label="constrained equality")
        axis.plot(index, x_constrained, ".", label=label)
        axis.legend()
    axes[1].set_xlabel("entry of x")
    plots.save(figure, "solutions")


def main() -> None:
    parser = argparse.ArgumentParser(description="least squares with linear constraints")
    plotting.add_arguments(parser)
    arguments = parser.parse_args()
    plots = plotting.Plots("slseq", arguments.plot, arguments.show)
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)
    N = 10000
    n = 800
    m = 40
    print(f"N = {N}, n = {n}, m = {m}")

    # construction of the objective function
    A = tc.variable("A", N, n)
    b = tc.variable("b", N)
    C = tc.variable("C", m, n)
    d = tc.variable("d", m)
    x = tc.variable("x", n)
    eq = C @ x - d
    y = A @ x - b
    J = tc.sum_squares(y)

    stream = np.random.RandomState(5489)  # MATLAB's RandStream('mt19937ar','Seed',0)
    this_A = matlab_rand(stream, N, n)  # shape: (N, n)
    this_b = matlab_rand(stream, N)  # shape: (N,)
    this_C = matlab_rand(stream, m, n)  # shape: (m, n)
    this_d = matlab_rand(stream, m)  # shape: (m,)
    x0 = 0.01 * matlab_rand(stream, n)  # shape: (n,)

    scale = np.linalg.norm(this_b)
    this_b = this_b / scale
    this_A = this_A / scale
    scale = np.linalg.norm(this_d)
    this_d = this_d / scale
    this_C = this_C / scale
    data = {"A": this_A, "b": this_b, "C": this_C, "d": this_d}

    def cost(z: np.ndarray) -> float:
        return float(np.linalg.norm(this_A @ z - this_b) ** 2)

    # unconstrained minimization with numpy (MATLAB's mldivide)
    print("Unconstrained minimization using numpy.linalg.lstsq (mldivide)")
    start = time.perf_counter()
    xm, *_ = np.linalg.lstsq(this_A, this_b, rcond=None)
    print(f"Elapsed time = {1000 * (time.perf_counter() - start):.3f}ms")
    print(f"\tcost = {cost(xm):g}")

    # unconstrained minimization
    print("\nUnconstrained minimization")
    Solver = tc.optimize(
        objective=J,
        variables=[x],
        parameters=[A, b],
        outputs={"J": J, "x": x},
        options=OPTIONS,
        backend=BACKEND,
        classname="tmp_minslsu",
    )
    solver = Solver()
    solver.set(A=this_A, b=this_b, x=x0)
    solve_twice(solver, max_iter=100)
    outputs = solver.get_outputs()
    xu_star = outputs["x"]
    print(f"cost = {outputs['J']:g}")
    np.testing.assert_allclose(xu_star, xm, atol=1e-6)

    # minimization with linear equality constraints
    print("\nMinimization with linear equality constraints")
    Solver = tc.optimize(
        objective=J,
        variables=[x],
        constraints=[eq == 0],
        parameters=[A, b, C, d],
        outputs={"J": J, "x": x},
        options=OPTIONS,
        backend=BACKEND,
        classname="tmp_minslsceq",
    )
    solver = Solver()
    solver.set(**data, x=x0)
    solve_twice(solver, max_iter=100)
    outputs = solver.get_outputs()
    xu_star = outputs["x"]
    print(f"cost = {outputs['J']:g}")
    # closed form: KKT system of min |A x - b|^2 subject to C x = d
    kkt = np.block([[2 * this_A.T @ this_A, this_C.T], [this_C, np.zeros((m, m))]])
    reference = np.linalg.solve(kkt, np.concatenate([2 * this_A.T @ this_b, this_d]))[:n]
    np.testing.assert_allclose(xu_star, reference, atol=1e-6)

    # minimization with inequality constraints
    print("\nConstrained minimization with inequality constraints")
    Solver = tc.optimize(
        objective=J,
        variables=[x],
        constraints=[x >= -0.02, x <= 0.02],
        parameters=[A, b, C, d],
        outputs={"J": J, "x": x},
        options=OPTIONS,
        backend=BACKEND,
        classname="tmp_minslscin",
    )
    solver = Solver()
    solver.set(**data, x=x0)
    solve_twice(solver, max_iter=100)
    outputs = solver.get_outputs()
    xc_star = outputs["x"]
    x_inequality_star = xc_star
    print(f"cost = {outputs['J']:g}")
    print(f"min(x) = {xc_star.min():.4f}")
    print(f"max(x) = {xc_star.max():.4f}")
    print(f"|C x - d| = {np.linalg.norm(this_C @ xc_star - this_d):.4f}")
    reference = scipy.optimize.lsq_linear(this_A, this_b, bounds=(-0.02, 0.02), tol=1e-12)
    print(f"SciPy's lsq_linear: cost = {cost(reference.x):g}")
    assert abs(outputs["J"] - cost(reference.x)) < 1e-4

    # minimization with equality and inequality constraints
    print("\nConstrained minimization with equality & inequality constraints")
    Solver = tc.optimize(
        objective=J,
        variables=[x],
        constraints=[eq == 0, x >= -0.02, x <= 0.02],
        parameters=[A, b, C, d],
        outputs={"J": J, "x": x},
        options=OPTIONS,
        backend=BACKEND,
        classname="tmp_minslsceqin",
    )
    solver = Solver()
    solver.set(**data, x=x0)
    solve_twice(solver, max_iter=30)
    outputs = solver.get_outputs()
    xc_star = outputs["x"]
    print(f"cost = {outputs['J']:g}")
    print(f"min(x) = {xc_star.min():.4f}")
    print(f"max(x) = {xc_star.max():.4f}")
    print(f"|C x - d| = {np.linalg.norm(this_C @ xc_star - this_d):.4g}")
    # the same quadratic program with SciPy, from the Gram matrix
    gram = this_A.T @ this_A  # shape: (n, n)
    linear = this_A.T @ this_b  # shape: (n,)
    # SciPy's documentation allows arrays for lb and ub, but its type hints say float
    equality = scipy.optimize.LinearConstraint(
        this_C,
        this_d,  # pyright: ignore[reportArgumentType]
        this_d,  # pyright: ignore[reportArgumentType]
    )
    reference = scipy.optimize.minimize(
        lambda z: z @ gram @ z - 2 * linear @ z + this_b @ this_b,
        np.zeros(n),
        jac=lambda z: 2 * gram @ z - 2 * linear,
        hess=lambda z: 2 * gram,
        method="trust-constr",
        bounds=scipy.optimize.Bounds(-0.02, 0.02),
        constraints=[equality],
        options={"gtol": 1e-10, "xtol": 1e-12, "maxiter": 2000},
    )
    print(f"SciPy's trust-constr: cost = {reference.fun:g}")
    assert abs(outputs["J"] - reference.fun) < 1e-4

    if plots.enabled:
        plot_solutions(plots, xu_star, x_inequality_star, xc_star)
    plots.finish()


if __name__ == "__main__":
    main()
