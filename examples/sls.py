"""Four ways to solve a least-squares problem.

The variable is the vector ``x``, with ``n`` entries; the data are ``A``, of size ``N x n``, and
``b``::

    minimize  J(x) = |A x - b|^2 / N

The script solves it

1. without constraints, with numpy's least squares;
2. without constraints, with a pytenscalc solver;
3. without constraints, with a slack variable: minimize ``v`` subject to ``v >= J(x)``;
4. subject to ``0 <= x <= 0.05``, with a pytenscalc solver, checked against SciPy's ``lsq_linear``.

Each solver is called twice (the second call is faster). They are generated in C, in a temporary
folder, and compiled with ``-O0``.

This is a port of TensCalc's ``examples/sls.m``, which uses MATLAB's ``mldivide`` and ``quadprog``
in place of numpy and SciPy. The data are the same as MATLAB's: ``RandomState(5489)`` is MATLAB's
``mt19937ar`` stream with seed 0, and the matrices are filled column by column.

Run from the repository root with::

    uv run python examples/sls.py [--plot [FOLDER]] [--show]

With ``--plot``, the script also saves a figure with the entries of the unconstrained (with the
slack variable) and the constrained solutions.
"""

from __future__ import annotations

import argparse
import io
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy.optimize

import pytenscalc as tc

EXAMPLES = Path(__file__).resolve().parent
if str(EXAMPLES) not in sys.path:  # run by runpy (benchmarks/census_patterns.py)
    sys.path.insert(0, str(EXAMPLES))
import plotting

BACKEND = "c"  # cmex2optimizeCS; "python" or "python-sparse" for class2optimizeCS
# compilerOptimization='-O0': no computation is compiled with -O1
OPTIONS = tc.OptimizeOptions(verbose_level=3, c_max_operands_for_o1=0)


def matlab_rand(stream: np.random.RandomState, *shape: int) -> np.ndarray:
    """Uniform random numbers in the order of MATLAB's ``rand(shape)`` (column by column).

    Args:
        stream (np.random.RandomState): the Mersenne-Twister stream.
        *shape (int): the shape of the array.

    Returns:
        np.ndarray: the array, of the given shape.
    """
    return stream.random_sample(shape[::-1]).T


def build_solver(N: int, n: int, folder: str, problem: str) -> type:
    """Generate the solver of one of the three problems.

    Args:
        N (int): number of rows of ``A``.
        n (int): number of columns of ``A``.
        folder (str): folder of the generated code.
        problem (str): ``"unconstrained"``, ``"slack"`` (minimize ``v`` subject to ``v >= J(x)``)
            or ``"constrained"`` (to ``0 <= x <= 0.05``).

    Returns:
        type: the solver class; parameters ``A`` (N x n) and ``b`` (N); variables ``x`` (n) and,
        with a slack variable, ``v``; outputs ``J`` and ``x``.
    """
    A = tc.variable("A", N, n)
    b = tc.variable("b", N)
    x = tc.variable("x", n)
    v = tc.variable("v")
    y = A @ x - b
    J = tc.sum_squares(y) / N
    # the objective, the variables, the constraints and the name of the class
    objective, variables, constraints, classname = {
        "unconstrained": (J, [x], [], "tmp_minslsu"),
        "slack": (v, [x, v], [v >= J], "tmp_minslsus1"),
        "constrained": (J, [x], [x >= 0, x <= 0.05], "tmp_minslsc2"),
    }[problem]
    start = time.perf_counter()
    Solver = tc.optimize(
        objective=objective,
        variables=variables,
        constraints=constraints,
        parameters=[A, b],
        outputs={"J": J, "x": x},
        options=OPTIONS,
        backend=BACKEND,
        classname=classname,
        folder=folder,
    )
    print(f"done generating the solver ({time.perf_counter() - start:.3f} sec)")
    return Solver


def plot_solutions(plots: plotting.Plots, xu_star: np.ndarray, xc_star: np.ndarray) -> None:
    """The MATLAB example's figure: the entries of both solutions.

    Args:
        plots (plotting.Plots): where the figure goes.
        xu_star (np.ndarray): the unconstrained solution, shape (n,).
        xc_star (np.ndarray): the constrained solution, shape (n,).
    """
    figure, axis = plots.subplots(figsize=(8, 5))
    index = np.arange(1, len(xu_star) + 1)  # MATLAB's 1-based indices
    axis.plot(index, xu_star, ".", label="unconstrained")
    axis.plot(index, xc_star, ".", label="constrained")
    axis.set_xlabel("entry of x")
    axis.legend()
    plots.save(figure, "solutions")


def main() -> None:
    parser = argparse.ArgumentParser(description="many ways to solve a least-squares problem")
    plotting.add_arguments(parser)
    arguments = parser.parse_args()
    plots = plotting.Plots("sls", arguments.plot, arguments.show)
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)  # keep the order with the solver's C output
    N = 10000 // 25
    n = 800 // 25
    print(f"N = {N}, n = {n}")
    folder = tempfile.mkdtemp(prefix="pytenscalc_sls_")

    stream = np.random.RandomState(5489)  # MATLAB's RandStream('mt19937ar','Seed',0)
    A = matlab_rand(stream, N, n)  # shape: (N, n)
    b = matlab_rand(stream, N)  # shape: (N,)
    x0 = 0.02 * matlab_rand(stream, n)  # shape: (n,)
    J0 = np.linalg.norm(A @ x0 - b) ** 2 / N
    print(f"Cost for initial value = {J0:g}\n")

    # unconstrained minimization with numpy (MATLAB's mldivide)
    print("Unconstrained minimization using numpy.linalg.lstsq (mldivide)")
    start = time.perf_counter()
    xm, *_ = np.linalg.lstsq(A, b, rcond=None)
    print(f"Elapsed time = {1000 * (time.perf_counter() - start):.3f}ms")
    least_squares_cost = np.linalg.norm(A @ xm - b) ** 2 / N
    print(f"\tcost = {least_squares_cost:g}")

    # unconstrained minimization
    print("\nUnconstrained minimization")
    Solver = build_solver(N, n, folder, "unconstrained")
    solver = Solver()
    solver.set(A=A, b=b, x=x0)
    results = [solver.solve(mu0=1.0, max_iter=30) for _ in range(2)]
    result = results[-1]
    outputs = solver.get_outputs()
    Ju_star, xu_star = outputs["J"], outputs["x"]
    print(f"{result.reason.name}, iterations = {result.iterations}, cost = {Ju_star:g}")
    assert result.success
    np.testing.assert_allclose(xu_star, xm, atol=1e-6)

    # unconstrained minimization with a slack variable
    print("\nUnconstrained minimization using a slack variable")
    v0 = J0 + 1
    Solver = build_solver(N, n, folder, "slack")
    solver = Solver()
    solver.set(A=A, b=b, x=x0, v=v0)
    results = [solver.solve(mu0=1.0, max_iter=30) for _ in range(2)]
    result = results[-1]
    outputs = solver.get_outputs()
    Ju_star, xu_star = outputs["J"], outputs["x"]
    print(f"{result.reason.name}, iterations = {result.iterations}, J = {Ju_star:g}")
    assert result.success
    assert abs(Ju_star - least_squares_cost) < 1e-4

    # constrained minimization: 0 <= x <= 0.05
    print("\nConstrained minimization without a slack variable")
    Solver = build_solver(N, n, folder, "constrained")
    solver = Solver()
    solver.set(A=A, b=b, x=x0)
    results = [solver.solve(mu0=1.0, max_iter=30) for _ in range(2)]
    result = results[-1]
    outputs = solver.get_outputs()
    Jc_star, xc_star = outputs["J"], outputs["x"]
    print(f"{result.reason.name}, iterations = {result.iterations}, cost = {Jc_star:g}")
    assert result.success

    # constrained minimization with SciPy (in place of MATLAB's quadprog)
    print("\nConstrained minimization using scipy.optimize.lsq_linear (quadprog)")
    start = time.perf_counter()
    reference = scipy.optimize.lsq_linear(A, b, bounds=(0, 0.05), tol=1e-12)
    reference_cost = np.linalg.norm(A @ reference.x - b) ** 2 / N
    print(
        f"Elapsed time = {1000 * (time.perf_counter() - start):5.2f}ms "
        f"(status={reference.status}, f-val = {reference_cost:.6f})"
    )
    # the interior-point solver stops with a duality gap of about 1e-5, so the entries at the
    # bounds are only within about 1e-3 of them
    assert abs(Jc_star - reference_cost) < 1e-5
    np.testing.assert_allclose(xc_star, reference.x, atol=2e-3)

    # MATLAB plots the unconstrained and the constrained solutions
    print("\n  i   unconstrained   constrained")
    for i, (unconstrained, constrained) in enumerate(zip(xu_star, xc_star)):
        print(f"{i:3d}   {unconstrained:13.6f}   {constrained:11.6f}")

    if plots.enabled:
        plot_solutions(plots, xu_star, xc_star)
    plots.finish()


if __name__ == "__main__":
    main()
