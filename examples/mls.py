"""Least squares over a matrix variable, with and without bounds.

The variable is the matrix ``X``, of size ``n x k``; the data are ``A``, of size ``N x n``, and
``B``, of size ``N x k``::

    minimize  J(X) = |A X - B|_F^2 / N

where ``|.|_F^2`` is the sum of the squares of all the entries. The script solves two problems,
each twice:

1. without constraints, checked against numpy's least squares;
2. subject to ``0 <= X <= 0.05``, checked against SciPy's ``lsq_linear``, one column of ``X`` at a
   time (the problem separates by columns).

This is a port of TensCalc's ``examples/mls.m``. As there, the solvers are not compiled: they use a
Python backend (the sparse one). The data are the same as MATLAB's: ``RandomState(5489)`` is
MATLAB's ``mt19937ar`` stream with seed 0, and the matrices are filled column by column.

Run from the repository root with::

    uv run python examples/mls.py [--plot [FOLDER]] [--show]

With ``--plot``, the script also saves a figure with the entries of the unconstrained and the
constrained solutions.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import scipy.optimize

import pytenscalc as tc

EXAMPLES = Path(__file__).resolve().parent
if str(EXAMPLES) not in sys.path:  # run by runpy (benchmarks/census_patterns.py)
    sys.path.insert(0, str(EXAMPLES))
import plotting

# class2optimizeCS, whose MATLAB code keeps sparse matrices; "python" (dense) is about 50 times
# slower on the constrained problem
BACKEND = "python-sparse"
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


def build_solver(N: int, n: int, k: int, largest: float | None = None) -> type:
    """Generate the solver of one of the two problems.

    Args:
        N (int): number of rows of ``A`` and ``B``.
        n (int): number of columns of ``A``.
        k (int): number of columns of ``B``.
        largest (float | None): with a value, the problem has the constraints
            ``0 <= X <= largest``.

    Returns:
        type: the solver class; parameters ``A`` (N x n) and ``B`` (N x k); variable ``X`` (n x k);
        outputs ``J`` and ``X``.
    """
    A = tc.variable("A", N, n)
    B = tc.variable("B", N, k)
    X = tc.variable("X", n, k)
    Y = A @ X - B
    J = tc.sum_squares(Y) / N
    return tc.optimize(
        objective=J,
        variables=[X],
        constraints=[] if largest is None else [X >= 0, X <= largest],
        parameters=[A, B],
        outputs={"J": J, "X": X},
        options=OPTIONS,
        backend=BACKEND,
        classname="tmp_minmlsu" if largest is None else "tmp_minmlsc",
    )


def plot_solutions(plots: plotting.Plots, Xu_star: np.ndarray, Xc_star: np.ndarray) -> None:
    """The MATLAB example's figure: the entries of both solutions, column by column (``X(:)``).

    Args:
        plots (plotting.Plots): where the figure goes.
        Xu_star (np.ndarray): the unconstrained solution, shape (n, k).
        Xc_star (np.ndarray): the constrained solution, shape (n, k).
    """
    figure, axis = plots.subplots(figsize=(8, 5))
    index = np.arange(1, Xu_star.size + 1)  # MATLAB's 1-based indices of X(:)
    axis.plot(index, Xu_star.ravel(order="F"), ".", label="unconstrained")
    axis.plot(index, Xc_star.ravel(order="F"), ".", label="constrained")
    axis.set_xlabel("entry of X(:) (column by column)")
    axis.legend()
    plots.save(figure, "solutions")


def main() -> None:
    parser = argparse.ArgumentParser(description="least squares over a matrix variable")
    plotting.add_arguments(parser)
    arguments = parser.parse_args()
    plots = plotting.Plots("mls", arguments.plot, arguments.show)
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)
    N = 100
    n = 30
    k = 20

    stream = np.random.RandomState(5489)  # MATLAB's RandStream('mt19937ar','Seed',0)
    A = matlab_rand(stream, N, n)  # shape: (N, n)
    B = matlab_rand(stream, N, k)  # shape: (N, k)
    X0 = 0.025 + 0.02 * matlab_rand(stream, n, k)  # shape: (n, k)
    J0 = np.linalg.norm(A @ X0 - B, "fro") ** 2 / N
    print(f"Cost for initial value = {J0:g}\n")

    # unconstrained minimization
    print("\nUnconstrained minimization using optimize")
    Solver = build_solver(N, n, k)
    solver = Solver()
    solver.set(A=A, B=B, X=X0)
    results = [solver.solve(mu0=1.0, max_iter=100) for _ in range(2)]
    result = results[-1]
    outputs = solver.get_outputs()
    Ju_star, Xu_star = outputs["J"], outputs["X"]
    print(
        f"{result.reason.name}, iterations = {result.iterations}, "
        f"time = {1000 * result.time:.1f}ms, cost = {Ju_star:g}"
    )
    assert result.success
    reference, *_ = np.linalg.lstsq(A, B, rcond=None)
    np.testing.assert_allclose(Xu_star, reference, atol=1e-6)

    # constrained minimization: 0 <= X <= 0.05
    print("\nConstrained minimization using optimize")
    Solver = build_solver(N, n, k, largest=0.05)
    solver = Solver()
    solver.set(A=A, B=B, X=X0)
    results = [solver.solve(mu0=1.0, max_iter=100) for _ in range(2)]
    result = results[-1]
    outputs = solver.get_outputs()
    Jc_star, Xc_star = outputs["J"], outputs["X"]
    print(
        f"{result.reason.name}, iterations = {result.iterations}, "
        f"time = {1000 * result.time:.1f}ms, cost = {Jc_star:g}"
    )
    assert result.success
    reference = np.stack(
        [scipy.optimize.lsq_linear(A, B[:, j], bounds=(0, 0.05), tol=1e-12).x for j in range(k)],
        axis=1,
    )  # shape: (n, k)
    reference_cost = np.linalg.norm(A @ reference - B, "fro") ** 2 / N
    print(f"SciPy's lsq_linear: cost = {reference_cost:g}")
    assert abs(Jc_star - reference_cost) < 1e-5
    # the solver stops with a duality gap of about 1e-5: entries at the bounds are close to them
    np.testing.assert_allclose(Xc_star, reference, atol=2e-3)

    # MATLAB plots the entries of the unconstrained and the constrained solutions
    print("\nfirst column of X:")
    print("  i   unconstrained   constrained")
    for i in range(n):
        print(f"{i:3d}   {Xu_star[i, 0]:13.6f}   {Xc_star[i, 0]:11.6f}")

    if plots.enabled:
        plot_solutions(plots, Xu_star, Xc_star)
    plots.finish()


if __name__ == "__main__":
    main()
