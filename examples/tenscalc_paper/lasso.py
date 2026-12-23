"""Lasso, from Section 8 of the TensCalc paper (MATLAB script ``lasso_ex.m``).

Given ``N`` training pairs ``(x_i, y_i)`` in ``R^K x R``, solves

    minimize    sum_i (y_i - beta . x_i)^2
    w.r.t.      beta in R^K
    subject to  sum_j |beta_j| <= lambda

writing ``|beta_j|`` with the slack variables ``abs_beta >= beta`` and ``abs_beta >= -beta``,
for ``K = 20`` features. The paper times it against ``N``; each instance draws the rows ``x_i`` and
the ``y_i`` from standard normal distributions, with ``lambda = 1``, and starts from ``beta = 0``,
``abs_beta = lambda / (2 K)``.

The solver options are the MATLAB script's: no multiple of the identity added to the Hessian, the
cost not scaled. As the script, the solver takes an affine step (``affine_step=True``).

Run from the repository root with (``N`` defaults to 100)::

    uv run python examples/tenscalc_paper/lasso.py [N] [--backend c] [--repeats 1000]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

import pytenscalc as tc

FEATURES = 20  # K
LAMBDA = 1.0
OPTIONS = tc.OptimizeOptions(
    affine_step=True,
    weight_correction=False,  # as TensCalc
    regularization="none",
    scale_cost=0.0,
    verbose_level=0,
)


def build(
    N: int,
    backend: str = "c",
    folder: str | Path | None = None,
    options: tc.OptimizeOptions = OPTIONS,
    classname: str | None = None,
) -> type:
    """Generate the solver for ``N`` training pairs.

    Args:
        N (int): number of training pairs.
        backend (str): the code generator.
        folder (str | Path | None): folder of the generated code (``None``: pytenscalc's cache).
        options (tc.OptimizeOptions): the solver's options.
        classname (str | None): name of the class (default ``lasso_<N>``).

    Returns:
        type: the solver class; parameters ``X`` (N x K), ``y`` (N), ``lambda``; variables
        ``beta`` and ``abs_beta`` (K); outputs ``J``, ``beta`` and ``abs_beta``.
    """
    K = FEATURES
    # parameters
    X = tc.variable("X", N, K)
    y = tc.variable("y", N)
    lambda_ = tc.variable("lambda")
    # optimization variables
    beta = tc.variable("beta", K)
    abs_beta = tc.variable("abs_beta", K)
    # criteria
    J = tc.sum_squares(y - X @ beta)
    # constraints
    constraints = [beta >= -abs_beta, beta <= abs_beta, tc.sum(abs_beta) <= lambda_]
    return tc.optimize(
        objective=J,
        variables=[beta, abs_beta],
        constraints=constraints,
        parameters=[X, y, lambda_],
        outputs={"J": J, "beta": beta, "abs_beta": abs_beta},
        options=options,
        backend=backend,
        classname=classname or f"lasso_{N}",
        folder=folder,
    )


def set_fixed(solver: Any) -> None:
    """Set the parameters that are the same for every instance.

    Args:
        solver (Any): an instance of the solver class.
    """
    solver.set_lambda(LAMBDA)


def set_instance(solver: Any, rng: np.random.Generator, N: int) -> dict[str, np.ndarray]:
    """Set the data and the initial values of a random instance.

    Args:
        solver (Any): an instance of the solver class.
        rng (np.random.Generator): the random generator.
        N (int): number of training pairs.

    Returns:
        dict[str, np.ndarray]: the data, ``X`` and ``y``.
    """
    K = FEATURES
    X = rng.standard_normal((N, K))  # shape: (N, K)
    y = rng.standard_normal(N)  # shape: (N,)
    solver.set_X(X)
    solver.set_y(y)
    solver.set_beta(np.zeros(K))
    solver.set_abs_beta(LAMBDA / 2 / K * np.ones(K))
    return {"X": X, "y": y}


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import common

    common.run_example(sys.modules[__name__], "Lasso of the TensCalc paper")


if __name__ == "__main__":
    main()
