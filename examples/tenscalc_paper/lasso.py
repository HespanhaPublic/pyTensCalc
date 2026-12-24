"""Lasso regression, from Section 8 of the TensCalc paper.

The data are ``N`` training pairs ``(x_i, y_i)``, with ``K = 20`` features ``x_i``. The
coefficients ``beta`` minimize the squared errors, with a bound on the sum of their absolute
values::

    minimize    sum_i (y_i - beta . x_i)^2
    w.r.t.      beta in R^K
    subject to  sum_j |beta_j| <= bound

The absolute values are written with the slack variables ``abs_beta``::

    sum_j abs_beta_j <= bound,    abs_beta >= beta,    abs_beta >= -beta

The paper times it against ``N``. As in its MATLAB script ``lasso_ex.m``:

- each instance draws the ``x_i`` and the ``y_i`` from standard normal distributions, with ``bound
  = 1`` (the paper's ``lambda``);
- the solver starts from ``beta = 0``, ``abs_beta = bound / (2 K)``;
- it adds no multiple of the identity to the Hessian, does not scale the cost, and takes an affine
  step (``affine_step=True``).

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
LAMBDA = 1.0  # the bound on the sum of the absolute values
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
        type: the solver class; parameters ``X`` (N x K), ``y`` (N), ``bound``; variables
        ``beta`` and ``abs_beta`` (K); outputs ``J``, ``beta`` and ``abs_beta``.
    """
    K = FEATURES
    # parameters
    X = tc.variable("X", N, K)
    y = tc.variable("y", N)
    bound = tc.variable("bound")
    # optimization variables
    beta = tc.variable("beta", K)
    abs_beta = tc.variable("abs_beta", K)
    # criteria
    J = tc.sum_squares(y - X @ beta)
    # constraints
    constraints = [beta >= -abs_beta, beta <= abs_beta, tc.sum(abs_beta) <= bound]
    return tc.optimize(
        objective=J,
        variables=[beta, abs_beta],
        constraints=constraints,
        parameters=[X, y, bound],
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
    solver.set(bound=LAMBDA)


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
    solver.set(X=X, y=y)
    solver.set(beta=np.zeros(K), abs_beta=LAMBDA / 2 / K * np.ones(K))
    return {"X": X, "y": y}


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import common

    common.run_example(sys.modules[__name__], "Lasso of the TensCalc paper")


if __name__ == "__main__":
    main()
