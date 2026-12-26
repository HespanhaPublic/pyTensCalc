"""Soft-margin SVM classifier, from Section 8 of the TensCalc paper.

The data are ``N`` training pairs ``(x_i, y_i)``, with ``K = 20`` features ``x_i`` and a label
``y_i`` that is -1 or +1. The classifier ``sign(beta . x + b)`` minimizes the violations ``zeta``
of the margin, plus a penalty on its weights::

    minimize    (1/N) sum_i zeta_i + weight |beta|^2
    w.r.t.      beta in R^K, b in R, zeta in R^N
    subject to  y_i (beta . x_i + b) >= 1 - zeta_i,  zeta_i >= 0

The paper times it against ``N``. As in its MATLAB script ``smsvm_ex.m``:

- each instance draws the ``x_i`` from standard normal distributions and the ``y_i`` as the signs
  of standard normal numbers, with ``weight = 1`` (the paper's ``lambda``);
- the solver starts from ``beta = 0``, ``b = 0``, ``zeta = 2``;
- it adds no multiple of the identity to the Hessian, and takes an affine step
  (``affine_step=True``).

Unlike that script, it keeps the default ``weight_correction=True``: with ``False``, as in TensCalc,
some solves fail at large ``N``.

Run from the repository root with (``N`` defaults to 100)::

    uv run python examples/tenscalc_paper/svm.py [N] [--backend c] [--repeats 1000]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

import pytenscalc as tc

FEATURES = 20  # K
LAMBDA = 1.0  # the weight of |beta|^2
OPTIONS = tc.OptimizeOptions(
    affine_step=True,
    regularization="none",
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
        classname (str | None): name of the class (default ``svm_<N>``).

    Returns:
        type: the solver class; parameters ``y`` (N), ``X`` (N x K), ``weight``; variables
        ``beta`` (K), ``b`` and ``zeta`` (N); outputs ``J``, ``beta``, ``b`` and ``zeta``.
    """
    K = FEATURES
    # parameters
    y = tc.variable("y", N)
    X = tc.variable("X", N, K)
    weight = tc.variable("weight", nonneg=True)
    # optimization variables
    beta = tc.variable("beta", K)
    b = tc.variable("b")
    zeta = tc.variable("zeta", N)
    # criteria
    J = tc.sum(zeta) / N + weight * tc.sum_squares(beta)
    # constraints
    constraints = [y * (X @ beta + b) >= 1 - zeta, zeta >= 0]
    return tc.optimize(
        objective=J,
        variables=[beta, b, zeta],
        constraints=constraints,
        parameters=[y, X, weight],
        outputs={"J": J, "beta": beta, "b": b, "zeta": zeta},
        options=options,
        backend=backend,
        classname=classname or f"svm_{N}",
        folder=folder,
    )


def set_fixed(solver: Any) -> None:
    """Set the parameters that are the same for every instance.

    Args:
        solver (Any): an instance of the solver class.
    """
    solver.set(weight=LAMBDA)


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
    y = np.sign(rng.standard_normal(N))  # shape: (N,)
    solver.set(X=X, y=y)
    solver.set(beta=np.zeros(K), b=0.0, zeta=2 * np.ones(N))
    return {"X": X, "y": y}


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import common

    common.run_example(sys.modules[__name__], "Soft-margin SVM of the TensCalc paper")


if __name__ == "__main__":
    main()
