"""Identification of the Hougen-Watson model, from Section 8 of the TensCalc paper.

The model has the inputs ``(a, b, c)``, the output ``y`` and the parameters ``beta_1, ...,
beta_5``::

    y = (beta_1 b - beta_5 c) / (1 + beta_2 a + beta_3 b + beta_4 c)

From ``N`` noisy measurements ``tilde abc_i`` and ``tilde y_i`` of the inputs and of the output,
the parameters are estimated by maximum likelihood::

    minimize    sum_i (tilde y_i - y_i)^2 + weight |tilde abc_i - abc_i|^2
    w.r.t.      beta in R^5, abc_i = (a_i, b_i, c_i) in R^3, y_i in R
    subject to  (1 + beta_2 a_i + beta_3 b_i + beta_4 c_i) y_i = beta_1 b_i - beta_5 c_i,
                beta_min <= beta <= beta_max

The noiseless inputs and outputs are optimization variables, and the model is an equality
constraint on them. The problem is not convex.

The paper times it against ``N``. As in its MATLAB script ``hw_model.m``:

- each instance draws the true parameters uniformly in ``[2, 3]`` and the true inputs uniformly in
  ``[1, 4]``, and adds noise uniform in ``[0, 0.01 / sqrt(weight)]`` to the inputs and in ``[0,
  0.01]`` to the output;
- ``weight = 10`` (the paper's ``lambda``), and ``beta`` is between 1 and 10;
- the solver starts from ``beta = 3``, the measured outputs and the true (noiseless) inputs;
- it adds no multiple of the identity to the Hessian, and takes no affine step.

Run from the repository root with (``N`` defaults to 100)::

    uv run python examples/tenscalc_paper/hougen_watson.py [N] [--backend c] [--repeats 1000]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

import pytenscalc as tc

LAMBDA = 10.0  # the weight of the errors of the inputs
BETA_BOUNDS = np.array([[1.0, 10.0]] * 5)  # shape: (5, 2), columns beta_min and beta_max
NOISE = 0.01
OPTIONS = tc.OptimizeOptions(
    regularization="none",
    verbose_level=0,
)


def model_output(abc: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """The Hougen-Watson model's output.

    Args:
        abc (np.ndarray): the inputs ``(a, b, c)``, one row per measurement; shape: (N, 3).
        beta (np.ndarray): the parameters; shape: (5,).

    Returns:
        np.ndarray: the outputs; shape: (N,).
    """
    a, b, c = abc.T
    return (b * beta[0] - c * beta[4]) / (1 + a * beta[1] + b * beta[2] + c * beta[3])


def build(
    N: int,
    backend: str = "c",
    folder: str | Path | None = None,
    options: tc.OptimizeOptions = OPTIONS,
    classname: str | None = None,
) -> type:
    """Generate the solver for ``N`` measurements.

    Args:
        N (int): number of input-output measurements.
        backend (str): the code generator.
        folder (str | Path | None): folder of the generated code (``None``: pytenscalc's cache).
        options (tc.OptimizeOptions): the solver's options.
        classname (str | None): name of the class (default ``hougen_watson_<N>``).

    Returns:
        type: the solver class; parameters ``tilde_abc`` (N x 3), ``tilde_y`` (N), ``weight`` and
        ``beta_bounds`` (5 x 2); variables ``abc`` (N x 3), ``y`` (N) and ``beta`` (5); outputs
        ``J``, ``beta``, ``abc`` and ``y``.
    """
    # parameters (measured inputs and outputs)
    tilde_abc = tc.variable("tilde_abc", N, 3)
    tilde_y = tc.variable("tilde_y", N)
    weight = tc.variable("weight")
    beta_bounds = tc.variable("beta_bounds", 5, 2)
    # optimization variables (noiseless inputs and outputs, model parameters)
    abc = tc.variable("abc", N, 3)
    y = tc.variable("y", N)
    beta = tc.variable("beta", 5)
    # criteria (log-likelihood)
    J = tc.sum_squares(tilde_y - y) + weight * tc.sum_squares(tilde_abc - abc)
    # constraints
    a, b, c = abc[:, 0], abc[:, 1], abc[:, 2]
    constraints = [
        (1 + a * beta[1] + b * beta[2] + c * beta[3]) * y == b * beta[0] - c * beta[4],
        beta >= beta_bounds[:, 0],
        beta <= beta_bounds[:, 1],
    ]
    return tc.optimize(
        objective=J,
        variables=[abc, y, beta],
        constraints=constraints,
        parameters=[tilde_abc, tilde_y, weight, beta_bounds],
        outputs={"J": J, "beta": beta, "abc": abc, "y": y},
        options=options,
        backend=backend,
        classname=classname or f"hougen_watson_{N}",
        folder=folder,
    )


def set_fixed(solver: Any) -> None:
    """Set the parameters that are the same for every instance.

    Args:
        solver (Any): an instance of the solver class.
    """
    solver.set(weight=LAMBDA, beta_bounds=BETA_BOUNDS)


def set_instance(solver: Any, rng: np.random.Generator, N: int) -> dict[str, np.ndarray]:
    """Set the data and the initial values of a random instance.

    Args:
        solver (Any): an instance of the solver class.
        rng (np.random.Generator): the random generator.
        N (int): number of measurements.

    Returns:
        dict[str, np.ndarray]: the true parameters ``beta`` and inputs ``abc``, and the
        measurements ``tilde_abc`` and ``tilde_y``.
    """
    beta = 2 + rng.random(5)  # shape: (5,)
    abc = 1 + 3 * rng.random((N, 3))  # shape: (N, 3)
    y = model_output(abc, beta)  # shape: (N,)
    tilde_abc = abc + NOISE / np.sqrt(LAMBDA) * rng.random((N, 3))  # shape: (N, 3)
    tilde_y = y + NOISE * rng.random(N)  # shape: (N,)
    solver.set(tilde_abc=tilde_abc, tilde_y=tilde_y)
    solver.set(beta=3 * np.ones(5), abc=abc, y=tilde_y)
    return {"beta": beta, "abc": abc, "tilde_abc": tilde_abc, "tilde_y": tilde_y}


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import common

    common.run_example(sys.modules[__name__], "Hougen-Watson identification of the TensCalc paper")


if __name__ == "__main__":
    main()
