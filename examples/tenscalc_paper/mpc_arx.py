"""MPC for a linear system with constraints, from Section 8 of the TensCalc paper (MATLAB script
``mpc_T.m``).

Controls a system given by the ARX model of order ``n = 5``

    y(k+1) = alpha_0 y(k) + ... + alpha_{n-1} y(k-n+1) + beta_0 u(k) + ... + beta_{n-1} u(k-n+1)

Given the past outputs ``y(k-n+1), ..., y(k)`` and inputs ``u(k-n+1), ..., u(k-1)``, it computes the
inputs ``u(k), ..., u(k+T-1)`` that solve

    minimize    sum_{l=k}^{k+T-1} y(l+1)^2 + lambda_u u(l)^2
    subject to  |u(l)| <= u_max

with the future outputs ``y(k+1), ..., y(k+T)`` as optimization variables, tied to the inputs by
the model as equality constraints, which keeps the Newton matrix sparse (Section 5.1 of the paper).

The paper times it against the horizon ``N = T``. As in the MATLAB script, ``lambda_u = 0.1`` (the
paper's formula has no weight), ``u_max = 1``; each instance draws a stable model (the poles and
zeros uniform in ``[0, 0.5]``) and standard normal past inputs and outputs, and starts from
``u = 0`` and the outputs that the model gives for those inputs.

The solver options are the MATLAB script's: ``1e-7`` times the identity added to the Hessian and
to the equality block, not adjusted. As the script, the solver takes an affine step (``affine_step=True``).

Run from the repository root with (``N`` defaults to 100)::

    uv run python examples/tenscalc_paper/mpc_arx.py [N] [--backend c] [--repeats 1000]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

import pytenscalc as tc

ORDER = 5  # n
LAMBDA_U = 0.1
U_MAX = 1.0
INITIAL_REGULARIZATION = (1e-7, 1e-7)
OPTIONS = tc.OptimizeOptions(
    affine_step=True,
    weight_correction=False,  # as TensCalc
    regularization="fixed",
    verbose_level=0,
)


def arx_outputs(
    alpha: np.ndarray,
    beta: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    count: int,
    d: np.ndarray | None = None,
) -> np.ndarray:
    """Extend the outputs of an ARX model by ``count`` samples.

    Args:
        alpha (np.ndarray): coefficients of the past outputs, newest first; shape: (n,).
        beta (np.ndarray): coefficients of the past inputs, newest first; shape: (n,).
        y (np.ndarray): the first outputs, oldest first; shape: (at least n,).
        u (np.ndarray): the inputs, aligned so that ``y[j]`` follows from ``u[j - 1]``, ...;
            shape: (at least len(y) - 1 + count,).
        count (int): number of outputs to add.
        d (np.ndarray | None): disturbances added to each new output (default 0);
            shape: (count,).

    Returns:
        np.ndarray: ``y`` followed by the new outputs; shape: (len(y) + count,).
    """
    n = len(alpha)
    y = list(y)
    for i in range(count):
        j = len(y)  # index of the new output
        value = alpha @ np.array(y[j - n : j][::-1]) + beta @ u[j - n : j][::-1]
        y.append(value + (0.0 if d is None else d[i]))
    return np.array(y)


def random_model(rng: np.random.Generator, n: int = ORDER) -> tuple[np.ndarray, np.ndarray]:
    """A random stable ARX model, as the MATLAB scripts draw it (poles and zeros in ``[0, 0.5]``).

    Args:
        rng (np.random.Generator): the random generator.
        n (int): order of the model.

    Returns:
        tuple[np.ndarray, np.ndarray]: ``alpha`` and ``beta``; shapes: (n,) and (n,).
    """
    alpha = -np.poly(0.5 * rng.random(n))[1:]  # shape: (n,)
    beta = np.poly(0.5 * rng.random(n - 1))  # shape: (n,)
    return alpha, beta


def arx_constraint(y: Any, u: Any, alpha: Any, beta: Any, count: int, n: int) -> Any:
    """The outputs ``y[n:]`` that the ARX model gives (a symbolic expression).

    Args:
        y (Any): all outputs, oldest first; shape: (n + count,).
        u (Any): the inputs aligned with ``y`` as in :func:`arx_outputs`; shape: (n - 1 + count,).
        alpha (Any): coefficients of the past outputs; shape: (n,).
        beta (Any): coefficients of the past inputs; shape: (n,).
        count (int): number of outputs given by the model.
        n (int): order of the model.

    Returns:
        Any: ``sum_i alpha_i y[n-1-i : n-1-i+count] + beta_i u[n-1-i : n-1-i+count]``;
        shape: (count,).
    """
    terms = [
        y[n - 1 - i : n - 1 - i + count] * alpha[i] + u[n - 1 - i : n - 1 - i + count] * beta[i]
        for i in range(n)
    ]
    total = terms[0]
    for term in terms[1:]:
        total = total + term
    return total


def build(
    N: int,
    backend: str = "c",
    folder: str | Path | None = None,
    options: tc.OptimizeOptions = OPTIONS,
    classname: str | None = None,
) -> type:
    """Generate the solver for the horizon ``T = N``.

    Args:
        N (int): the horizon ``T``.
        backend (str): the code generator.
        folder (str | Path | None): folder of the generated code (``None``: pytenscalc's cache).
        options (tc.OptimizeOptions): the solver's options.
        classname (str | None): name of the class (default ``mpc_arx_<N>``).

    Returns:
        type: the solver class; parameters ``u_past`` (n - 1), ``y0`` (n), ``lambda_u``,
        ``alpha`` (n), ``beta`` (n), ``umax``; variables ``u_future`` and ``y1`` (T); outputs
        ``J``, ``u_future`` and ``y1``.
    """
    n, T = ORDER, N
    # parameters
    u_past = tc.variable("u_past", n - 1)  # u(k-n+1) ... u(k-1)
    y0 = tc.variable("y0", n)  # y(k-n+1) ... y(k)
    lambda_u = tc.variable("lambda_u", nonneg=True)
    alpha = tc.variable("alpha", n)
    beta = tc.variable("beta", n)
    umax = tc.variable("umax")
    # optimization variables
    u_future = tc.variable("u_future", T)  # u(k) ... u(k+T-1)
    y1 = tc.variable("y1", T)  # y(k+1) ... y(k+T)
    y = tc.concatenate([y0, y1])  # y(k-n+1) ... y(k+T)
    u = tc.concatenate([u_past, u_future])  # u(k-n+1) ... u(k+T-1)
    # criteria
    J = tc.sum_squares(y1) + lambda_u * tc.sum_squares(u_future)
    # constraints
    constraints = [
        -umax <= u_future,
        u_future <= umax,
        y1 == arx_constraint(y, u, alpha, beta, T, n),
    ]
    return tc.optimize(
        objective=J,
        variables=[u_future, y1],
        constraints=constraints,
        parameters=[lambda_u, umax, alpha, beta, y0, u_past],
        outputs={"J": J, "u_future": u_future, "y1": y1},
        options=options,
        backend=backend,
        classname=classname or f"mpc_arx_{N}",
        folder=folder,
    )


def set_fixed(solver: Any) -> None:
    """Set the parameters that are the same for every instance.

    Args:
        solver (Any): an instance of the solver class.
    """
    solver.set_lambda_u(LAMBDA_U)
    solver.set_umax(U_MAX)


def set_instance(solver: Any, rng: np.random.Generator, N: int) -> dict[str, np.ndarray]:
    """Set the data and the initial values of a random instance.

    Args:
        solver (Any): an instance of the solver class.
        rng (np.random.Generator): the random generator.
        N (int): the horizon ``T``.

    Returns:
        dict[str, np.ndarray]: the model ``alpha`` and ``beta``, and the past ``u_past`` and
        ``y0``.
    """
    n, T = ORDER, N
    alpha, beta = random_model(rng, n)
    u_past = rng.standard_normal(n - 1)  # shape: (n - 1,)
    y0 = rng.standard_normal(n)  # shape: (n,)
    solver.set_alpha(alpha)
    solver.set_beta(beta)
    solver.set_u_past(u_past)
    solver.set_y0(y0)
    # initial values: u = 0 and the outputs of the model
    u_future0 = np.zeros(T)
    y = arx_outputs(alpha, beta, y0, np.concatenate([u_past, u_future0]), T)  # shape: (n + T,)
    solver.set_u_future(u_future0)
    solver.set_y1(y[n:])
    return {"alpha": alpha, "beta": beta, "u_past": u_past, "y0": y0}


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import common

    common.run_example(sys.modules[__name__], "MPC of an ARX model, from the TensCalc paper")


if __name__ == "__main__":
    main()
