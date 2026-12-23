"""Min-max MPC-MHE for a linear system with constraints, from Section 8 of the TensCalc paper
(MATLAB script ``mpc_mhe_TL.m``).

Controls a system given by the ARX model of order ``n = 5``, with an unmeasured disturbance ``d``,

    y(k+1) = alpha_0 y(k) + ... + alpha_{n-1} y(k-n+1)
             + beta_0 u(k) + ... + beta_{n-1} u(k-n+1) + d(k)

from ``L`` past noisy measurements ``tilde y(k-L+1), ..., tilde y(k)`` and the past inputs
``u(k-L+1), ..., u(k-1)``. The inputs ``u(k), ..., u(k+T-1)`` minimize, and the initial outputs
``y(k-L+1), ..., y(k-L+n)`` and the disturbances ``d(k-L+n), ..., d(k+T-1)`` maximize,

    sum_{l=k}^{k+T-1} y(l+1)^2 + lambda_u u(l)^2
      - lambda_n sum_{l=k-L+1}^{k} (y(l) - tilde y(l))^2 - lambda_d sum_l d(l)^2

subject to ``|u| <= u_max``, ``|d| <= d_max`` and ``|y(l) - tilde y(l)| <= n_max``. The other
outputs are latent variables, tied to the inputs and disturbances by the model as equality
constraints, which keeps the Newton matrix sparse. As in the paper, the saddle point is computed
with the equilibrium solver (``cmex2equilibriumLatentCS``), for the costs ``J`` and ``-J``.

The paper times it against ``N = T = L``. As in the MATLAB script, ``lambda_u = 0.001``,
``lambda_n = lambda_d = 1000`` (the paper's formula has no ``lambda_u``), the bounds are 1; each
instance draws a stable model (:func:`mpc_arx.random_model`), standard normal past inputs and
initial outputs, past disturbances and measurement noise of standard deviation 0.01, and starts
from ``u = 0``, ``d = 0`` and the outputs that the model gives from the first ``n`` measurements.

The solver options are the MATLAB script's: no multiple of the identity added to the Hessian.
As the script, the solver takes an affine step (``affine_step=True``) and factors the Newton
matrix with LU. On ``c``, the LU's pivot order comes from a typical instance
(:func:`typical_instance`, the default of :func:`build`): with its order fixed from random values,
the default of :func:`tc.equilibrium` without a typical instance, the entries of its factors grow
by about 1e21 at ``N = 158``, and the solves fail (18 of 100 at ``N = 158``, all at ``N = 1000``).
The game is zero-sum, so :func:`tc.equilibrium` warns that :func:`tc.minmax` would solve it
faster: :mod:`mpcmhe_arx_minmax` does, with the latent outputs among the maximizer's variables
(time per Newton step on ``c``: 87, 270 and 992 us at ``N = 158``, 398 and 1000, against 140, 607
and 2,041 for LU with a typical instance; 1,664 at ``N = 158`` for LDL on the normal equations,
``factorization="normal_equations"``).

Run from the repository root with (``N`` defaults to 100)::

    uv run python examples/tenscalc_paper/mpcmhe_arx.py [N] [--backend c] [--repeats 1000]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Collector
from mpc_arx import arx_constraint, arx_outputs, random_model

import pytenscalc as tc

ORDER = 5  # n
LAMBDA_U = 0.001
LAMBDA_N = 1000.0
LAMBDA_D = 1000.0
U_MAX = 1.0
D_MAX = 1.0
N_MAX = 1.0
NOISE_D = 0.01
NOISE_N = 0.01
OPTIONS = tc.EquilibriumOptions(
    affine_step=True,
    regularization="none",
    verbose_level=0,
)


def build(
    N: int,
    backend: str = "c",
    folder: str | Path | None = None,
    options: tc.EquilibriumOptions = OPTIONS,
    classname: str | None = None,
    typical: dict[str, np.ndarray] | None = None,
) -> type:
    """Generate the solver for the horizons ``T = L = N``.

    Args:
        N (int): the horizons ``T`` and ``L``.
        backend (str): the code generator.
        folder (str | Path | None): folder of the generated code (``None``: pytenscalc's cache).
        options (tc.EquilibriumOptions): the solver's options.
        classname (str | None): name of the class (default ``mpcmhe_arx_<N>``).
        typical (dict[str, np.ndarray] | None): a typical instance, for the pivot order of the
            LU on the backend ``c`` (``typical_instance`` of :func:`tc.equilibrium`); default
            :func:`typical_instance` on ``c``.

    Returns:
        type: the solver class; parameters ``tilde_y`` (L), ``u_past`` (L - 1), ``lambda_u``,
        ``lambda_n``, ``lambda_d``, ``alpha`` (n), ``beta`` (n), ``umax``, ``dmax``, ``nmax``;
        variables ``u_future`` (T), ``d`` (T + L - n), ``y0`` (n) and the latent ``y1``
        (T + L - n); outputs ``J``, ``u_future``, ``d``, ``noise``, ``y0`` and ``y1``.
    """
    n, T, L = ORDER, N, N
    if typical is None and backend == "c" and options.factorization == "lu":
        typical = typical_instance(N)
    # parameters
    tilde_y = tc.variable("tilde_y", L)  # y(k-L+1) ... y(k)
    u_past = tc.variable("u_past", L - 1)  # u(k-L+1) ... u(k-1)
    lambda_u = tc.variable("lambda_u")
    lambda_n = tc.variable("lambda_n")
    lambda_d = tc.variable("lambda_d")
    alpha = tc.variable("alpha", n)
    beta = tc.variable("beta", n)
    umax = tc.variable("umax")
    dmax = tc.variable("dmax")
    nmax = tc.variable("nmax")
    # optimization variables
    u_future = tc.variable("u_future", T)  # u(k) ... u(k+T-1)
    d = tc.variable("d", T + L - n)  # d(k-L+n) ... d(k+T-1)
    y0 = tc.variable("y0", n)  # y(k-L+1) ... y(k-L+n)
    y1 = tc.variable("y1", T + L - n)  # y(k-L+n+1) ... y(k+T)
    y = tc.concatenate([y0, y1])  # y(k-L+1) ... y(k+T)
    u = tc.concatenate([u_past, u_future])  # u(k-L+1) ... u(k+T-1)
    noise = y[:L] - tilde_y
    # criteria
    J = (
        tc.sum_squares(y[L:])
        + lambda_u * tc.sum_squares(u_future)
        - lambda_n * tc.sum_squares(noise)
        - lambda_d * tc.sum_squares(d)
    )
    # constraints of the minimizer, of the maximizer, and of the latent variables
    constraints1 = [-umax <= u_future, u_future <= umax]
    constraints2 = [-dmax <= d, d <= dmax, -nmax <= noise, noise <= nmax]
    latent_constraints = [y1 == d + arx_constraint(y, u, alpha, beta, T + L - n, n)]
    return tc.equilibrium(
        objective1=J,
        objective2=-J,
        variables1=[u_future],
        variables2=[d, y0],
        constraints1=constraints1,
        constraints2=constraints2,
        latent_variables=[y1],
        latent_constraints=latent_constraints,
        parameters=[
            lambda_u,
            lambda_n,
            lambda_d,
            umax,
            dmax,
            nmax,
            alpha,
            beta,
            tilde_y,
            u_past,
        ],
        outputs={"J": J, "u_future": u_future, "d": d, "noise": noise, "y0": y0, "y1": y1},
        options=options,
        backend=backend,
        classname=classname or f"mpcmhe_arx_{N}",
        folder=folder,
        typical_instance=typical,
    )


def set_fixed(solver: Any) -> None:
    """Set the parameters that are the same for every instance.

    Args:
        solver (Any): an instance of the solver class.
    """
    solver.set_lambda_u(LAMBDA_U)
    solver.set_lambda_n(LAMBDA_N)
    solver.set_lambda_d(LAMBDA_D)
    solver.set_umax(U_MAX)
    solver.set_dmax(D_MAX)
    solver.set_nmax(N_MAX)


def set_instance(solver: Any, rng: np.random.Generator, N: int) -> dict[str, np.ndarray]:
    """Set the data and the initial values of a random instance.

    Args:
        solver (Any): an instance of the solver class.
        rng (np.random.Generator): the random generator.
        N (int): the horizons ``T`` and ``L``.

    Returns:
        dict[str, np.ndarray]: the model ``alpha`` and ``beta``, the past inputs ``u_past``, the
        measurements ``tilde_y`` and the true outputs ``y``.
    """
    n, T, L = ORDER, N, N
    alpha, beta = random_model(rng, n)
    d = NOISE_D * rng.standard_normal(T + L - n)  # shape: (T + L - n,)
    u_past = rng.standard_normal(L - 1)  # shape: (L - 1,)
    y = arx_outputs(alpha, beta, rng.standard_normal(n), u_past, L - n, d)  # shape: (L,)
    tilde_y = y + NOISE_N * rng.standard_normal(L)  # shape: (L,)
    solver.set_alpha(alpha)
    solver.set_beta(beta)
    solver.set_u_past(u_past)
    solver.set_tilde_y(tilde_y)
    # initial values: u = 0, d = 0 and the outputs of the model from the first measurements
    u_future0 = np.zeros(T)
    y_start = arx_outputs(
        alpha, beta, tilde_y[:n], np.concatenate([u_past, u_future0]), T + L - n
    )  # shape: (L + T,)
    solver.set_u_future(u_future0)
    solver.set_d(np.zeros(T + L - n))
    solver.set_y0(y_start[:n])
    solver.set_y1(y_start[n:])
    return {"alpha": alpha, "beta": beta, "u_past": u_past, "tilde_y": tilde_y, "y": y}


def typical_instance(N: int, seed: int = 1_000_000) -> dict[str, np.ndarray]:
    """The parameters and start of a random instance (:func:`set_fixed`, :func:`set_instance`),
    by name, for ``typical_instance`` of :func:`tc.equilibrium`.

    Args:
        N (int): the horizons ``T`` and ``L``.
        seed (int): the seed of the instance (default one that no solve of ``main`` uses).

    Returns:
        dict[str, np.ndarray]: the values.
    """
    collector = Collector()
    set_fixed(collector)
    set_instance(collector, np.random.default_rng(seed), N)
    return collector.values


def main() -> None:
    import common

    common.run_example(sys.modules[__name__], "Min-max MPC-MHE of an ARX model (TensCalc paper)")


if __name__ == "__main__":
    main()
