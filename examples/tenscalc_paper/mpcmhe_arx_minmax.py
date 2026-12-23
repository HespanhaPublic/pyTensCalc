"""The min-max MPC-MHE of :mod:`mpcmhe_arx`, solved with the min-max solver instead of the
equilibrium solver.

The game is the same zero-sum game: the inputs ``u(k), ..., u(k+T-1)`` minimize, and the initial
outputs and the disturbances maximize, the cost ``J`` of :mod:`mpcmhe_arx`, under the same bounds
and with the same data. The paper (``mpc_mhe_TL.m``) uses the equilibrium solver for the costs
``J`` and ``-J``, with the outputs ``y1`` as latent variables. :func:`tc.minmax` has no latent
variables; instead, ``y1`` joins the maximizer's variables, and the model

    y1 == d + ARX(y, u)

becomes an equality constraint of the maximizer. Only the minimizer's constraints must not depend
on the other player's variables, so the maximizer's may depend on ``u``: for each ``u``, the
maximizer chooses ``d`` and ``y0``, and ``y1`` follows. The Newton matrix stays sparse.

The options are those of :mod:`mpcmhe_arx`: an affine step and no multiple of the identity added
to the Hessians.

Run from the repository root with (``N`` defaults to 100)::

    uv run python examples/tenscalc_paper/mpcmhe_arx_minmax.py [N] [--backend c] [--repeats 1000]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mpc_arx import arx_constraint
from mpcmhe_arx import ORDER, set_fixed, set_instance  # noqa: F401 (used by common.run_example)

import pytenscalc as tc

OPTIONS = tc.MinmaxOptions(
    affine_step=True,
    weight_correction=False,  # as TensCalc
    regularization="none",
    verbose_level=0,
)


def build(
    N: int,
    backend: str = "c",
    folder: str | Path | None = None,
    options: tc.MinmaxOptions = OPTIONS,
    classname: str | None = None,
) -> type:
    """Generate the min-max solver for the horizons ``T = L = N``.

    Args:
        N (int): the horizons ``T`` and ``L``.
        backend (str): the code generator.
        folder (str | Path | None): folder of the generated code (``None``: pytenscalc's cache).
        options (tc.MinmaxOptions): the solver's options.
        classname (str | None): name of the class (default ``mpcmhe_arx_minmax_<N>``).

    Returns:
        type: the solver class, with the parameters, variables and outputs of
        :func:`mpcmhe_arx.build`; ``y1`` is a variable of the maximizer.
    """
    n, T, L = ORDER, N, N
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
    J = (
        tc.sum_squares(y[L:])
        + lambda_u * tc.sum_squares(u_future)
        - lambda_n * tc.sum_squares(noise)
        - lambda_d * tc.sum_squares(d)
    )
    return tc.minmax(
        objective=J,
        min_variables=[u_future],
        max_variables=[d, y0, y1],
        min_constraints=[-umax <= u_future, u_future <= umax],
        max_constraints=[
            -dmax <= d,
            d <= dmax,
            -nmax <= noise,
            noise <= nmax,
            y1 == d + arx_constraint(y, u, alpha, beta, T + L - n, n),
        ],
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
        classname=classname or f"mpcmhe_arx_minmax_{N}",
        folder=folder,
    )


def main() -> None:
    import common

    common.run_example(
        sys.modules[__name__], "Min-max MPC-MHE of an ARX model with tc.minmax (TensCalc paper)"
    )


if __name__ == "__main__":
    main()
