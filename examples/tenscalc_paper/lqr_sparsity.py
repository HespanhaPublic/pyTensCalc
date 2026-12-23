"""The constrained LQR of Section 5.1 of the TensCalc paper ("Promoting sparsity"), in its two
formulations (MATLAB scripts ``sparsity_full.m`` and ``sparsity_sparse.m``).

The problem:

    minimize    sum_{k=1}^N x_k^2 + u_k^2
    subject to  x_1 = 10,  x_{k+1} = x_k + u_k,  |u_k| <= 1

- ``"full"`` (the paper's equation for ``f(u)``): the states are replaced by
  ``x_k = 10 + sum_{j<k} u_j``, so the only variables are the inputs and the Hessian is full;
- ``"sparse"`` (the paper's equation for ``f(u, x)``): the states are variables too, with the
  dynamics as equality constraints; the Newton matrix has 5N rows instead of 3N but O(N) nonzero
  entries instead of O(N^2).

The paper compares their solve times against ``N`` (from 10 to 160). As in the MATLAB scripts,
each solve starts from ``u`` (and ``x``) uniform in ``[0, 0.5]``; the full formulation adds
``1e-7`` times the identity to the Hessian (not adjusted), the sparse one the
solver's default (also not adjusted). As the scripts, the solver takes an affine step
(``affine_step=True``).

Run from the repository root with (``N`` defaults to 100)::

    uv run python examples/tenscalc_paper/lqr_sparsity.py [N] [--formulation sparse] [--backend c]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

import pytenscalc as tc

FORMULATIONS = ("full", "sparse")
X1 = 10.0
OPTIONS = tc.OptimizeOptions(
    affine_step=True,
    weight_correction=False,  # as TensCalc
    regularization="fixed",
    verbose_level=0,
)
INITIAL_REGULARIZATION = {"full": (1e-7, 1e-7), "sparse": None}


def build(
    N: int,
    formulation: str = "sparse",
    backend: str = "c",
    folder: str | Path | None = None,
    options: tc.OptimizeOptions = OPTIONS,
    classname: str | None = None,
) -> type:
    """Generate the solver for the horizon ``N``.

    Args:
        N (int): the horizon.
        formulation (str): ``"full"`` (inputs only) or ``"sparse"`` (inputs and states).
        backend (str): the code generator.
        folder (str | Path | None): folder of the generated code (``None``: pytenscalc's cache).
        options (tc.OptimizeOptions): the solver's options.
        classname (str | None): name of the class (default ``lqr_<formulation>_<N>``).

    Returns:
        type: the solver class; variables ``u`` (N) and, in the sparse formulation, ``x`` (N);
        outputs ``J``, ``u`` and ``x``.
    """
    u = tc.variable("u", N)
    constraints = [tc.concatenate([u, -u]) < 1]
    if formulation == "full":
        # x_1 = 10, x_k = 10 + sum(u_1 ... u_{k-1})
        x = tc.concatenate(
            [tc.constant(X1, (1,))] + [X1 + tc.sum(u[:k]) for k in range(1, N)]
        )  # shape: (N,)
        variables = [u]
    elif formulation == "sparse":
        x = tc.variable("x", N)
        constraints += [x[0] == X1, x[1:] == x[:-1] + u[:-1]]
        variables = [u, x]
    else:
        raise ValueError(f"formulation must be one of {FORMULATIONS} (not {formulation!r})")
    J = tc.sum_squares(x) + tc.sum_squares(u)
    return tc.optimize(
        objective=J,
        variables=variables,
        constraints=constraints,
        outputs={"J": J, "u": u, "x": x},
        options=options,
        backend=backend,
        classname=classname or f"lqr_{formulation}_{N}",
        folder=folder,
    )


def set_instance(solver: Any, rng: np.random.Generator, N: int, formulation: str) -> None:
    """Set random initial values, as the MATLAB scripts.

    Args:
        solver (Any): an instance of the solver class.
        rng (np.random.Generator): the random generator.
        N (int): the horizon.
        formulation (str): ``"full"`` or ``"sparse"``.
    """
    solver.set_u(0.5 * rng.random(N))
    if formulation == "sparse":
        solver.set_x(0.5 * rng.random(N))


def solution(N: int) -> tuple[np.ndarray, np.ndarray]:
    """The solution, with SciPy's L-BFGS-B on the full formulation (for checks).

    Args:
        N (int): the horizon.

    Returns:
        tuple[np.ndarray, np.ndarray]: the optimal ``u`` and ``x``; shapes: (N,) and (N,).
    """
    import scipy.optimize

    lower = np.tril(np.ones((N, N)), -1)  # x = X1 + lower @ u

    def cost(u: np.ndarray) -> float:
        x = X1 + lower @ u
        return float(x @ x + u @ u)

    def gradient(u: np.ndarray) -> np.ndarray:
        x = X1 + lower @ u
        return 2 * lower.T @ x + 2 * u

    result = scipy.optimize.minimize(
        cost, np.zeros(N), jac=gradient, bounds=[(-1, 1)] * N, method="L-BFGS-B",
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 10000},
    )  # fmt: skip
    return result.x, X1 + lower @ result.x


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import common

    parser = argparse.ArgumentParser(description="The LQR of Section 5.1 of the TensCalc paper")
    parser.add_argument("N", type=int, nargs="?", default=100, help="the horizon")
    parser.add_argument("--formulation", choices=FORMULATIONS, default="sparse")
    parser.add_argument("--backend", default="c", help="code generator (default: c)")
    parser.add_argument("--repeats", type=int, default=1000, help="number of solves")
    parser.add_argument("--seconds", type=float, default=60.0, help="time limit of the solves")
    parser.add_argument("--seed", type=int, default=0, help="seed of the initial values")
    arguments = parser.parse_args()
    start = time.perf_counter()
    Solver = build(arguments.N, arguments.formulation, backend=arguments.backend)
    print(f"N = {arguments.N}: solver built in {time.perf_counter() - start:.2f} s")
    solver = Solver()
    stats = common.run_instances(
        solver,
        lambda s, r: set_instance(s, r, arguments.N, arguments.formulation),
        np.random.default_rng(arguments.seed),
        arguments.repeats,
        arguments.seconds,
        initial_regularization=INITIAL_REGULARIZATION[arguments.formulation],
    )
    print(stats.summary())


if __name__ == "__main__":
    main()
