"""Saddle points of three zero-sum games, with the equilibrium solver.

In each game, player 1 chooses ``u`` to minimize a cost and player 2 chooses ``d`` to maximize it.
A saddle point is a pair that neither player can improve alone.

1. A matrix game, with a random matrix ``A`` of size 50 x 20. The players choose the probabilities
   of their actions (mixed policies)::

       min_u max_d  u' A d
       subject to   sum(u) == 1,  u >= 0,  sum(d) == 1,  d >= 0

2. A quadratic game, with 200 variables for each player::

       min_u max_d  |u + d - 2|^2 - 10 |d|^2
       subject to   -1 <= u <= 1,  -1 <= d <= 1

3. The same quadratic game, written with a latent variable (a state) ``x``::

       min_u max_d  |x - 2|^2 - 10 |d|^2    with  x == u + d

Each solver is generated in C, in a temporary folder. The matrix game is checked against the value
that SciPy's ``linprog`` computes, the quadratic games against their closed form.

This is a port of TensCalc's ``examples/TCgames.m``. The matrix ``A`` is the same as MATLAB's:
numpy's Mersenne Twister has the seed of MATLAB's ``mt19937ar`` stream with seed 0 (MATLAB maps
seed 0 to 5489), and fills the matrix column by column.

Run from the repository root with::

    uv run python examples/TCgames.py
"""

from __future__ import annotations

import io
import sys
import tempfile

import numpy as np
import scipy.optimize

import pytenscalc as tc

OPTIONS = tc.EquilibriumOptions(verbose_level=2)


def build_matrix_solver(N1: int, N2: int, folder: str) -> type:
    """Generate the solver of the matrix game.

    Args:
        N1 (int): number of actions of the first player.
        N2 (int): number of actions of the second player.
        folder (str): folder of the generated code.

    Returns:
        type: the solver class; parameter ``A`` (N1 x N2); variables ``u`` (N1) and ``d`` (N2);
        outputs ``u``, ``d`` and ``J``.
    """
    A = tc.variable("A", N1, N2)
    u = tc.variable("u", N1)  # mixed policy for P1
    d = tc.variable("d", N2)  # mixed policy for P2
    J = u @ A @ d
    return tc.equilibrium(
        objective1=J,
        objective2=-J,
        variables1=[u],
        variables2=[d],
        constraints1=[tc.sum(u) == 1, u >= 0],  # mixed policy constraint
        constraints2=[tc.sum(d) == 1, d >= 0],  # mixed policy constraint
        parameters=[A],
        outputs={"u": u, "d": d, "J": J},
        options=OPTIONS,
        backend="c",
        classname="tmp_matrixsaddle",
        folder=folder,
    )


def build_quadratic_solver(N: int, folder: str, latent: bool) -> type:
    """Generate the solver of the quadratic game.

    Args:
        N (int): number of variables of each player.
        folder (str): folder of the generated code.
        latent (bool): whether to write the game with the latent variable ``x == u + d``.

    Returns:
        type: the solver class; variables ``u`` (N), ``d`` (N) and, when ``latent``, ``x`` (N);
        outputs ``u``, ``d``, ``J`` and, when ``latent``, ``x``.
    """
    u = tc.variable("u", N)  # policy for P1
    d = tc.variable("d", N)  # policy for P2
    x = tc.variable("x", N)  # latent variables (constrained to be u + d)
    J = tc.sum_squares((x if latent else u + d) - 2) - 10 * tc.sum_squares(d)
    outputs = {"u": u, "d": d, "J": J}
    return tc.equilibrium(
        objective1=J,
        objective2=-J,
        variables1=[u],
        variables2=[d],
        latent_variables=[x] if latent else [],
        constraints1=[u >= -1, u <= 1],  # bound on absolute value
        constraints2=[d >= -1, d <= 1],  # bound on absolute value
        latent_constraints=[x == u + d] if latent else [],  # constraint on the latent variable
        outputs=outputs | {"x": x} if latent else outputs,
        options=OPTIONS,
        backend="c",
        classname="tmp_qsaddlestate" if latent else "tmp_qsaddle",
        folder=folder,
    )


def solve_matrix_game(folder: str) -> None:
    """Zero-sum matrix game: compute the mixed saddle point, and check it with a linear program.

    Args:
        folder (str): folder of the generated code.
    """
    N1 = 50
    N2 = 20
    print(f"{N1}x{N2} matrix game saddle point")
    MatrixSaddle = build_matrix_solver(N1, N2, folder)
    solver = MatrixSaddle()

    # MATLAB's RandStream('mt19937ar','Seed',0): MATLAB seeds the Mersenne Twister with 5489 when
    # given the seed 0
    rng = np.random.RandomState(5489)
    A = rng.rand(N2, N1).T  # MATLAB's rand(N1,N2), filled column by column

    solver.set(A=A, u=np.ones(N1) / N1, d=np.ones(N2) / N2)
    result = solver.solve(mu0=1.0, max_iter=30)
    outputs = solver.get_outputs()
    u, d, J = outputs["u"], outputs["d"], outputs["J"]
    print(
        f"J = {J:.4f} ({result.reason.name}, {result.iterations} iterations, "
        f"{1e6 * result.time:.0f} us)"
    )
    assert result.success

    # verification with a linear program: min_u max_j (A' u)_j over the simplex
    linear_program = scipy.optimize.linprog(
        np.r_[np.zeros(N1), 1.0],
        A_ub=np.c_[A.T, -np.ones(N2)],
        b_ub=np.zeros(N2),
        A_eq=np.r_[np.ones(N1), 0.0][None, :],
        b_eq=[1.0],
        bounds=[(0, None)] * N1 + [(None, None)],
    )
    print(
        f"  value by linprog = {linear_program.fun:.6f}, "
        f"max_j (A' u)_j = {np.max(A.T @ u):.6f}, "
        f"min_i (A d)_i = {np.min(A @ d):.6f}"
    )


def solve_quadratic_game(folder: str, latent: bool) -> None:
    """Zero-sum quadratic game: compute the saddle point, and check it with its closed form.

    Args:
        folder (str): folder of the generated code.
        latent (bool): whether to write the game with the latent variable ``x == u + d``.
    """
    N = 200
    print(f"({N},{N}) quadratic saddle-point{' with state' if latent else ''}")
    QuadraticSaddle = build_quadratic_solver(N, folder, latent)
    solver = QuadraticSaddle()
    if latent:
        solver.set(u=np.zeros(N), d=np.zeros(N), x=np.zeros(N))
    else:
        solver.set(u=0.5 * np.ones(N), d=0.5 * np.ones(N))
    result = solver.solve(mu0=1.0, max_iter=30)
    outputs = solver.get_outputs()
    u, d, J = outputs["u"], outputs["d"], outputs["J"]
    print(
        f"J = {J:.4f} ({result.reason.name}, {result.iterations} iterations, "
        f"{1e6 * result.time:.0f} us)"
    )
    assert result.success
    # closed form: u = 1, d = -1/9, J = 200 * 10/9
    print(
        f"  max |u - 1| = {np.max(np.abs(u - 1)):.1e}, max |d + 1/9| = "
        f"{np.max(np.abs(d + 1 / 9)):.1e}, J - 2000/9 = {J - N * 10 / 9:.1e}"
    )
    if latent:
        print(f"  max |x - u - d| = {np.max(np.abs(outputs['x'] - u - d)):.1e}")


def main() -> None:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)  # keep our lines in order with the C solver's
    with tempfile.TemporaryDirectory() as folder:
        solve_matrix_game(folder)
        solve_quadratic_game(folder, latent=False)
        solve_quadratic_game(folder, latent=True)


if __name__ == "__main__":
    main()
