"""Port of TensCalc's example ``examples/TCgames.m``: saddle points of zero-sum games, with the
equilibrium solver (``cmex2equilibriumLatentCS`` in TensCalc, the C backend here).

Three games:

- a 50x20 matrix game: mixed policies ``u`` and ``d`` of the two players (on the probability
  simplex) at the saddle point of ``u' A1 d``, for a random matrix ``A1``;
- a quadratic game on 200 + 200 variables: ``Ju = |u + d - 2|^2 - 10 |d|^2``, with
  ``-1 <= u, d <= 1``;
- the same quadratic game written with a latent (state) variable ``x == u + d``.

The MATLAB example asks whether to create the solvers or reuse those of a previous run; this
script always creates them, in a temporary folder.

The random matrix uses NumPy's Mersenne Twister with the seed of MATLAB's ``mt19937ar`` stream with
seed 0 (MATLAB maps seed 0 to 5489), filled in MATLAB's (column-major) order, so it is the same
matrix as MATLAB's.

Run from the repository root with ``uv run python examples/TCgames.py``.
"""

from __future__ import annotations

import io
import sys
import tempfile

import numpy as np
import scipy.optimize

import pytenscalc as tc

if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(line_buffering=True)  # keep our lines in order with the C solver's

OPTIONS = tc.EquilibriumOptions(verbose_level=2)

with tempfile.TemporaryDirectory() as folder:
    # -----------------------------------------------------------------------------------------
    # Zero-sum matrix game: computation of the mixed saddle point
    # -----------------------------------------------------------------------------------------

    N1 = 50
    N2 = 20

    A1 = tc.variable("A1", N1, N2)
    u = tc.variable("u", N1)  # mixed policy for P1
    d = tc.variable("d", N2)  # mixed policy for P2

    J1 = u @ A1 @ d

    print(f"{N1}x{N2} matrix game saddle point")
    MatrixSaddle = tc.equilibrium(
        objective1=J1,
        objective2=-J1,
        variables1=[u],
        variables2=[d],
        constraints1=[tc.sum(u) == 1, u >= 0],  # mixed policy constraint
        constraints2=[tc.sum(d) == 1, d >= 0],  # mixed policy constraint
        parameters=[A1],
        outputs={"u": u, "d": d, "J1": J1},
        options=OPTIONS,
        backend="c",
        classname="tmp_matrixsaddle",
        folder=folder,
    )
    solver = MatrixSaddle()

    # MATLAB's RandStream('mt19937ar','Seed',0): MATLAB seeds the Mersenne Twister with 5489 when
    # given the seed 0
    rng = np.random.RandomState(5489)
    this_A1 = rng.rand(N2, N1).T  # MATLAB's rand(N1,N2), filled column by column

    solver.set(A1=this_A1, u=np.ones(N1) / N1, d=np.ones(N2) / N2)
    result = solver.solve(mu0=1.0, max_iter=30)
    outputs = solver.get_outputs()
    u1, d1, j1 = outputs["u"], outputs["d"], outputs["J1"]
    print(
        f"j1 = {j1:.4f} (status {int(result.status)}, {result.iterations} iterations, "
        f"{1e6 * result.time:.0f} us)"
    )
    assert result.status == tc.Status.SUCCESS

    # verification with a linear program: min_u max_j (A1' u)_j over the simplex
    linear_program = scipy.optimize.linprog(
        np.r_[np.zeros(N1), 1.0],
        A_ub=np.c_[this_A1.T, -np.ones(N2)],
        b_ub=np.zeros(N2),
        A_eq=np.r_[np.ones(N1), 0.0][None, :],
        b_eq=[1.0],
        bounds=[(0, None)] * N1 + [(None, None)],
    )
    print(
        f"  value by linprog = {linear_program.fun:.6f}, "
        f"max_j (A1' u)_j = {np.max(this_A1.T @ u1):.6f}, "
        f"min_i (A1 d)_i = {np.min(this_A1 @ d1):.6f}"
    )

    # -----------------------------------------------------------------------------------------
    # Zero-sum quadratic cost: computation of the saddle-point equilibrium
    # -----------------------------------------------------------------------------------------

    N = 200

    u = tc.variable("u", N)  # policy for P1
    d = tc.variable("d", N)  # policy for P2

    Ju = tc.norm2(u + d - 2) - 10 * tc.norm2(d)

    print(f"({N},{N}) quadratic saddle-point")
    QuadraticSaddle = tc.equilibrium(
        objective1=Ju,
        objective2=-Ju,
        variables1=[u],
        variables2=[d],
        constraints1=[u >= -1, u <= 1],  # bound on absolute value
        constraints2=[d >= -1, d <= 1],  # bound on absolute value
        outputs={"u": u, "d": d, "Ju": Ju},
        options=OPTIONS,
        backend="c",
        classname="tmp_qsaddle",
        folder=folder,
    )
    solver = QuadraticSaddle()
    solver.set(u=0.5 * np.ones(N), d=0.5 * np.ones(N))
    result = solver.solve(mu0=1.0, max_iter=30)
    outputs = solver.get_outputs()
    u1, d1, ju = outputs["u"], outputs["d"], outputs["Ju"]
    print(
        f"ju = {ju:.4f} (status {int(result.status)}, {result.iterations} iterations, "
        f"{1e6 * result.time:.0f} us)"
    )
    assert result.status == tc.Status.SUCCESS
    # closed form: u = 1, d = -1/9, Ju = 200 * 10/9
    print(
        f"  max |u - 1| = {np.max(np.abs(u1 - 1)):.1e}, max |d + 1/9| = "
        f"{np.max(np.abs(d1 + 1 / 9)):.1e}, Ju - 2000/9 = {ju - N * 10 / 9:.1e}"
    )

    # -----------------------------------------------------------------------------------------
    # Zero-sum quadratic cost, with a latent (state) variable: the same game as the previous one,
    # written with a latent variable
    # -----------------------------------------------------------------------------------------

    u = tc.variable("u", N)  # policy for P1
    d = tc.variable("d", N)  # policy for P2
    x = tc.variable("x", N)  # latent variables (constrained to be u + d)

    Ju = tc.norm2(x - 2) - 10 * tc.norm2(d)
    Jd = tc.norm2(x - 2) - 10 * tc.norm2(d)

    print(f"({N},{N}) quadratic saddle-point with state")
    QuadraticSaddleState = tc.equilibrium(
        objective1=Ju,
        objective2=-Jd,
        variables1=[u],
        variables2=[d],
        latent_variables=[x],
        constraints1=[u >= -1, u <= 1],  # bound on absolute value
        constraints2=[d >= -1, d <= 1],  # bound on absolute value
        latent_constraints=[x == u + d],  # constraint on the latent variable
        outputs={"u": u, "d": d, "x": x, "Ju": Ju, "Jd": Jd},
        options=OPTIONS,
        backend="c",
        classname="tmp_qsaddlestate",
        folder=folder,
    )
    solver = QuadraticSaddleState()
    u0 = np.zeros(N)
    d0 = np.zeros(N)
    solver.set(u=u0, d=d0, x=u0 + d0)
    result = solver.solve(mu0=1.0, max_iter=30)
    outputs = solver.get_outputs()
    u1, d1, x1, ju, jd = (outputs[name] for name in ("u", "d", "x", "Ju", "Jd"))
    print(
        f"ju = {ju:.4f}, jd = {jd:.4f} (status {int(result.status)}, "
        f"{result.iterations} iterations, {1e6 * result.time:.0f} us)"
    )
    assert result.status == tc.Status.SUCCESS
    print(
        f"  max |u - 1| = {np.max(np.abs(u1 - 1)):.1e}, max |d + 1/9| = "
        f"{np.max(np.abs(d1 + 1 / 9)):.1e}, max |x - u - d| = {np.max(np.abs(x1 - u1 - d1)):.1e}"
    )
