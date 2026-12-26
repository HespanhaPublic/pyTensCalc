"""Optimizations with matrix inequalities (``matrix_ge``, ``matrix_le``): the log-det barrier of
:mod:`pytenscalc.solvers.ipm_build`, checked against numpy and SciPy on every backend."""

from __future__ import annotations

import importlib.util
import shutil

import numpy as np
import pytest
import scipy.linalg
import scipy.optimize

import pytenscalc as tc
from pytenscalc.codegen.backends.python import VALUE_FORMATS

BACKENDS = [
    *VALUE_FORMATS,
    pytest.param(
        "jax",
        marks=pytest.mark.skipif(
            importlib.util.find_spec("jax") is None, reason="needs JAX (pytenscalc[jax])"
        ),
    ),
    pytest.param(
        "c",
        marks=pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler"),
    ),
    pytest.param(
        "c-blocks",
        marks=pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler"),
    ),
]
NEEDS_CC = pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
QUIET = tc.OptimizeOptions(verbose_level=0)

K = 4
RNG = np.random.default_rng(1)
A0 = RNG.standard_normal((K, K))
A0 = A0 + A0.T
B0 = RNG.standard_normal((K, K))
B0 = B0 + B0.T
A = tc.variable("A", K, K)
B = tc.variable("B", K, K)
t = tc.variable("t")


def _solver(backend: str, tmp_path, name: str, **kwargs) -> object:
    kwargs.setdefault("options", QUIET)
    folder = tmp_path if backend.startswith("c") else None
    solver_class = tc.optimize(backend=backend, classname=name, folder=folder, **kwargs)
    return solver_class()


def _largest_eigenvalue(backend: str, tmp_path) -> object:
    """``min t`` subject to ``t I - A`` positive definite, set up from a feasible start."""
    Lambda1 = tc.variable("Lambda1_", K, K)
    solver = _solver(
        backend, tmp_path, "sdp_eig", objective=t, variables=[t],
        constraints=[tc.matrix_ge(t * tc.eye(K, K), A)], parameters=[A],
        outputs={"t": t, "Lambda": Lambda1, "mu": tc.variable("mu_")},
    )  # fmt: skip
    solver.set_A(A0)
    solver.set_t(np.abs(A0).sum() + 1)
    return solver


@pytest.mark.parametrize("backend", BACKENDS)
def test_largest_eigenvalue(backend, tmp_path):
    solver = _largest_eigenvalue(backend, tmp_path)
    result = solver.solve(max_iter=50)
    assert result.success
    assert result.iterations <= 15
    outputs = solver.get_outputs()
    values, vectors = np.linalg.eigh(A0)
    np.testing.assert_allclose(outputs["t"], values[-1], atol=1e-5)
    # the dual is the projection on the eigenvector of the largest eigenvalue (trace 1)
    np.testing.assert_allclose(
        outputs["Lambda"], np.outer(vectors[:, -1], vectors[:, -1]), atol=1e-4
    )
    assert outputs["mu"] < 1e-5


@NEEDS_CC
def test_largest_eigenvalue_loops_agree(tmp_path):
    solver = _largest_eigenvalue("c", tmp_path)
    in_c = solver.solve(max_iter=50, loop="c")
    t_c = solver.get_outputs()["t"]
    in_python = solver.solve(max_iter=50, loop="python")
    assert in_python.success and in_c.success
    assert in_python.iterations == in_c.iterations
    np.testing.assert_allclose(solver.get_outputs()["t"], t_c, rtol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_eigenvalue_with_scalar_constraints(backend, tmp_path):
    # the largest eigenvalue of A + s B, with s fixed by an equality and bounded by an inequality
    s = tc.variable("s")
    solver = _solver(
        backend, tmp_path, "sdp_eig_s", objective=t, variables=[t, s],
        constraints=[tc.matrix_ge(t * tc.eye(K, K), A + s * B), s == 0.5, s >= 0],
        parameters=[A, B], outputs={"t": t, "s": s},
    )  # fmt: skip
    solver.set(A=A0, B=B0, t=np.abs(A0).sum() + np.abs(B0).sum() + 1, s=1.0)
    result = solver.solve(max_iter=50)
    assert result.success
    outputs = solver.get_outputs()
    np.testing.assert_allclose(outputs["s"], 0.5, atol=1e-8)
    np.testing.assert_allclose(outputs["t"], np.linalg.eigvalsh(A0 + 0.5 * B0)[-1], atol=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_lyapunov_inequality(backend, tmp_path):
    # min trace(P) subject to A'P + PA + I <= 0, for a Hurwitz A: the solution of the Lyapunov
    # equation. P is a full matrix: the barrier takes the symmetric part of A'P + PA + I, and the
    # cost penalizes the antisymmetric part of P
    k = 3
    Ah0 = np.random.default_rng(2).standard_normal((k, k)) - 3 * np.eye(k)
    Ah = tc.variable("Ah", k, k)
    P = tc.variable("P", k, k)
    solver = _solver(
        backend, tmp_path, "sdp_lyap", objective=tc.trace(P) + tc.sum_squares(P - P.T), variables=[P],
        constraints=[tc.matrix_le(Ah.T @ P + P @ Ah + tc.eye(k, k), tc.zeros(k, k)),
                     tc.trace(P) <= 1e3],
        parameters=[Ah], outputs={"P": P},
    )  # fmt: skip
    expected = scipy.linalg.solve_continuous_lyapunov(Ah0.T, -np.eye(k))
    solver.set(Ah=Ah0, P=2 * expected)  # A'P + PA + I = -I there
    result = solver.solve(max_iter=50)
    assert result.success
    np.testing.assert_allclose(solver.get_outputs()["P"], expected, atol=1e-5)


def test_infeasible_start():
    solver = _largest_eigenvalue("python", None)
    solver.set_t(np.linalg.eigvalsh(A0)[-1] - 0.1)
    assert solver.solve(max_iter=50).reason == tc.ExitReason.VIOLATED_INEQUALITIES


def test_matrix_inequality_errors():
    eig = {"objective": t, "variables": [t], "constraints": [tc.matrix_ge(t * tc.eye(K, K), A)]}
    eig["parameters"] = [A]
    with pytest.raises(ValueError, match="square matrix"):
        tc.optimize(
            objective=t, variables=[t], constraints=[tc.matrix_ge(t * tc.ones(K, 2), A[:, :2])],
            parameters=[A], cache=False,
        )  # fmt: skip
    x = tc.variable("x", 2)
    y = tc.variable("y", 2)
    game = {
        "objective": tc.sum_squares(x) - tc.sum_squares(y),
        "min_variables": [x],
        "max_variables": [y],
    }
    with pytest.raises(ValueError, match="minimizer's matrix inequality constraints cannot"):
        tc.minmax(**game, min_constraints=[tc.matrix_ge(tc.diag(x + y), tc.zeros(2, 2))])


# min_x max_D |x - c|^2 + x'Dx - EPS/2 |D|_F^2 subject to x x' < R^2 I (the minimizer's) and
# -RHO I < D < RHO I (the maximizer's): for a given x, the best D is t x x'/|x|^2 with
# t = min(|x|^2/EPS, RHO), and the best x is a multiple of c
N_GAME = 3
C_GAME = np.array([2.0, 1.0, -1.0])
R_GAME, EPS_GAME, RHO_GAME = 1.0, 0.5, 0.5


def _robust_saddle() -> tuple[np.ndarray, np.ndarray]:
    """The saddle point (x, D) of the game above, from a scalar minimization."""
    norm_c = np.linalg.norm(C_GAME)

    def value(alpha: float) -> float:
        t_best = min(alpha**2 / EPS_GAME, RHO_GAME)
        return (alpha - norm_c) ** 2 + t_best * alpha**2 - EPS_GAME * t_best**2 / 2

    alpha = scipy.optimize.minimize_scalar(
        value, bounds=(0, R_GAME), method="bounded", options={"xatol": 1e-12}
    ).x
    x_best = alpha * C_GAME / norm_c
    t_best = min(alpha**2 / EPS_GAME, RHO_GAME)
    return x_best, t_best * np.outer(x_best, x_best) / alpha**2


def _robust_game(
    backend: str, tmp_path, scalar: bool, affine_step: bool, coupled: bool = True
) -> object:
    """The min-max above, with inactive scalar inequalities for each player when ``scalar``."""
    n = N_GAME
    x = tc.variable("x", n)
    D = tc.variable("D", n, n)
    c = tc.variable("c", n)
    xx = tc.reshape(x, (n, 1)) @ tc.reshape(x, (1, n))
    objective = tc.sum_squares(x - c) + tc.sum(x * (D @ x)) - EPS_GAME / 2 * tc.sum_squares(D)
    min_constraints = [tc.matrix_ge(tc.eye(n, n), xx / R_GAME**2)]
    max_constraints = [
        tc.matrix_le(D, RHO_GAME * tc.eye(n, n)),
        tc.matrix_ge(D, -RHO_GAME * tc.eye(n, n)),
    ]
    if scalar:
        min_constraints.append(x >= -10)
        max_constraints.append(tc.sum_squares(D) <= 100)
    name = f"sdp_game_{int(scalar)}{int(affine_step)}"
    solver_class = tc.minmax(
        objective, [x], [D], min_constraints, max_constraints, parameters=[c],
        outputs={"x": x, "D": D, "Lambda_x": tc.variable("minimizerLambda1_", n, n),
                 "Lambda_D": tc.variable("maximizerLambda1_", n, n)},
        options=tc.MinmaxOptions(
            verbose_level=0, affine_step=affine_step, same_step=coupled,
            gap_tolerance=1e-7 if coupled else 1e-8
        ),
        backend=backend, classname=name, folder=tmp_path if backend.startswith("c") else None,
    )  # fmt: skip
    solver = solver_class()
    solver.set(c=C_GAME, x=np.zeros(n), D=np.zeros((n, n)))
    return solver


@pytest.mark.parametrize("affine_step", [False, True])
@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize("backend", BACKENDS)
def test_minmax_matrix_inequalities(backend, scalar, affine_step, tmp_path):
    if backend == "jax" and affine_step:
        pytest.skip("the JAX loop has no affine step")
    solver = _robust_game(backend, tmp_path, scalar, affine_step)
    result = solver.solve(max_iter=50)
    assert result.success
    assert result.iterations == (9 if affine_step else 11 if scalar else 10)
    outputs = solver.get_outputs()
    x_best, D_best = _robust_saddle()
    np.testing.assert_allclose(outputs["x"], x_best, atol=1e-5)
    np.testing.assert_allclose(outputs["D"], D_best, atol=1e-5)
    # complementarity: each dual matrix vanishes on the range of its matrix
    x_value = outputs["x"]
    eye = np.eye(N_GAME)
    np.testing.assert_allclose(
        outputs["Lambda_x"] @ (eye - np.outer(x_value, x_value) / R_GAME**2), 0, atol=1e-4
    )
    np.testing.assert_allclose(outputs["Lambda_D"] @ (RHO_GAME * eye - outputs["D"]), 0, atol=1e-4)


@NEEDS_CC
@pytest.mark.parametrize("affine_step", [False, True])
def test_minmax_matrix_inequalities_loops_agree(affine_step, tmp_path):
    solver = _robust_game("c", tmp_path, True, affine_step)
    in_c = solver.solve(max_iter=50, loop="c")
    x_c = solver.get_outputs()["x"]
    solver.set(x=np.zeros(N_GAME), D=np.zeros((N_GAME, N_GAME)))
    in_python = solver.solve(max_iter=50, loop="python")
    assert in_python.success and in_c.success
    assert in_python.iterations == in_c.iterations
    np.testing.assert_allclose(solver.get_outputs()["x"], x_c, rtol=1e-10)


# a game in which player 1 minimizes |x - a|^2 + x'y and player 2 minimizes |y - b|^2 - x'y (not
# zero-sum), each in a ball written as a matrix inequality (x x' < I, y y' < I): the equilibrium is
# the fixed point of the best responses x = proj(a - y/2), y = proj(b + x/2), a contraction
A_GAME = np.array([2.0, 0.0, 1.0])
B_GAME = np.array([0.0, -2.0, 1.0])


def _ball_equilibrium() -> tuple[np.ndarray, np.ndarray]:
    """The equilibrium of the game above, by iterating the best responses."""

    def project(v: np.ndarray) -> np.ndarray:
        return v / max(1.0, np.linalg.norm(v))

    x_best = y_best = np.zeros(N_GAME)
    for _ in range(100):
        x_best = project(A_GAME - y_best / 2)
        y_best = project(B_GAME + x_best / 2)
    return x_best, y_best


def _ball_game(
    backend: str, tmp_path, variant: str, affine_step: bool, coupled: bool = True
) -> object:
    """The game above; ``variant`` ``"latent"`` writes player 2's ``y`` in the costs and in its
    constraint as a latent variable ``w = y``, ``"scalar"`` adds inactive scalar inequalities, and
    ``"ldl"`` factors the normal equations (``factorization``)."""
    n = N_GAME
    x = tc.variable("x", n)
    y = tc.variable("y", n)
    w = tc.variable("w", n)
    a = tc.variable("a", n)
    b = tc.variable("b", n)
    other = w if variant == "latent" else y

    def outer(v: tc.Expression) -> tc.Expression:
        return tc.reshape(v, (n, 1)) @ tc.reshape(v, (1, n))

    constraints1 = [tc.matrix_ge(tc.eye(n, n), outer(x))]
    constraints2 = [tc.matrix_ge(tc.eye(n, n), outer(other))]
    if variant == "scalar":
        constraints1.append(x >= -10)
        constraints2.append(y <= 10)
    latent = (
        {"latent_variables": [w], "latent_constraints": [w == y]} if variant == "latent" else {}
    )
    # a gap of 1e-7: with the affine step, the iterates are off the central path, and the rank-one
    # dual matrices then give errors of the order of the square root of the gap
    options = tc.EquilibriumOptions(
        verbose_level=0, affine_step=affine_step, factorization="normal_equations" if variant == "ldl" else "lu",
        gap_tolerance=1e-7, same_step=coupled,
    )  # fmt: skip
    solver_class = tc.equilibrium(
        tc.sum_squares(x - a) + tc.sum(x * other), tc.sum_squares(y - b) - tc.sum(x * other), [x], [y],
        constraints1, constraints2, parameters=[a, b],
        outputs={"x": x, "y": y, "Lambda1": tc.variable("P1Lambda1_", n, n),
                 "Lambda2": tc.variable("P2Lambda1_", n, n)},
        options=options, backend=backend, classname=f"sdp_nash_{variant}{int(affine_step)}",
        folder=tmp_path if backend.startswith("c") else None, **latent,
    )  # fmt: skip
    solver = solver_class()
    solver.set(a=A_GAME, b=B_GAME, x=np.zeros(n), y=np.zeros(n))
    if variant == "latent":
        solver.set_w(np.zeros(n))
    return solver


@pytest.mark.parametrize("affine_step", [False, True])
@pytest.mark.parametrize("variant", ["plain", "latent", "scalar", "ldl"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_equilibrium_matrix_inequalities(backend, variant, affine_step, tmp_path):
    if backend == "jax" and affine_step:
        pytest.skip("the JAX loop has no affine step")
    solver = _ball_game(backend, tmp_path, variant, affine_step)
    result = solver.solve(max_iter=50)
    assert result.success
    assert result.iterations == (9 if affine_step else (17 if variant == "scalar" else 18))
    outputs = solver.get_outputs()
    x_best, y_best = _ball_equilibrium()
    np.testing.assert_allclose(outputs["x"], x_best, atol=1e-5)
    np.testing.assert_allclose(outputs["y"], y_best, atol=1e-5)
    # player 1's stationarity: 2 (x - a) + y + 2 Lambda1 x = 0, as player 2's
    x_value, y_value = outputs["x"], outputs["y"]
    np.testing.assert_allclose(
        2 * (x_value - A_GAME) + y_value + 2 * outputs["Lambda1"] @ x_value, 0, atol=1e-5
    )
    np.testing.assert_allclose(
        2 * (y_value - B_GAME) - x_value + 2 * outputs["Lambda2"] @ y_value, 0, atol=1e-5
    )


@NEEDS_CC
@pytest.mark.parametrize("affine_step", [False, True])
def test_equilibrium_matrix_inequalities_loops_agree(affine_step, tmp_path):
    solver = _ball_game("c", tmp_path, "latent", affine_step)
    in_c = solver.solve(max_iter=50, loop="c")
    x_c = solver.get_outputs()["x"]
    solver.set(x=np.zeros(N_GAME), y=np.zeros(N_GAME), w=np.zeros(N_GAME))
    in_python = solver.solve(max_iter=50, loop="python")
    assert in_python.success and in_c.success
    assert in_python.iterations == in_c.iterations
    np.testing.assert_allclose(solver.get_outputs()["x"], x_c, rtol=1e-10)


def test_equilibrium_matrix_inequality_errors():
    x = tc.variable("x", 2)
    y = tc.variable("y", 2)
    w = tc.variable("w", 2)
    game = {"objective1": tc.sum_squares(x - y), "objective2": tc.sum_squares(y), "variables1": [x],
            "variables2": [y]}  # fmt: skip
    with pytest.raises(ValueError, match="latent constraints cannot be inequalities"):
        tc.equilibrium(
            **game, latent_variables=[w],
            latent_constraints=[w == x, tc.matrix_ge(tc.diag(w), tc.zeros(2, 2))], cache=False,
        )  # fmt: skip


@NEEDS_CC
@pytest.mark.parametrize("affine_step", [False, True])
def test_games_uncoupled_alphas(affine_step, tmp_path):
    """With same_step=False, the dual matrices of a min-max and of an equilibrium take a
    step of their own; the solutions are the same, and the C and Python loops agree."""
    x_best, D_best = _robust_saddle()
    solver = _robust_game("c", tmp_path, True, affine_step, coupled=False)
    in_c = solver.solve(max_iter=50, loop="c")
    np.testing.assert_allclose(solver.get_outputs()["D"], D_best, atol=1e-5)
    solver.set(x=np.zeros(N_GAME), D=np.zeros((N_GAME, N_GAME)))
    in_python = solver.solve(max_iter=50, loop="python")
    assert in_python.success and in_c.success
    assert in_python.iterations == in_c.iterations
    np.testing.assert_allclose(solver.get_outputs()["x"], x_best, atol=1e-5)
    x_best, y_best = _ball_equilibrium()
    solver = _ball_game("c", tmp_path, "plain", affine_step, coupled=False)
    in_c = solver.solve(max_iter=50, loop="c")
    np.testing.assert_allclose(solver.get_outputs()["y"], y_best, atol=1e-5)
    solver.set(x=np.zeros(N_GAME), y=np.zeros(N_GAME))
    in_python = solver.solve(max_iter=50, loop="python")
    assert in_python.success and in_c.success
    assert in_python.iterations == in_c.iterations
    np.testing.assert_allclose(solver.get_outputs()["x"], x_best, atol=1e-5)
