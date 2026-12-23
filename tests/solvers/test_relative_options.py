"""The option ``relative_direction_error``: solutions on the three solvers, and the value it defines,
against numpy on the Newton matrix."""

from __future__ import annotations

import numpy as np
import pytest

import pytenscalc as tc

BACKENDS = ("python", "c")
N_VARIABLES, N_EQUALITIES = 5, 2


def _quadratic_program(backend: str, options: tc.OptimizeOptions, tmp_path, name: str) -> object:
    """``min |x - c|^2`` subject to ``1e3 A x = 1e3 b`` (equalities a thousand times larger than
    the cost) and ``x >= -10``, with the start set."""
    rng = np.random.default_rng(3)
    x = tc.variable("x", N_VARIABLES)
    c = tc.variable("c", N_VARIABLES)
    A = tc.variable("A", N_EQUALITIES, N_VARIABLES)
    b = tc.variable("b", N_EQUALITIES)
    outputs = {
        "x": x,
        "Hess": tc.variable(
            "Hess_", 2 * N_VARIABLES + N_EQUALITIES, 2 * N_VARIABLES + N_EQUALITIES
        ),
        "b_": tc.variable("b_", 2 * N_VARIABLES + N_EQUALITIES),
        "dx": tc.variable("dx_", 2 * N_VARIABLES + N_EQUALITIES),
        "add_eye_eq": tc.variable("addEye2HessianEq_"),
    }
    solver_class = tc.optimize(
        tc.sum_squares(x - c), [x], [1e3 * (A @ x) == 1e3 * b, x >= -10], parameters=[c, A, b],
        outputs=outputs, options=options, backend=backend, classname=name,
        folder=tmp_path if backend.startswith("c") else None,
    )  # fmt: skip
    solver = solver_class()
    solver.set(
        c=rng.standard_normal(N_VARIABLES),
        A=rng.standard_normal((N_EQUALITIES, N_VARIABLES)),
        b=rng.standard_normal(N_EQUALITIES),
        x=np.zeros(N_VARIABLES),
    )
    return solver


@pytest.mark.parametrize("relative_error", [False, True])
@pytest.mark.parametrize("backend", BACKENDS)
def test_optimize(backend, relative_error, tmp_path):
    """The solution is that of the equality-constrained least squares, the direction's error is that
    the option defines, and the equalities' block is minus the multiple."""
    options = tc.OptimizeOptions(
        verbose_level=0,
        regularization="curvature",  # the default rule does not use the option
        relative_direction_error=relative_error,
    )
    name = f"relative_qp_{int(relative_error)}"
    solver = _quadratic_program(backend, options, tmp_path, name)
    rng = np.random.default_rng(3)
    c0 = rng.standard_normal(N_VARIABLES)
    A0 = rng.standard_normal((N_EQUALITIES, N_VARIABLES))
    b0 = rng.standard_normal(N_EQUALITIES)
    assert solver.solve(mu0=1.0, max_iter=50).success
    outputs = solver.get_outputs()
    kkt = np.block([[2 * np.eye(N_VARIABLES), A0.T], [A0, np.zeros((N_EQUALITIES,) * 2)]])
    solution = np.linalg.solve(kkt, np.concatenate([2 * c0, b0]))[:N_VARIABLES]
    assert solution.min() > -10  # the inequalities are inactive
    np.testing.assert_allclose(outputs["x"], solution, atol=1e-5)
    if backend != "python":
        return
    # the values at the last iterate, against numpy
    H, right, dx = outputs["Hess"], outputs["b_"], outputs["dx"]
    error = np.abs(H @ dx - right).max()
    if relative_error:
        error /= np.abs(np.abs(H) @ np.abs(dx)).max() + np.abs(right).max()
    assert solver._get_direction_error() == pytest.approx(error, rel=1e-6, abs=1e-300)
    rows = slice(N_VARIABLES, N_VARIABLES + N_EQUALITIES)
    np.testing.assert_allclose(np.diag(H[rows, rows]), -outputs["add_eye_eq"], rtol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_minmax(backend, tmp_path):
    """A min-max with equalities on both sides, with the relative error: the saddle point of
    its (linear) KKT conditions."""
    n, m = 4, 3
    rng = np.random.default_rng(6)
    c0, B0 = rng.standard_normal(n), rng.standard_normal((n, m))
    u = tc.variable("u", n)
    d = tc.variable("d", m)
    c = tc.variable("c", n)
    B = tc.variable("B", n, m)
    options = tc.MinmaxOptions(
        verbose_level=0, regularization="inertia",
        relative_direction_error=True,
    )  # fmt: skip
    solver_class = tc.minmax(
        tc.sum_squares(u - c) + u @ B @ d - tc.sum_squares(d), [u], [d], [100 * tc.sum(u) == 100],
        [tc.sum(d) == 0], parameters=[c, B], outputs={"u": u, "d": d}, options=options,
        backend=backend, classname="relative_minmax",
        folder=tmp_path if backend.startswith("c") else None,
    )  # fmt: skip
    solver = solver_class()
    solver.set(c=c0, B=B0, u=np.full(n, 1 / n), d=np.zeros(m))
    assert solver.solve(max_iter=50).success
    outputs = solver.get_outputs()
    kkt = np.block(
        [
            [2 * np.eye(n), B0, np.ones((n, 1)), np.zeros((n, 1))],
            [B0.T, -2 * np.eye(m), np.zeros((m, 1)), np.ones((m, 1))],
            [np.ones((1, n)), np.zeros((1, m + 2))],
            [np.zeros((1, n)), np.ones((1, m)), np.zeros((1, 2))],
        ]
    )
    solution = np.linalg.solve(kkt, np.concatenate([2 * c0, np.zeros(m), [1, 0]]))
    np.testing.assert_allclose(outputs["u"], solution[:n], atol=1e-6)
    np.testing.assert_allclose(outputs["d"], solution[n : n + m], atol=1e-6)


@pytest.mark.filterwarnings("ignore::pytenscalc.solvers.equilibrium_solver.ZeroSumWarning")
@pytest.mark.parametrize("backend", BACKENDS)
def test_equilibrium(backend, tmp_path):
    """The equilibrium solver with the relative error of the direction: the value of a matrix
    game equals that of the default."""
    rows, columns = 6, 4
    A0 = np.random.default_rng(0).random((rows, columns))
    A = tc.variable("A", rows, columns)
    u = tc.variable("u", rows)
    d = tc.variable("d", columns)
    values = []
    for relative in (False, True):
        options = tc.EquilibriumOptions(verbose_level=0, relative_direction_error=relative)
        solver_class = tc.equilibrium(
            objective1=u @ A @ d, objective2=-(u @ A @ d), variables1=[u], variables2=[d],
            constraints1=[tc.sum(u) == 1, u >= 0], constraints2=[tc.sum(d) == 1, d >= 0],
            parameters=[A], outputs={"J": u @ A @ d}, options=options, backend=backend,
            classname=f"relative_game_{int(relative)}",
            folder=tmp_path / str(relative) if backend.startswith("c") else None,
        )  # fmt: skip
        solver = solver_class()
        solver.set(A=A0, u=np.full(rows, 1 / rows), d=np.full(columns, 1 / columns))
        assert solver.solve(mu0=1.0, max_iter=30).success
        values.append(float(solver.get_outputs()["J"]))
    assert values[1] == pytest.approx(values[0], abs=1e-6)
