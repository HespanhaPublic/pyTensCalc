"""Structured matrices in the solvers: only their free entries are unknowns, start values are the
free entries or full matrices, and the solutions match the known ones."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg
from test_optimize import BACKENDS

import pytenscalc as tc

N = 3
RNG = np.random.default_rng(7)
_M = RNG.standard_normal((N, N))
C0 = _M + _M.T  # symmetric target, shape: (N, N)
A0 = RNG.standard_normal((N, N)) / np.sqrt(N) - 2 * np.eye(N)  # Hurwitz, shape: (N, N)


def _folder(backend: str, tmp_path):
    return tmp_path if backend.startswith("c") else None


@pytest.mark.parametrize("backend", BACKENDS)
def test_optimize_lyapunov(backend: str, tmp_path) -> None:
    """``min trace(P)`` subject to ``A'P + PA + I <= 0``: the Lyapunov solution, with ``N (N + 1)
    / 2`` unknowns and no penalty on ``P - P'``."""
    if backend == "jax":
        pytest.skip("matrix inequalities need another backend")
    A = tc.variable("A", N, N)
    p, P = tc.symmetric("P", N)
    solver_class = tc.optimize(
        objective=tc.trace(P),
        variables=[p],
        constraints=[tc.matrix_le(A.T @ P + P @ A + tc.eye(N, N), tc.zeros(N, N))],
        parameters=[A],
        outputs={"P": P, "p": p},
        options=tc.OptimizeOptions(verbose_level=0),
        backend=backend,
        classname="symmetric_lyapunov",
        folder=_folder(backend, tmp_path),
    )
    assert solver_class.sizes[0] == N * (N + 1) // 2
    expected = scipy.linalg.solve_continuous_lyapunov(A0.T, -np.eye(N))  # shape: (N, N)
    solver = solver_class()
    solver.set(A=A0, P=2 * (expected + expected.T) / 2)
    result = solver.solve(max_iter=100)
    assert result.status == tc.Status.SUCCESS
    outputs = solver.get_outputs()
    P_value = outputs["P"]
    np.testing.assert_allclose(P_value, P_value.T, atol=0)
    np.testing.assert_allclose(P_value, expected, atol=1e-4)
    np.testing.assert_array_equal(outputs["p"], P_value[np.tril_indices(N)])
    with pytest.raises(ValueError, match="does not have its structure"):
        solver.set_P(_M)
    # the free entries as the start
    solver.set(P=2 * expected[np.tril_indices(N)])
    assert solver.solve(max_iter=100).status == tc.Status.SUCCESS


W0 = np.ones((N, N)) + np.eye(N)  # symmetric weights that couple every entry, shape: (N, N)


def _game_objective(X: tc.Expression, y: tc.Expression, C: tc.Expression) -> tc.Expression:
    """Convex in ``X``, concave in the scalar ``y``: ``|X - C|^2 + <W, X> y - y^2``."""
    return tc.norm2(X - C) + tc.sum(tc.constant(W0) * X) * y - y * y


def _game_solution() -> tuple[np.ndarray, float]:
    """The saddle of :func:`_game_objective`: ``y = <W, X> / 2`` and ``X = C - (y / 2) W``."""
    s = np.sum(W0 * C0) / (1 + np.sum(W0 * W0) / 4)  # <W, X> at the saddle
    y = s / 2
    return C0 - (y / 2) * W0, y


@pytest.mark.parametrize("backend", BACKENDS)
def test_minmax(backend: str, tmp_path) -> None:
    x, X = tc.symmetric("X", N)
    y = tc.variable("y")
    C = tc.variable("C", N, N)
    objective = _game_objective(X, y, C)
    solver_class = tc.minmax(
        objective, [x], [y], parameters=[C], outputs={"X": X, "y": y},
        options=tc.MinmaxOptions(verbose_level=0), backend=backend, classname="symmetric_minmax",
        folder=_folder(backend, tmp_path),
    )  # fmt: skip
    solver = solver_class()
    solver.set(C=C0, X=np.eye(N), y=0.0)
    result = solver.solve(max_iter=100)
    assert result.status == tc.Status.SUCCESS
    outputs = solver.get_outputs()
    X_expected, y_expected = _game_solution()
    np.testing.assert_allclose(outputs["X"], X_expected, atol=1e-5)
    np.testing.assert_allclose(outputs["y"], y_expected, atol=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_equilibrium(backend: str, tmp_path) -> None:
    x, X = tc.symmetric("X", N)
    y = tc.variable("y")
    C = tc.variable("C", N, N)
    objective = _game_objective(X, y, C)
    solver_class = tc.equilibrium(
        objective, -objective, [x], [y], parameters=[C], outputs={"X": X, "y": y},
        options=tc.EquilibriumOptions(verbose_level=0), backend=backend,
        classname="symmetric_equilibrium", folder=_folder(backend, tmp_path),
    )  # fmt: skip
    solver = solver_class()
    solver.set(C=C0, X=np.eye(N), y=0.0)
    result = solver.solve(max_iter=100)
    assert result.status == tc.Status.SUCCESS
    outputs = solver.get_outputs()
    X_expected, y_expected = _game_solution()
    np.testing.assert_allclose(outputs["X"], X_expected, atol=1e-5)
    np.testing.assert_allclose(outputs["y"], y_expected, atol=1e-5)
