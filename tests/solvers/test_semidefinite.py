"""Optimizations with matrix inequalities (``matrix_ge``, ``matrix_le``): the log-det barrier of
:mod:`pytenscalc.solvers.ipm_build`, checked against numpy and SciPy on every backend."""

from __future__ import annotations

import importlib.util
import shutil

import numpy as np
import pytest
import scipy.linalg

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
    assert result.status == tc.Status.SUCCESS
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
    assert in_python.status == in_c.status == tc.Status.SUCCESS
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
    assert result.status == tc.Status.SUCCESS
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
        backend, tmp_path, "sdp_lyap", objective=tc.trace(P) + tc.norm2(P - P.T), variables=[P],
        constraints=[tc.matrix_le(Ah.T @ P + P @ Ah + tc.eye(k, k), tc.zeros(k, k)),
                     tc.trace(P) <= 1e3],
        parameters=[Ah], outputs={"P": P},
    )  # fmt: skip
    expected = scipy.linalg.solve_continuous_lyapunov(Ah0.T, -np.eye(k))
    solver.set(Ah=Ah0, P=2 * expected)  # A'P + PA + I = -I there
    result = solver.solve(max_iter=50)
    assert result.status == tc.Status.SUCCESS
    np.testing.assert_allclose(solver.get_outputs()["P"], expected, atol=1e-5)


def test_infeasible_start():
    solver = _largest_eigenvalue("python", None)
    solver.set_t(np.linalg.eigvalsh(A0)[-1] - 0.1)
    assert solver.solve(max_iter=50).status == tc.Status.VIOLATED_CONSTRAINTS


def test_matrix_inequality_errors():
    eig = {"objective": t, "variables": [t], "constraints": [tc.matrix_ge(t * tc.eye(K, K), A)]}
    eig["parameters"] = [A]
    with pytest.raises(NotImplementedError, match="skip_affine=True"):
        tc.optimize(**eig, options=tc.OptimizeOptions(skip_affine=False), cache=False)
    with pytest.raises(NotImplementedError, match="coupled_alphas=True"):
        tc.optimize(**eig, options=tc.OptimizeOptions(coupled_alphas=False), cache=False)
    with pytest.raises(ValueError, match="square matrix"):
        tc.optimize(
            objective=t, variables=[t], constraints=[tc.matrix_ge(t * tc.ones(K, 2), A[:, :2])],
            parameters=[A], cache=False,
        )  # fmt: skip
    x = tc.variable("x", 2)
    y = tc.variable("y", 2)
    with pytest.raises(NotImplementedError, match="minmax does not accept matrix inequalities"):
        tc.minmax(
            objective=tc.norm2(x) - tc.norm2(y), min_variables=[x], max_variables=[y],
            min_constraints=[tc.matrix_ge(tc.diag(x), tc.zeros(2, 2))], cache=False,
        )  # fmt: skip
