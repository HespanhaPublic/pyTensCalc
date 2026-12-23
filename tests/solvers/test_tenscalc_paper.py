"""The examples of the TensCalc paper (``examples/tenscalc_paper``), at small sizes, on every
backend: each solution checked against SciPy (the convex problems), against SciPy started from the
solution (the nonconvex ones: no better local point nearby), or by each player's best response
(the min-max MPC-MHE).
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.optimize
from test_optimize import BACKENDS

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "tenscalc_paper"))
import common
import hougen_watson
import lasso
import localization
import lqr_sparsity
import mpc_arx
import mpcmhe_arx
import mpcmhe_arx_minmax
import svm

SLSQP_OPTIONS = {"ftol": 1e-14, "maxiter": 2000}
# the backends on which the small SVM met a zero pivot (test_svm_zero_pivots)
SVM_ZERO_PIVOT_BACKENDS = ("c", "c-blocks", "python-sparse")


def _solve(module, backend: str, tmp_path, N: int, seed: int = 0, **build_keywords):
    """Build the example's solver, set an instance, solve it, and return the outputs and data."""
    if backend == "jax" and not module.OPTIONS.affine_step:
        pytest.skip("the JAX loop has no affine step")
    folder = tmp_path if backend.startswith("c") else None
    solver = module.build(N, backend=backend, folder=folder, **build_keywords)()
    module.set_fixed(solver)
    data = module.set_instance(solver, np.random.default_rng(seed), N)
    keywords = {"mu0": 1.0, "max_iter": 100}
    if getattr(module, "INITIAL_REGULARIZATION", None) is not None:
        keywords["initial_regularization"] = module.INITIAL_REGULARIZATION
    result = solver.solve(**keywords)
    assert result.success, result.message
    outputs = {name: np.asarray(value) for name, value in solver.get_outputs().items()}
    return outputs, data


def test_paper_sizes():
    assert common.PAPER_SIZES == [10, 25, 63, 158, 398, 1000]


@pytest.mark.parametrize("backend", BACKENDS)
def test_lasso(backend, tmp_path):
    N, K = 12, lasso.FEATURES
    outputs, data = _solve(lasso, backend, tmp_path, N)
    X, y = data["X"], data["y"]
    reference = scipy.optimize.minimize(
        lambda z: np.sum((y - X @ z[:K]) ** 2),
        np.concatenate([np.zeros(K), np.ones(K) / K]),
        jac=lambda z: np.concatenate([-2 * X.T @ (y - X @ z[:K]), np.zeros(K)]),
        method="SLSQP",
        constraints=[
            {"type": "ineq", "fun": lambda z: z[K:] - z[:K]},
            {"type": "ineq", "fun": lambda z: z[K:] + z[:K]},
            {"type": "ineq", "fun": lambda z: lasso.LAMBDA - np.sum(z[K:])},
        ],
        options=SLSQP_OPTIONS,
    )
    # SLSQP may end with "positive directional derivative" at the solution: compare the values
    assert outputs["J"] == pytest.approx(reference.fun, rel=1e-4)
    np.testing.assert_allclose(outputs["beta"], reference.x[:K], atol=1e-3)
    assert np.sum(np.abs(outputs["beta"])) <= lasso.LAMBDA + 1e-6


@pytest.mark.parametrize("backend", BACKENDS)
def test_svm(backend, tmp_path):
    _check_svm(backend, tmp_path, 25)


@pytest.mark.parametrize("N", [10, 12])
@pytest.mark.parametrize(
    "backend", [b for b in BACKENDS if getattr(b, "values", (b,))[0] in SVM_ZERO_PIVOT_BACKENDS]
)
def test_svm_zero_pivots(backend, N, tmp_path):
    """For N <= K = 20, with no multiple of the identity (the paper's options), the minimum degree
    and stage orderings pivoted on a zero diagonal entry before it was filled (the cost is linear
    in ``b`` and ``zeta``): "ldl needs pivoting" on ``c``, failed solves on ``c-blocks`` and
    ``python-sparse`` (QDLDL's own ordering). Such pivots now come after their fill."""
    _check_svm(backend, tmp_path, N)


def _check_svm(backend: str, tmp_path, N: int) -> None:
    """Solve the SVM of ``N`` samples and compare it with SLSQP."""
    K = svm.FEATURES
    outputs, data = _solve(svm, backend, tmp_path, N)
    X, y = data["X"], data["y"]

    # zeta eliminated: zeta_i = max(0, 1 - y_i (beta . x_i + b)), the hinge loss; SLSQP on the
    # epigraph form in (beta, b, zeta)
    def cost(z: np.ndarray) -> float:
        return np.sum(z[K + 1 :]) / N + svm.LAMBDA * z[:K] @ z[:K]

    reference = scipy.optimize.minimize(
        cost,
        np.concatenate([np.zeros(K + 1), 2 * np.ones(N)]),
        method="SLSQP",
        constraints=[
            {"type": "ineq", "fun": lambda z: y * (X @ z[:K] + z[K]) - 1 + z[K + 1 :]},
            {"type": "ineq", "fun": lambda z: z[K + 1 :]},
        ],
        options=SLSQP_OPTIONS,
    )
    # SLSQP may end with "positive directional derivative" at the solution: compare the values
    assert outputs["J"] == pytest.approx(reference.fun, rel=1e-4)
    np.testing.assert_allclose(outputs["beta"], reference.x[:K], atol=1e-3)


@pytest.mark.parametrize("backend", BACKENDS)
def test_hougen_watson(backend, tmp_path):
    """Nonconvex: no better point near the solution, and the parameters close to the truth (the
    noise is 0.01)."""
    N = 12
    outputs, data = _solve(hougen_watson, backend, tmp_path, N)
    tilde_abc, tilde_y = data["tilde_abc"], data["tilde_y"]
    bounds = hougen_watson.BETA_BOUNDS

    # y eliminated through the model
    def cost(z: np.ndarray) -> float:
        abc = z[: 3 * N].reshape(N, 3)
        y = hougen_watson.model_output(abc, z[3 * N :])
        return np.sum((tilde_y - y) ** 2) + hougen_watson.LAMBDA * np.sum((tilde_abc - abc) ** 2)

    start = np.concatenate([outputs["abc"].ravel(), outputs["beta"]])
    assert outputs["J"] == pytest.approx(cost(start), abs=1e-8)
    reference = scipy.optimize.minimize(
        cost,
        start,
        method="L-BFGS-B",
        bounds=[(None, None)] * (3 * N) + [tuple(row) for row in bounds],
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 10000},
    )
    # the cost is about 4e-5 (noise 0.01): compare at the solver's duality gap, 1e-5
    assert outputs["J"] <= reference.fun + 1e-5
    np.testing.assert_allclose(outputs["y"], hougen_watson.model_output(outputs["abc"], outputs["beta"]), atol=1e-4)  # fmt: skip
    assert np.all(outputs["beta"] >= bounds[:, 0] - 1e-6)
    assert np.all(outputs["beta"] <= bounds[:, 1] + 1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_localization(backend, tmp_path):
    """Nonconvex: no better point near the solution, and the positions close to the truth."""
    N = 12
    outputs, data = _solve(localization, backend, tmp_path, N)
    tilde_d = data["tilde_d"]

    def cost(z: np.ndarray) -> float:
        p = z.reshape(3, N)
        a = np.diff(p, n=2, axis=1)
        d = localization.distances(p, localization.BEACONS)
        return np.sum((tilde_d - d) ** 2) + localization.LAMBDA * np.sum(a**2)

    p = outputs["p"]
    assert outputs["J"] == pytest.approx(cost(p.ravel()), rel=1e-10)
    box = localization.BOX
    reference = scipy.optimize.minimize(
        cost,
        p.ravel(),
        method="L-BFGS-B",
        bounds=[tuple(box[i]) for i in range(3) for _ in range(N)],
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 10000},
    )
    assert outputs["J"] <= reference.fun + 1e-6
    assert np.all(np.abs(p) <= 1 + 1e-6)
    # distance noise 0.1 against beacons about 3 away
    assert np.max(np.abs(p - data["p"])) < 0.3


@pytest.mark.parametrize("backend", BACKENDS)
def test_mpc_arx(backend, tmp_path):
    T, n = 12, mpc_arx.ORDER
    outputs, data = _solve(mpc_arx, backend, tmp_path, T)
    alpha, beta, u_past, y0 = data["alpha"], data["beta"], data["u_past"], data["y0"]

    # outputs eliminated through the model
    def outputs_of(u_future: np.ndarray) -> np.ndarray:
        return mpc_arx.arx_outputs(alpha, beta, y0, np.concatenate([u_past, u_future]), T)[n:]

    def cost(u_future: np.ndarray) -> float:
        y1 = outputs_of(u_future)
        return y1 @ y1 + mpc_arx.LAMBDA_U * u_future @ u_future

    reference = scipy.optimize.minimize(
        cost,
        np.zeros(T),
        method="L-BFGS-B",
        bounds=[(-mpc_arx.U_MAX, mpc_arx.U_MAX)] * T,
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 10000},
    )
    # L-BFGS-B may stop with an abnormal line search (status 2) at the precision of the rounding;
    # the value below checks the optimum
    assert reference.status in (0, 2)
    assert outputs["J"] == pytest.approx(reference.fun, rel=1e-4, abs=1e-6)
    np.testing.assert_allclose(outputs["u_future"], reference.x, atol=1e-3)
    np.testing.assert_allclose(outputs["y1"], outputs_of(outputs["u_future"]), atol=1e-4)


@pytest.mark.parametrize("module", [mpcmhe_arx, mpcmhe_arx_minmax], ids=["equilibrium", "minmax"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_mpcmhe_arx(backend, module, tmp_path):
    """A saddle point: each player's best response to the other's equilibrium values, for the
    equilibrium solver (as the paper) and the min-max solver."""
    N, n = 12, mpcmhe_arx.ORDER
    T = L = N
    outputs, data = _solve(module, backend, tmp_path, N)
    alpha, beta, u_past, tilde_y = data["alpha"], data["beta"], data["u_past"], data["tilde_y"]

    def all_outputs(u_future: np.ndarray, d: np.ndarray, y0: np.ndarray) -> np.ndarray:
        u = np.concatenate([u_past, u_future])
        return mpc_arx.arx_outputs(alpha, beta, y0, u, T + L - n, d)  # shape: (L + T,)

    def cost(u_future: np.ndarray, d: np.ndarray, y0: np.ndarray) -> float:
        y = all_outputs(u_future, d, y0)
        return (
            y[L:] @ y[L:]
            + mpcmhe_arx.LAMBDA_U * u_future @ u_future
            - mpcmhe_arx.LAMBDA_N * np.sum((y[:L] - tilde_y) ** 2)
            - mpcmhe_arx.LAMBDA_D * d @ d
        )

    u_star, d_star, y0_star = outputs["u_future"], outputs["d"], outputs["y0"]
    assert outputs["J"] == pytest.approx(cost(u_star, d_star, y0_star), abs=1e-6)
    np.testing.assert_allclose(
        np.concatenate([y0_star, outputs["y1"]]), all_outputs(u_star, d_star, y0_star), atol=1e-4
    )
    best_u = scipy.optimize.minimize(
        lambda u: cost(u, d_star, y0_star),
        np.zeros(T),
        method="L-BFGS-B",
        bounds=[(-mpcmhe_arx.U_MAX, mpcmhe_arx.U_MAX)] * T,
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 10000},
    )
    m = T + L - n  # number of disturbances
    best_d = scipy.optimize.minimize(
        lambda z: -cost(u_star, z[:m], z[m:]),
        np.concatenate([np.zeros(m), tilde_y[:n]]),
        method="SLSQP",
        bounds=[(-mpcmhe_arx.D_MAX, mpcmhe_arx.D_MAX)] * m + [(None, None)] * n,
        constraints=[
            {
                "type": "ineq",
                "fun": lambda z: (
                    mpcmhe_arx.N_MAX - np.abs(all_outputs(u_star, z[:m], z[m:])[:L] - tilde_y)
                ),
            }
        ],
        options=SLSQP_OPTIONS,
    )
    assert best_u.success  # SLSQP's flag is unreliable at the solution; compare the values
    # the interior point stops at a duality gap of about 1e-5
    assert outputs["J"] == pytest.approx(best_u.fun, abs=1e-4)
    assert outputs["J"] == pytest.approx(-best_d.fun, abs=1e-4)
    np.testing.assert_allclose(u_star, best_u.x, atol=1e-2)


@pytest.mark.parametrize("seed", range(3))
def test_mpcmhe_arx_minmax_matches_equilibrium(seed, tmp_path):
    """The min-max and equilibrium versions find the same saddle point of the same instance."""
    N = 12
    equilibrium, _ = _solve(mpcmhe_arx, "c", tmp_path / "equilibrium", N, seed)
    minmax, _ = _solve(mpcmhe_arx_minmax, "c", tmp_path / "minmax", N, seed)
    assert minmax["J"] == pytest.approx(equilibrium["J"], rel=1e-8)
    for name in ("u_future", "d", "y0", "y1"):
        np.testing.assert_allclose(minmax[name], equilibrium[name], atol=1e-6)


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
def test_mpcmhe_arx_lu_typical_instance(tmp_path):
    """The equilibrium version with LU on ``c``, its pivot order from a typical instance (another
    seed than the instance solved): the min-max version's saddle point."""
    N = 12
    lu, _ = _solve(mpcmhe_arx, "c", tmp_path / "lu", N, typical=mpcmhe_arx.typical_instance(N))
    minmax, _ = _solve(mpcmhe_arx_minmax, "c", tmp_path / "minmax", N)
    assert lu["J"] == pytest.approx(minmax["J"], rel=1e-8)
    for name in ("u_future", "d", "y0", "y1"):
        np.testing.assert_allclose(lu[name], minmax[name], atol=1e-6)


@pytest.mark.parametrize("formulation", lqr_sparsity.FORMULATIONS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_lqr_sparsity(backend, formulation, tmp_path):
    N = 15
    folder = tmp_path if backend.startswith("c") else None
    solver = lqr_sparsity.build(N, formulation, backend=backend, folder=folder)()
    lqr_sparsity.set_instance(solver, np.random.default_rng(0), N, formulation)
    keywords = {}
    if lqr_sparsity.INITIAL_REGULARIZATION[formulation] is not None:
        keywords["initial_regularization"] = lqr_sparsity.INITIAL_REGULARIZATION[formulation]
    if backend == "jax":  # the JAX loop has no affine step
        keywords["loop"] = "python"
    result = solver.solve(mu0=1.0, max_iter=100, **keywords)
    assert result.success, result.message
    outputs = {name: np.asarray(value) for name, value in solver.get_outputs().items()}
    u, x = lqr_sparsity.solution(N)
    np.testing.assert_allclose(outputs["u"], u, atol=1e-3)
    np.testing.assert_allclose(outputs["x"], x, atol=1e-3)
    assert outputs["J"] == pytest.approx(x @ x + u @ u, rel=1e-5)
