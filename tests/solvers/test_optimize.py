"""Interior-point solver: ports of TensCalc's examples ``sls.m``, ``slseq.m`` and ``mls.m`` (reduced
sizes), checked against SciPy and closed forms on both backends.
"""

from __future__ import annotations

import importlib.util
import shutil

import numpy as np
import pytest
import scipy.optimize

import pytenscalc as tc
from pytenscalc.codegen.backends.python import VALUE_FORMATS

# the Python backend's value formats, the JAX backend and the C backend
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
QUIET = tc.OptimizeOptions(verbose_level=0)

N, n = 40, 8
RNG = np.random.default_rng(0)
A0 = RNG.random((N, n))
b0 = RNG.random(N)
x0 = 0.02 * RNG.random(n)
A = tc.variable("A", N, n)
b = tc.variable("b", N)
x = tc.variable("x", n)
J = tc.norm2(A @ x - b) / N


def _solver(backend: str, tmp_path, name: str, **kwargs) -> object:
    kwargs.setdefault("options", QUIET)
    folder = tmp_path if backend.startswith("c") else None
    solver_class = tc.optimize(backend=backend, classname=name, folder=folder, **kwargs)
    return solver_class()


def _least_squares() -> np.ndarray:
    solution, *_ = np.linalg.lstsq(A0, b0, rcond=None)
    return solution


@pytest.mark.parametrize("backend", BACKENDS)
def test_sls_unconstrained(backend, tmp_path):
    solver = _solver(
        backend, tmp_path, "sls_u", objective=J, variables=[x], parameters=[A, b],
        outputs={"J": J, "x": x},
    )  # fmt: skip
    solver.set_A(A0)
    solver.set_b(b0)
    solver.set_x(x0)
    result = solver.solve(max_iter=30)
    assert result.status == 0
    outputs = solver.get_outputs()
    np.testing.assert_allclose(outputs["x"], _least_squares(), atol=1e-7)
    # solving again restarts from the same initial values
    again = solver.solve(max_iter=30)
    assert again.iterations == result.iterations
    # set several values at once
    solver.set(A=2 * A0, b=2 * b0, x=x0)
    assert solver.solve(max_iter=30).status == tc.Status.SUCCESS
    np.testing.assert_allclose(solver.get_outputs()["x"], _least_squares(), atol=1e-7)
    with pytest.raises(TypeError, match="'y' is not a parameter or variable"):
        solver.set(y=x0)
    with pytest.raises(TypeError, match="'_mu' is not"):
        solver.set(_mu=1.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_sls_slack_variable(backend, tmp_path):
    v = tc.variable("v")
    solver = _solver(
        backend, tmp_path, "sls_s", objective=v, variables=[x, v], constraints=[v >= J],
        parameters=[A, b], outputs={"J": J, "x": x},
    )  # fmt: skip
    solver.set_A(A0)
    solver.set_b(b0)
    solver.set_x(x0)
    solver.set_v(np.linalg.norm(A0 @ x0 - b0) ** 2 / N + 1)
    result = solver.solve(max_iter=30)
    assert result.status == 0
    np.testing.assert_allclose(solver.get_outputs()["x"], _least_squares(), atol=1e-5)


@pytest.mark.parametrize("skip_affine", [True, False])
@pytest.mark.parametrize("backend", BACKENDS)
def test_sls_box_constraints(backend, skip_affine, tmp_path):
    if backend == "jax" and not skip_affine:
        pytest.skip("the JAX loop has no affine step")
    lambda1 = tc.variable("lambda1_", n)
    lambda2 = tc.variable("lambda2_", n)
    solver = _solver(
        backend, tmp_path, "sls_c", objective=J, variables=[x], constraints=[x >= 0, x <= 0.05],
        parameters=[A, b], outputs={"J": J, "x": x, "lambda1": lambda1, "lambda2": lambda2,
        "gradient": tc.gradient(J, x)},
        options=tc.OptimizeOptions(
            verbose_level=0, scale_inequalities=False, skip_affine=skip_affine
        ),
    )  # fmt: skip
    solver.set_A(A0)
    solver.set_b(b0)
    solver.set_x(x0)
    result = solver.solve(max_iter=30)
    assert result.status == 0
    outputs = solver.get_outputs()
    reference = scipy.optimize.lsq_linear(A0, b0, bounds=(0, 0.05), tol=1e-12)
    np.testing.assert_allclose(outputs["x"], reference.x, atol=1e-4)
    assert outputs["J"] == pytest.approx(np.sum((A0 @ reference.x - b0) ** 2) / N, abs=1e-5)
    # KKT: gradient of J = lambda1 - lambda2, with nonnegative duals
    np.testing.assert_allclose(
        outputs["gradient"], outputs["lambda1"] - outputs["lambda2"], atol=1e-4
    )
    assert np.all(outputs["lambda1"] > 0) and np.all(outputs["lambda2"] > 0)


# slseq.m: least squares with linear equality constraints
m = 3
C0 = RNG.random((m, n))
d0 = RNG.random(m)
C = tc.variable("C", m, n)
d = tc.variable("d", m)


def _equality_constrained() -> tuple[np.ndarray, np.ndarray]:
    """Solution and duals of min |A x - b|^2 / N subject to C x = d."""
    kkt = np.block([[2 * A0.T @ A0 / N, C0.T], [C0, np.zeros((m, m))]])
    solution = np.linalg.solve(kkt, np.concatenate([2 * A0.T @ b0 / N, d0]))
    return solution[:n], solution[n:]


@pytest.mark.parametrize("backend", BACKENDS)
def test_slseq_equality_constraints(backend, tmp_path):
    nu1 = tc.variable("nu1_", m)
    solver = _solver(
        backend, tmp_path, "slseq", objective=J, variables=[x], constraints=[C @ x == d],
        parameters=[A, b, C, d], outputs={"x": x, "nu1": nu1, "mu": tc.variable("mu_")},
    )  # fmt: skip
    solver.set_A(A0)
    solver.set_b(b0)
    solver.set_C(C0)
    solver.set_d(d0)
    solver.set_x(x0)
    result = solver.solve(max_iter=100)
    assert result.status == 0
    outputs = solver.get_outputs()
    solution, duals = _equality_constrained()
    np.testing.assert_allclose(outputs["x"], solution, atol=1e-5)
    # L = J + nu' (C x - d)
    np.testing.assert_allclose(outputs["nu1"], duals, atol=1e-4)
    assert outputs["mu"] == 0


y = tc.variable("y")
# name -> (objective, variables, constraints, check_inertia, expected status)
INERTIA_CASES = {
    "maximum": (y**4 / 4 - y**2 / 2, [y], [], True, tc.Status.WRONG_INERTIA),
    "maximum, unchecked": (y**4 / 4 - y**2 / 2, [y], [], False, tc.Status.SUCCESS),
    "minimum": (y**4 / 4 + y**2 / 2, [y], [], True, tc.Status.SUCCESS),
    "box": (J, [x], [x >= 0, x <= 0.05], True, tc.Status.SUCCESS),
    "equality": (J, [x], [C @ x == d], True, tc.Status.SUCCESS),
}


@pytest.mark.parametrize("case", list(INERTIA_CASES))
@pytest.mark.parametrize("backend", BACKENDS)
def test_check_inertia(backend, case, tmp_path):
    """``check_inertia``: from ``y = 0``, where the gradient is 0, the solver stops at once; with
    the check, the local maximum of ``y^4/4 - y^2/2`` is ``WRONG_INERTIA`` and the minimum of
    ``y^4/4 + y^2/2`` a success, without it both are a success (TensCalc). The convex least
    squares with bounds or equalities pass the check (not in TensCalc)."""
    objective, variables, constraints, check, status = INERTIA_CASES[case]
    solver = _solver(
        backend, tmp_path, f"inertia_{case.replace(', ', '_')}", objective=objective,
        variables=variables, constraints=constraints, parameters=[A, b, C, d],
        options=tc.OptimizeOptions(verbose_level=0, check_inertia=check),
    )  # fmt: skip
    solver.set(A=A0, b=b0, C=C0, d=d0)
    if variables[0] is y:
        solver.set_y(0.0)
    else:
        solver.set_x(x0)
    assert solver.solve(max_iter=100).status == status


@pytest.mark.parametrize("skip_affine", [True, False])
@pytest.mark.parametrize("backend", BACKENDS)
def test_simplex_projection(backend, skip_affine, tmp_path):
    """Equalities and inequalities: Euclidean projection onto the probability simplex."""
    if backend == "jax" and not skip_affine:
        pytest.skip("the JAX loop has no affine step")
    c = tc.variable("c", n)
    c0 = np.array([0.9, -0.3, 0.4, 0.1, 1.2, -1.0, 0.0, 0.3])
    solver = _solver(
        backend, tmp_path, "simplex", objective=tc.norm2(x - c), variables=[x],
        constraints=[tc.sum(x) == 1, x >= 0], parameters=[c], outputs={"x": x},
        options=tc.OptimizeOptions(verbose_level=0, skip_affine=skip_affine),
    )  # fmt: skip
    solver.set_c(c0)
    solver.set_x(np.full(n, 1 / n))
    result = solver.solve()
    assert result.status == 0
    # closed form: x = max(c - t, 0) with sum(x) = 1
    t = scipy.optimize.brentq(lambda t: np.maximum(c0 - t, 0).sum() - 1, -10, 10)
    np.testing.assert_allclose(solver.get_outputs()["x"], np.maximum(c0 - t, 0), atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_start_on_boundary(backend, tmp_path):
    """A start on an inequality's boundary, or outside it, returns VIOLATED_CONSTRAINTS at once."""
    c = tc.variable("c", n)
    solver = _solver(
        backend, tmp_path, "boundary", objective=tc.norm2(x - c), variables=[x],
        constraints=[tc.sum(x) == 1, x >= 0], parameters=[c], outputs={"x": x},
    )  # fmt: skip
    solver.set_c(np.zeros(n))
    for start in (np.zeros(n), np.full(n, -0.1)):
        solver.set_x(start)
        with np.errstate(all="raise"):
            result = solver.solve()
        assert result.status == tc.Status.VIOLATED_CONSTRAINTS
        assert result.iterations == 0


@pytest.mark.parametrize("backend", BACKENDS)
def test_mls_matrix_variable(backend, tmp_path):
    rows, columns, outputs_count = 30, 5, 3
    rng = np.random.default_rng(1)
    A1, B1 = rng.random((rows, columns)), rng.random((rows, outputs_count))
    X0 = 0.025 + 0.02 * rng.random((columns, outputs_count))
    Am = tc.variable("A", rows, columns)
    Bm = tc.variable("B", rows, outputs_count)
    X = tc.variable("X", columns, outputs_count)
    cost = tc.norm2(Am @ X - Bm) / rows
    solver = _solver(
        backend, tmp_path, "mls", objective=cost, variables=[X], constraints=[X >= 0, X <= 0.05],
        parameters=[Am, Bm], outputs={"X": X},
    )  # fmt: skip
    solver.set_A(A1)
    solver.set_B(B1)
    solver.set_X(X0)
    result = solver.solve(max_iter=100)
    assert result.status == 0
    reference = np.stack(
        [
            scipy.optimize.lsq_linear(A1, B1[:, j], bounds=(0, 0.05), tol=1e-12).x
            for j in range(outputs_count)
        ],
        axis=1,
    )
    np.testing.assert_allclose(solver.get_outputs()["X"], reference, atol=1e-4)


def test_solver_outputs_and_status(tmp_path):
    hess = tc.variable("Hess_", n + 2 * n, n + 2 * n)
    solver = _solver(
        "python", tmp_path, "outputs", objective=J, variables=[x],
        constraints=[x >= 0, x <= 0.05], parameters=[A, b],
        outputs={"Hess": hess, "u": tc.variable("u_", n), "F": tc.variable("F_", 2 * n)},
    )  # fmt: skip
    solver.set_A(A0)
    solver.set_b(b0)
    solver.set_x(x0)
    result = solver.solve(max_iter=2)
    # gap and barrier parameter still too large
    assert result.status == tc.Status.MAX_ITERATIONS | tc.Status.LARGE_GAP | tc.Status.LARGE_BARRIER
    assert result.status == 8 | 64 | 128
    assert result.iterations == 2
    outputs = solver.get_outputs()
    np.testing.assert_allclose(outputs["Hess"], outputs["Hess"].T, atol=1e-12)
    np.testing.assert_allclose(
        outputs["F"], np.concatenate([outputs["u"], 0.05 - outputs["u"]]), atol=1e-12
    )


def test_optimize_errors():
    with pytest.raises(ValueError, match="scalar"):
        tc.optimize(A @ x, [x], parameters=[A])
    with pytest.raises(ValueError, match="reserved"):
        tc.optimize(tc.norm2(tc.variable("y_", 2)), [tc.variable("y_", 2)])
    with pytest.raises(ValueError, match="neither set nor a solver placeholder"):
        tc.optimize(J, [x], parameters=[A, b], outputs={"z": tc.variable("zz_", 2)})
    with pytest.raises(ValueError, match="shape"):
        tc.optimize(J, [x], parameters=[A, b], outputs={"H": tc.variable("Hess_", 2, 2)})
    with pytest.raises(NotImplementedError):
        tc.OptimizeOptions(smaller_newton_matrix=True)


@pytest.mark.parametrize("use_inertia", [False, True])
@pytest.mark.parametrize("backend", BACKENDS)
def test_rosenbrock_nonconvex(backend, use_inertia, tmp_path):
    z = tc.variable("z", 2)
    cost = (1 - z[0]) ** 2 + 100 * (z[1] - z[0] ** 2) ** 2
    solver = _solver(
        backend, tmp_path, "rosenbrock", objective=cost, variables=[z], outputs={"z": z},
        options=tc.OptimizeOptions(verbose_level=0, use_inertia=use_inertia),
    )  # fmt: skip
    solver.set_z([-1.2, 1.0])
    result = solver.solve()
    assert result.status == 0
    np.testing.assert_allclose(solver.get_outputs()["z"], [1.0, 1.0], atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_scaling_is_transparent(backend, tmp_path):
    """The outputs, duals included, are those of the problem as written, whatever the scaling.

    The problem: min |x - c|^2 subject to sum(x) == 1, x >= 0 and x0 + 2 x1 <= 0.8, with x1 >= 0
    and the last inequality active at the solution. The solver scales the cost and the inequalities, which
    changes its own duals, but not the outputs.
    """
    m = 3
    c = tc.variable("c", m)
    x = tc.variable("x", m)
    J = tc.norm2(x - c)
    weights = np.array([1.0, 2.0, 0.0])
    placeholders = {
        "lambda1": tc.variable("lambda1_", m),
        "lambda2": tc.variable("lambda2_"),
        "nu1": tc.variable("nu1_"),
        "F": tc.variable("F_", m + 1),
        "G": tc.variable("G_", 1),
        "lambda": tc.variable("lambda_", m + 1),
        "nu": tc.variable("nu_", 1),
        "mu": tc.variable("mu_"),
        "Lf_u": tc.variable("Lf_u_", m),
    }
    c0 = np.array([0.9, 0.6, -0.5])
    results = []
    for scale_cost in (0.0, 0.1, 100.0):
        for scale_inequalities in (False, True):
            options = tc.OptimizeOptions(
                verbose_level=0,
                scale_cost=scale_cost,
                scale_inequalities=scale_inequalities,
                grad_tolerance=1e-10,
                desired_duality_gap=1e-10,
            )
            name = f"scaling_{len(results)}"
            solver = _solver(
                backend, tmp_path, name, objective=J, variables=[x],
                constraints=[tc.sum(x) == 1, x >= 0, x[0] + 2 * x[1] <= 0.8], parameters=[c],
                outputs={"x": x, "J": J, **placeholders}, options=options,
            )  # fmt: skip
            solver.set_c(c0)
            solver.set_x(np.array([0.2, 0.2, 0.6]))  # strictly inside the inequalities
            result = solver.solve(max_iter=100)
            assert result.status == 0, (scale_cost, scale_inequalities)
            outputs = solver.get_outputs()
            x1, lambda1, lambda2, nu1 = (outputs[k] for k in ("x", "lambda1", "lambda2", "nu1"))
            # the outputs of each solve are consistent with the problem as written
            np.testing.assert_allclose(outputs["F"], np.r_[x1, 0.8 - weights @ x1], atol=1e-12)
            np.testing.assert_allclose(outputs["G"], [x1.sum() - 1], atol=1e-12)
            np.testing.assert_allclose(outputs["lambda"], np.r_[lambda1, lambda2], atol=1e-12)
            np.testing.assert_allclose(outputs["nu"], [nu1], atol=1e-12)
            # stationarity of the Lagrangian f - lambda'F + nu'G, computed here and by the solver
            stationarity = 2 * (x1 - c0) - lambda1 + lambda2 * weights + nu1
            np.testing.assert_allclose(stationarity, 0, atol=1e-7)
            np.testing.assert_allclose(outputs["Lf_u"], stationarity, atol=1e-10)
            # complementarity: lambda F = mu for each inequality, at the barrier parameter mu, up
            # to the duality gap's tolerance (exact only after a full step: the JAX backend's
            # last step, with rounding of its own, is 0.99 when unscaled)
            np.testing.assert_allclose(
                outputs["lambda"] * outputs["F"], outputs["mu"], rtol=1e-6, atol=1e-10
            )
            results.append(outputs)
    # and agree across the scalings, up to the solver's tolerance
    expected = results[0]
    # closed form, from the KKT conditions
    np.testing.assert_allclose(expected["x"], [0.8, 0, 0.2], atol=1e-7)
    np.testing.assert_allclose(expected["lambda1"], [0, 0.6, 0], atol=1e-7)
    np.testing.assert_allclose(expected["lambda2"], 1.6, atol=1e-7)
    np.testing.assert_allclose(expected["nu1"], -1.4, atol=1e-7)
    for outputs in results:
        np.testing.assert_allclose(outputs["x"], expected["x"], atol=1e-7)
        for key in ("J", "lambda1", "lambda2", "nu1", "F", "G", "lambda", "nu"):
            np.testing.assert_allclose(outputs[key], expected[key], atol=1e-6, err_msg=key)
