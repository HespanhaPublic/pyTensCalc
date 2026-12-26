"""Interior-point solver: ports of TensCalc's examples ``sls.m``, ``slseq.m`` and ``mls.m`` (reduced
sizes), checked against SciPy and closed forms on both backends.
"""

from __future__ import annotations

import importlib.util
import inspect
import re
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
J = tc.sum_squares(A @ x - b) / N


def available_backends() -> list[str]:
    """The backends that this computer can run."""
    names = [*VALUE_FORMATS]
    if importlib.util.find_spec("jax") is not None:
        names.append("jax")
    return names + (["c", "c-blocks"] if shutil.which("cc") else [])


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
    assert result.success
    outputs = solver.get_outputs()
    np.testing.assert_allclose(outputs["x"], _least_squares(), atol=1e-7)
    # solving again restarts from the same initial values
    again = solver.solve(max_iter=30)
    assert again.iterations == result.iterations
    # set several values at once
    solver.set(A=2 * A0, b=2 * b0, x=x0)
    assert solver.solve(max_iter=30).success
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
    assert result.success
    np.testing.assert_allclose(solver.get_outputs()["x"], _least_squares(), atol=1e-5)


@pytest.mark.parametrize("affine_step", [False, True])
@pytest.mark.parametrize("backend", BACKENDS)
def test_sls_box_constraints(backend, affine_step, tmp_path):
    if backend == "jax" and affine_step:
        pytest.skip("the JAX loop has no affine step")
    lambda1 = tc.variable("lambda1_", n)
    lambda2 = tc.variable("lambda2_", n)
    solver = _solver(
        backend, tmp_path, "sls_c", objective=J, variables=[x], constraints=[x >= 0, x <= 0.05],
        parameters=[A, b], outputs={"J": J, "x": x, "lambda1": lambda1, "lambda2": lambda2,
        "gradient": tc.gradient(J, x)},
        options=tc.OptimizeOptions(
            verbose_level=0, scale_inequalities=False, affine_step=affine_step
        ),
    )  # fmt: skip
    solver.set_A(A0)
    solver.set_b(b0)
    solver.set_x(x0)
    result = solver.solve(max_iter=30)
    assert result.success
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
    assert result.success
    outputs = solver.get_outputs()
    solution, duals = _equality_constrained()
    np.testing.assert_allclose(outputs["x"], solution, atol=1e-5)
    # L = J + nu' (C x - d)
    np.testing.assert_allclose(outputs["nu1"], duals, atol=1e-4)
    assert outputs["mu"] == 0


y = tc.variable("y")
# name -> (objective, variables, constraints, check_inertia, expected reason)
INERTIA_CASES = {
    "maximum": (y**4 / 4 - y**2 / 2, [y], [], True, tc.ExitReason.WRONG_INERTIA),
    "maximum, unchecked": (y**4 / 4 - y**2 / 2, [y], [], False, tc.ExitReason.SUCCESS),
    "minimum": (y**4 / 4 + y**2 / 2, [y], [], True, tc.ExitReason.SUCCESS),
    "box": (J, [x], [x >= 0, x <= 0.05], True, tc.ExitReason.SUCCESS),
    "equality": (J, [x], [C @ x == d], True, tc.ExitReason.SUCCESS),
}


@pytest.mark.parametrize("case", list(INERTIA_CASES))
@pytest.mark.parametrize("backend", BACKENDS)
def test_check_inertia(backend, case, tmp_path):
    """``check_inertia``: from ``y = 0``, where the gradient is 0, the solver stops at once; with
    the check, the local maximum of ``y^4/4 - y^2/2`` is ``WRONG_INERTIA`` and the minimum of
    ``y^4/4 + y^2/2`` a success, without it both are a success (TensCalc). The convex least
    squares with bounds or equalities pass the check (not in TensCalc)."""
    objective, variables, constraints, check, reason = INERTIA_CASES[case]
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
    assert solver.solve(max_iter=100).reason == reason


@pytest.mark.filterwarnings("ignore::pytenscalc.StructureWarning")
@pytest.mark.parametrize("regularization", ["inertia_refinement", "curvature"])
@pytest.mark.parametrize("curvature", [-0.1, 0.1])
@pytest.mark.parametrize("backend", BACKENDS)
def test_check_inertia_large_pivot(backend, curvature, regularization, tmp_path):
    """The equality on a variable without curvature gives a pivot of 1 / (the multiple of the
    identity) = 1e9, next to which the negative curvature of ``v[1]`` must not count as 0. The start is
    stationary, so the check reads the matrix before the rule has chosen a multiple."""
    v = tc.variable("v", 3)
    solver = _solver(
        backend, tmp_path, "inertia_large_pivot", objective=v[0] ** 2 + curvature * v[1] ** 2,
        variables=[v], constraints=[v[0] + v[2] == 0],
        options=tc.OptimizeOptions(verbose_level=0, regularization=regularization),
    )  # fmt: skip
    solver.set_v(np.zeros(3))
    expected = tc.ExitReason.SUCCESS if curvature > 0 else tc.ExitReason.WRONG_INERTIA
    assert solver.solve(max_iter=100).reason == expected


@pytest.mark.parametrize("affine_step", [False, True])
@pytest.mark.parametrize("backend", BACKENDS)
def test_simplex_projection(backend, affine_step, tmp_path):
    """Equalities and inequalities: Euclidean projection onto the probability simplex."""
    if backend == "jax" and affine_step:
        pytest.skip("the JAX loop has no affine step")
    c = tc.variable("c", n)
    c0 = np.array([0.9, -0.3, 0.4, 0.1, 1.2, -1.0, 0.0, 0.3])
    solver = _solver(
        backend, tmp_path, "simplex", objective=tc.sum_squares(x - c), variables=[x],
        constraints=[tc.sum(x) == 1, x >= 0], parameters=[c], outputs={"x": x},
        options=tc.OptimizeOptions(verbose_level=0, affine_step=affine_step),
    )  # fmt: skip
    solver.set_c(c0)
    solver.set_x(np.full(n, 1 / n))
    result = solver.solve()
    assert result.success
    # closed form: x = max(c - t, 0) with sum(x) = 1
    t = scipy.optimize.brentq(lambda t: np.maximum(c0 - t, 0).sum() - 1, -10, 10)
    np.testing.assert_allclose(solver.get_outputs()["x"], np.maximum(c0 - t, 0), atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_start_on_boundary(backend, tmp_path):
    """A start on an inequality's boundary, or outside it, returns VIOLATED_CONSTRAINTS at once."""
    c = tc.variable("c", n)
    solver = _solver(
        backend, tmp_path, "boundary", objective=tc.sum_squares(x - c), variables=[x],
        constraints=[tc.sum(x) == 1, x >= 0], parameters=[c], outputs={"x": x},
    )  # fmt: skip
    solver.set_c(np.zeros(n))
    for start in (np.zeros(n), np.full(n, -0.1)):
        solver.set_x(start)
        with np.errstate(all="raise"):
            result = solver.solve()
        assert result.reason == tc.ExitReason.VIOLATED_INEQUALITIES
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
    cost = tc.sum_squares(Am @ X - Bm) / rows
    solver = _solver(
        backend, tmp_path, "mls", objective=cost, variables=[X], constraints=[X >= 0, X <= 0.05],
        parameters=[Am, Bm], outputs={"X": X},
    )  # fmt: skip
    solver.set_A(A1)
    solver.set_B(B1)
    solver.set_X(X0)
    result = solver.solve(max_iter=100)
    assert result.success
    reference = np.stack(
        [
            scipy.optimize.lsq_linear(A1, B1[:, j], bounds=(0, 0.05), tol=1e-12).x
            for j in range(outputs_count)
        ],
        axis=1,
    )
    np.testing.assert_allclose(solver.get_outputs()["X"], reference, atol=1e-4)


def test_solver_outputs_and_result(tmp_path):
    hess = tc.variable("Hess_", n + 2 * n, n + 2 * n)
    solver = _solver(
        "python", tmp_path, "outputs", objective=J, variables=[x],
        options=tc.OptimizeOptions(verbose_level=0, affine_step=False),
        constraints=[x >= 0, x <= 0.05], parameters=[A, b],
        outputs={"Hess": hess, "u": tc.variable("u_", n), "F": tc.variable("F_", 2 * n)},
    )  # fmt: skip
    solver.set_A(A0)
    solver.set_b(b0)
    solver.set_x(x0)
    result = solver.solve(max_iter=2)
    # gap and barrier parameter still too large
    assert result.reason == tc.ExitReason.MAX_ITERATIONS and not result.success
    assert result.unmet == ("gap",) and result.gap > result.gap_tolerance
    assert result.equalities is None and result.regularization_max is None
    assert "gap" in result.message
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
        tc.optimize(tc.sum_squares(tc.variable("y_", 2)), [tc.variable("y_", 2)])
    with pytest.raises(ValueError, match="neither set nor a solver placeholder"):
        tc.optimize(J, [x], parameters=[A, b], outputs={"z": tc.variable("zz_", 2)})
    with pytest.raises(ValueError, match="shape"):
        tc.optimize(J, [x], parameters=[A, b], outputs={"H": tc.variable("Hess_", 2, 2)})
    with pytest.raises(ValueError, match="factorization must be one of"):
        tc.MinmaxOptions(factorization="normal_equations")


@pytest.mark.parametrize("regularization", ["curvature", "inertia"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_rosenbrock_nonconvex(backend, regularization, tmp_path):
    z = tc.variable("z", 2)
    cost = (1 - z[0]) ** 2 + 100 * (z[1] - z[0] ** 2) ** 2
    solver = _solver(
        backend, tmp_path, "rosenbrock", objective=cost, variables=[z], outputs={"z": z},
        options=tc.OptimizeOptions(verbose_level=0, regularization=regularization),
    )  # fmt: skip
    solver.set_z([-1.2, 1.0])
    result = solver.solve()
    assert result.success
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
    J = tc.sum_squares(x - c)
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
                gradient_tolerance=1e-10,
                gap_tolerance=1e-10,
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
            assert result.success, (scale_cost, scale_inequalities)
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


def _logarithmic_constraint(backend: str, **options):
    """``min x`` subject to ``log(x) >= -1``: the solution is ``exp(-1)``, and the constraint is
    NaN for ``x < 0``."""
    z = tc.variable("z")
    return tc.optimize(
        objective=z, variables=[z], constraints=[tc.log(z) >= -1], outputs={"z": z},
        options=tc.OptimizeOptions(verbose_level=0, **options), backend=backend,
        classname="LogarithmicConstraint", cache=False,
    )  # fmt: skip


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("same_step", [True, False])
@pytest.mark.parametrize("affine_step", [False, True])
@pytest.mark.parametrize(
    "backend",
    [
        "python",
        pytest.param(
            "c", marks=pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
        ),
    ],
)
def test_nan_in_the_line_search_shortens_the_step(
    backend: str, affine_step: bool, same_step: bool
) -> None:
    """A trial point where an inequality is NaN counts as outside (it stopped the solver)."""
    solver = _logarithmic_constraint(backend, affine_step=affine_step, same_step=same_step)()
    solver.set_z(5.0)
    assert solver.solve(max_iter=100).success
    np.testing.assert_allclose(solver.get_outputs()["z"], np.exp(-1), atol=1e-4)


def test_nan_at_the_smallest_step_stops_the_solver() -> None:
    """NaN at every trial point, as from a NaN direction, still stops the solver."""

    class AlwaysNaN(_logarithmic_constraint("python")):
        def _get_min_inequality(self) -> float:
            return np.nan

    solver = AlwaysNaN()
    solver.set_z(1.0)
    result = solver.solve(max_iter=100)
    assert result.reason == tc.ExitReason.NAN
    assert result.iterations == 0


def test_values_never_set_are_named() -> None:
    x = tc.variable("x", 2)
    a = tc.variable("a", 2)
    b = tc.variable("b", nonneg=True)
    solver = tc.optimize(
        tc.sum_squares(x - a),
        [x],
        [x >= b],
        parameters=[a, b],
        classname="NeverSet",
        backend="python",
    )()
    solver.set_a(np.ones(2))
    with pytest.raises(ValueError, match=r"no value was set for x, b: .*set\(x=\.\.\., b=\.\.\.\)"):
        solver.solve()
    solver.set(x=np.full(2, 3.0), b=0.5)
    assert solver.solve().success
    other = type(solver)()  # another instance has values of its own
    with pytest.raises(ValueError, match="no value was set for x, a, b"):
        other.solve()


@pytest.mark.parametrize("scale", [1.0, 1e-3])
@pytest.mark.parametrize("backend", BACKENDS)
def test_start_where_the_gradient_of_an_equality_is_zero(backend, scale, tmp_path) -> None:
    """The row of the equality in the Newton matrix is 0 at the start, and its multiple, scaled by
    that row, must not be 0 too, for the estimate of the multipliers and the Newton direction."""
    z = tc.variable("z", 2)
    solver = _solver(
        backend, tmp_path, "zero_gradient", objective=z[0] + 2 * z[1], variables=[z],
        constraints=[scale * tc.sum_squares(z) == scale], outputs={"z": z},
    )  # fmt: skip
    for start in (0.0, 1e-5, 1e-3):
        solver.set(z=np.full(2, start))
        assert solver.solve(max_iter=100).success
        np.testing.assert_allclose(
            solver.get_outputs()["z"], -np.array([1, 2]) / np.sqrt(5), atol=1e-4
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_scaled_cost_stops_at_the_optimum(backend, tmp_path) -> None:
    """With ``scale_cost``, the tolerance on the gradient is that of the problem as written. The cost
    starts far above its optimum and Newton's method converges to it only linearly, so a tolerance
    on the scaled gradient would stop the solver far from it."""
    size = 3
    w = tc.variable("w", size)
    solver = _solver(
        backend, tmp_path, "scaled_cost", objective=tc.tensor_sum((w - 1) ** 4) + 1, variables=[w],
        constraints=[], outputs={"w": w},
        options=tc.OptimizeOptions(verbose_level=0, scale_cost=1),
    )  # fmt: skip
    solver.set(w=np.full(size, 100.0))
    result = solver.solve(max_iter=200)
    assert result.success
    # the gradient of the problem as written is within its tolerance, 1e-4
    values = solver.get_outputs()["w"]
    assert np.max(np.abs(4 * (values - 1) ** 3)) <= 1.01e-4
    assert result.gradient <= result.gradient_tolerance < 1e-9


@pytest.mark.parametrize("backend", BACKENDS)
def test_scaled_cost_that_is_zero_at_the_start(backend, tmp_path) -> None:
    """No constant scales a cost of 0: the solver stops at once and says so."""
    solver = _solver(
        backend, tmp_path, "zero_cost", objective=tc.sum_squares(x), variables=[x],
        constraints=[x >= -1, tc.sum(x) == 0], outputs={"x": x},
        options=tc.OptimizeOptions(verbose_level=0, scale_cost=1),
    )  # fmt: skip
    solver.set(x=np.zeros(n))
    result = solver.solve()
    assert result.reason == tc.ExitReason.CANNOT_SCALE_COST and result.iterations == 0
    assert "scale_cost cannot scale the cost" in result.message
    solver.set(x=np.r_[0.5, -0.5, np.zeros(n - 2)])  # another start works
    assert solver.solve().success


def test_repeated_solve_reuses_what_depends_on_the_parameters(tmp_path) -> None:
    """A second solve starts from the start last set and does not compute ``a**2`` again; setting
    ``a`` does, even to the same value."""
    a, x = tc.variable("a"), tc.variable("x")
    solver_class = tc.optimize(
        a**2 * x**2 - x,
        [x],
        [x >= 0.1],
        parameters=[a],
        outputs={"x": x},
        options=QUIET,
        backend="python",
        folder=tmp_path,
    )
    solver = solver_class()
    groups = [name for name in dir(solver_class) if re.fullmatch(r"_group\d+", name)]
    # the groups that read a and no other value: only they compute a**2
    parameter_groups = set()
    for name in groups:
        source = inspect.getsource(getattr(solver_class, name))
        read = set(re.findall(r"self\.(_input_\w+|_v\d+)(?!\w| =)", source))
        if read == {"_input_a"}:
            parameter_groups.add(name)
    assert parameter_groups
    computed: set[str] = set()

    def record(name: str) -> None:
        method = getattr(solver, name)

        def run() -> None:
            computed.add(name)
            method()

        setattr(solver, name, run)

    for name in groups:
        record(name)
    iterations = []
    solver.set(a=2.0, x=1.0)
    for reuses in (False, True, False):
        if len(iterations) == 2:
            solver.set(a=2.0)
        computed.clear()
        result = solver.solve()
        assert result.success
        iterations.append(result.iterations)
        assert parameter_groups.isdisjoint(computed) == reuses
        np.testing.assert_allclose(solver.get_outputs()["x"], 0.125, rtol=1e-3)
    assert iterations[0] == iterations[1] == iterations[2]


@pytest.mark.parametrize("affine_step", [False, True])
def test_barrier_parameter_of_a_problem_that_starts_infeasible(affine_step, tmp_path) -> None:
    """The problem ``HS21`` of Maros and Meszaros, with a slack that starts away from its equality,
    from a large ``mu0``: with a multiple of the equalities of ``1e-6 mu`` and fixed thresholds for the
    decrease of ``mu``, it reached the iteration limit. The loops in Python, C and JAX take the same
    steps."""
    z = tc.variable("z", 2)
    slack = tc.variable("slack")
    steps = {}
    for backend in available_backends():
        if backend == "jax" and affine_step:
            continue  # the JAX loop has no affine step
        solver = _solver(
            backend, tmp_path / backend, "hs21", objective=0.01 * z[0] ** 2 + z[1] ** 2 - 100,
            variables=[z, slack],
            constraints=[
                10 * z[0] - z[1] - slack == 0, slack >= 10, z[0] >= 2, z[0] <= 50, z >= -50, z[1] <= 50,
            ],
            outputs={"z": z},
            options=tc.OptimizeOptions(verbose_level=0, affine_step=affine_step),
        )  # fmt: skip
        solver.set(z=np.array([10.0, 0.0]), slack=1000.0)
        result = solver.solve(mu0=1e6, max_iter=100)
        assert result.success, backend
        np.testing.assert_allclose(solver.get_outputs()["z"], [2, 0], atol=1e-3)
        steps[backend] = result.iterations
    assert max(steps.values()) - min(steps.values()) <= 1, steps  # but for rounding


def test_a_zero_step_after_a_long_affine_step_does_not_repeat() -> None:
    """When the combined step is zero after a long affine step, the solver raises ``mu`` and resets
    the duals: with neither, the next iteration would find the same direction and the same step."""
    x = tc.variable("x", 2)
    solver_class = tc.optimize(
        tc.sum(x), [x], [x >= 0.1], options=tc.OptimizeOptions(verbose_level=0)
    )
    assert solver_class.options.affine_step

    class Blocked(solver_class):
        """Its first two combined steps are zero."""

        blocked = 0
        resets = 0

        def _get_max_alphas(self):
            self.blocked += 1
            return (0.0, 0.0) if self.blocked <= 2 else super()._get_max_alphas()

        def _init_dual_inequalities(self):
            self.resets += 1
            super()._init_dual_inequalities()

    solver = Blocked()
    solver.set(x=np.array([1.0, 2.0]))
    result = solver.solve()
    assert result.success
    assert solver.resets >= 3  # at the start, and after each zero step
