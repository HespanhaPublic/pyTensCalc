"""``factorization="lu"`` in ``tc.optimize`` and ``tc.minmax``: Newton matrices with zeros on the
diagonal, which an LDL in a fixed order cannot factor, and the same solutions as LDL elsewhere."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from test_optimize import BACKENDS

import pytenscalc as tc


def _options(kind: type = tc.OptimizeOptions, **options: Any) -> Any:
    options = {"verbose_level": 0, "check_inertia": False, "regularization": "none"} | options
    return kind(factorization="lu", **options)


def _same_in_python(solver: Any, result: Any, **arguments: Any) -> None:
    """The backend's own loop takes the steps of the Python loop."""
    if not solver.backend.startswith("python"):
        other = solver.solve(loop="python", **arguments)
        assert (other.reason, other.iterations) == (result.reason, result.iterations)


@pytest.mark.parametrize("backend", BACKENDS)
def test_linear_cost_with_as_many_equalities(backend: str) -> None:
    """The equalities fix ``x`` and the Hessian is 0: without multiples, LDL needs pivoting."""
    n = 4
    A, b, c, x = (
        tc.variable("A", n, n),
        tc.variable("b", n),
        tc.variable("c", n),
        tc.variable("x", n),
    )
    solver = tc.optimize(
        c @ x, [x], [A @ x == b], parameters=[A, b, c], outputs={"x": x, "nu": tc.variable("nu1_", n)},
        options=_options(), backend=backend, classname="SquareEqualities", cache=False,
    )()  # fmt: skip
    rng = np.random.default_rng(3)
    A0, x0, c0 = rng.standard_normal((n, n)), rng.standard_normal(n), rng.standard_normal(n)
    solver.set(A=A0, b=A0 @ x0, c=c0, x=np.zeros(n))
    result = solver.solve()
    assert result.success
    outputs = solver.get_outputs()
    np.testing.assert_allclose(outputs["x"], x0, atol=1e-6)
    np.testing.assert_allclose(outputs["nu"], np.linalg.solve(A0.T, -c0), atol=1e-6)
    _same_in_python(solver, result)


@pytest.mark.parametrize("affine_step", [False, True])
@pytest.mark.parametrize("regularization", ["none", "fixed", "curvature"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_same_solution_as_ldl(backend: str, regularization: str, affine_step: bool) -> None:
    """A QP with equalities and inequalities, some active, has the solution that LDL finds."""
    if affine_step and backend == "jax":
        pytest.skip("the JAX loop has no affine step")
    n = 6
    b, x = tc.variable("b", n), tc.variable("x", n)
    lambda_ = tc.variable("lambda1_", n)
    arguments: dict[str, Any] = {
        "objective": tc.sum_squares(x - b), "variables": [x], "parameters": [b],
        "constraints": [x >= 0, tc.sum(x) == 1.0], "outputs": {"x": x, "lambda": lambda_},
        "backend": backend, "cache": False,
    }  # fmt: skip
    outputs = []
    for name, options in (
        ("Ldl", tc.OptimizeOptions(verbose_level=0)),
        ("Lu", _options(regularization=regularization, affine_step=affine_step)),
    ):
        solver = tc.optimize(options=options, classname=f"{name}Simplex", **arguments)()
        solver.set(b=np.array([0.9, 0.5, -0.3, 0.1, -1.0, 0.2]), x=np.full(n, 0.5))
        result = solver.solve()
        assert result.success, result
        outputs.append(solver.get_outputs())
        _same_in_python(solver, result)
    for name in ("x", "lambda"):
        np.testing.assert_allclose(outputs[1][name], outputs[0][name], atol=1e-3)


@pytest.mark.parametrize("regularization", ["none", "fixed"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_minmax(backend: str, regularization: str) -> None:
    """A bilinear cost has zeros on the whole diagonal of the Hessian: the saddle point is
    ``u = d = (1, -1)``."""
    u, d, e = tc.variable("u", 2), tc.variable("d", 2), tc.variable("e", 2)
    solver = tc.minmax(
        (u - e) @ (d - e), [u], [d], [u >= -3, u <= 3], [d >= -3, d <= 3], parameters=[e],
        outputs={"u": u, "d": d}, options=_options(tc.MinmaxOptions, regularization=regularization),
        backend=backend, classname="Bilinear", cache=False,
    )()  # fmt: skip
    solver.set(e=np.array([1.0, -1.0]), u=np.zeros(2), d=np.zeros(2))
    result = solver.solve()
    assert result.success, result
    outputs = solver.get_outputs()
    np.testing.assert_allclose(outputs["u"], [1, -1], atol=1e-3)
    np.testing.assert_allclose(outputs["d"], [1, -1], atol=1e-3)
    _same_in_python(solver, result)


@pytest.mark.parametrize("backend", BACKENDS)
def test_curvature_raises_the_multiples(backend: str) -> None:
    """A pivot that is 0 at the start (as in ``test_zero_pivot.py``): the loop raises the multiples
    and computes the stored direction again. The minimum is ``sqrt(6)``."""
    x = tc.variable("x", 1)
    solver = tc.optimize(
        tc.sum(x**4 / 12 - x**2), [x], outputs={"x": x}, options=_options(regularization="curvature"),
        backend=backend, classname="LuZeroPivot", cache=False,
    )()  # fmt: skip
    solver.set_x(np.ones(1))
    result = solver.solve(max_iter=100, initial_regularization=1.0)
    assert result.success, result
    np.testing.assert_allclose(np.abs(solver.get_outputs()["x"]), np.sqrt(6), rtol=1e-4)
    _same_in_python(solver, result, max_iter=100, initial_regularization=1.0)


@pytest.mark.parametrize("solver", ["optimize", "minmax"])
@pytest.mark.parametrize("backend", BACKENDS[-2:])
def test_typical_instance(backend: str, solver: str) -> None:
    """The order of the pivots chosen from an instance: the same solution."""
    u, d, e = tc.variable("u", 2), tc.variable("d", 2), tc.variable("e", 2)
    instance = {"e": np.array([1.0, -1.0]), "u": np.zeros(2)}
    if solver == "optimize":
        solver_class = tc.optimize(
            tc.sum_squares(u - e), [u], [u <= 0.5], parameters=[e], outputs={"u": u},
            options=_options(), backend=backend, cache=False, typical_instance=instance,
        )  # fmt: skip
        expected = [0.5, -1]
    else:
        instance["d"] = np.zeros(2)
        solver_class = tc.minmax(
            (u - e) @ (d - e), [u], [d], parameters=[e], outputs={"u": u, "d": d},
            options=_options(tc.MinmaxOptions), backend=backend, cache=False,
            typical_instance=instance,
        )  # fmt: skip
        expected = [1, -1]
    instance_solver = solver_class()
    instance_solver.set(**instance)
    assert instance_solver.solve().success
    np.testing.assert_allclose(instance_solver.get_outputs()["u"], expected, atol=1e-3)


def test_errors() -> None:
    with pytest.raises(ValueError, match="check_inertia=False"):
        tc.OptimizeOptions(factorization="lu")
    with pytest.raises(ValueError, match="inertia_refinement"):
        tc.OptimizeOptions(factorization="lu", check_inertia=False)
    with pytest.raises(ValueError, match='"inertia"'):
        _options(tc.MinmaxOptions, regularization="inertia")
    with pytest.raises(ValueError, match="lu_refinement_steps"):
        _options(lu_refinement_steps=-1)
    x = tc.variable("x", 2)
    with pytest.raises(ValueError, match="neither set nor a solver placeholder"):
        tc.optimize(
            tc.sum_squares(x), [x], outputs={"D": tc.variable("dHess_", 2)}, options=_options(),
            cache=False,
        )  # fmt: skip
