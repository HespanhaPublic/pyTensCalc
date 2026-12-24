"""JAX backend: the generated classes of the value format ``JaxFormat`` against the Python backend
(dense numpy). Skipped without JAX."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("jax")

import jax
import jax.numpy as jnp
from test_codegen_python import (
    EXPRESSIONS,
    SPARSE_EXPRESSIONS,
    SPD,
    VALUES,
    VARIABLES,
    S,
    accumulator,
    check_accumulator,
    check_lazy_flags,
    lazy_computation,
    s,
    x,
    y,
)

import pytenscalc as tc
from pytenscalc.codegen import Computation, compile_python
from pytenscalc.codegen.backends.jax import JaxFormat
from pytenscalc.codegen.backends.python import VALUE_FORMATS
from pytenscalc.symbolic.componentwise import _REGISTRY

M = tc.variable("M", 3, 3)
M_VALUE = np.array([[0.5, 2.0, 1.0], [1.0, 1.0, 0.0], [3.0, 0.0, 1.0]])  # needs row swaps

# operations not in test_codegen_python's lists
MORE_EXPRESSIONS = {
    "ldl_l": tc.ldl_l(tc.ldl(SPD)),
    "ldl_d": tc.ldl_d(tc.ldl(SPD)),
    "ldl_d indefinite": tc.ldl_d(tc.ldl(SPD - 4 * tc.eye(3))),
    "lu_l": tc.lu_l(tc.lu(M)),
    "lu_u": tc.lu_u(tc.lu(M)),
    "lu_d": tc.lu_d(tc.lu(M)),
    "det lu": tc.det(tc.lu(M)),
    "det ldl": tc.det(tc.ldl(SPD)),
    "logdet lu": tc.logdet(tc.lu(M)),
    "traceinv": tc.traceinv(tc.lu(M)),
    "inv lu": tc.inv(tc.lu(M)),
    "solve lu_sym": tc.solve(tc.lu_sym(SPD), x),
    "solve chol": tc.solve(tc.chol(SPD), x),
    "solve matrix": tc.solve(M, x),
    "solve many": tc.solve(tc.lu(M), S),
    "mrdivide": tc.mrdivide(S, M),
    "norminf": tc.norminf(S),
    "min": tc.min(S, 1),
    "min2": tc.minimum(x, s),
    "max2": tc.maximum(S, S.T),
    "where": tc.where(s - s, tc.log(-S * S), S.T),
    "clp none": tc.largest_step(x * x + 1, x * x),
    "power": x**3,
}


def _object(expressions: list[tc.Expression], value_format: type) -> object:
    variables = [*VARIABLES, M]
    code = Computation()
    for variable in variables:
        code.declare_set(variable)
    code.declare_get(expressions, "get_all")
    obj = compile_python(code, "AllExpressions", None, value_format)()
    values = {**VALUES, "M": M_VALUE}
    for variable in variables:
        getattr(obj, f"set_{variable.name}")(values[variable.name])
    return obj


def _check(expression: tc.Expression) -> None:
    got = _object([expression], JaxFormat).get_all()
    expected = _object([expression], VALUE_FORMATS["python"]).get_all()
    assert isinstance(got, jax.Array)
    np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-10, atol=1e-12)


ALL_EXPRESSIONS = {
    **{f"expression {k}": e for k, e in enumerate(EXPRESSIONS)},
    **{f"sparse {name}": e for name, e in SPARSE_EXPRESSIONS.items()},
    **MORE_EXPRESSIONS,
}


@pytest.mark.parametrize("name", ALL_EXPRESSIONS)
def test_matches_python_backend(name: str) -> None:
    _check(ALL_EXPRESSIONS[name])


@pytest.mark.parametrize("name", sorted(_REGISTRY))
def test_componentwise_functions(name: str) -> None:
    parameters = (2.5,) if name == "power" else ()
    _check(
        tc.componentwise(
            tc.abs(x) + 0.25 if name in ("log", "sqrt", "lngamma") else x, name, *parameters
        )
    )


def test_lngamma_poles() -> None:
    _check(tc.componentwise(tc.round(x) - 2, "lngamma"))


def test_many_outputs_at_once() -> None:
    expressions = list(ALL_EXPRESSIONS.values())
    got = _object(expressions, JaxFormat).get_all()
    expected = _object(expressions, VALUE_FORMATS["python"]).get_all()
    for a, b in zip(got, expected):
        np.testing.assert_allclose(np.asarray(a), b, rtol=1e-10, atol=1e-12)


def test_copy_into_variable_not_set() -> None:
    check_accumulator(compile_python(accumulator(), "Accumulator", None, JaxFormat)())


def test_newton_step_and_laziness_under_jit() -> None:
    """A Newton step of a least-squares problem, traced by ``jax.jit``: the flags of the groups
    are Python values while JAX traces, so the step traces only the groups it needs."""
    N, n = 20, 5
    A = tc.variable("A", N, n)
    b = tc.variable("b", N)
    u = tc.variable("u", n)
    J = tc.sum_squares(A @ u - b) + tc.sum_squares(u)
    g = tc.gradient(J, u)
    H = tc.hessian(J, u)
    code = Computation()
    for variable in (A, b, u):
        code.declare_set(variable)
    code.declare_get([J, g], "get_Jg")
    code.declare_get(u, "get_u")
    code.declare_copy(u, u - tc.solve(tc.ldl(H), g), "newton_step")
    cls = compile_python(code, "LQ", None, JaxFormat)
    traced: list[str] = []

    def step(vA: jax.Array, vb: jax.Array) -> tuple[jax.Array, jax.Array]:
        obj = cls()
        for name in dir(obj):
            if name.startswith("_group"):
                method = getattr(obj, name)

                def wrapped(method=method, name=name) -> None:
                    traced.append(name)
                    method()

                setattr(obj, name, wrapped)
        obj.set_A(vA)
        obj.set_b(vb)
        obj.set_u(jnp.zeros(n))
        obj.newton_step()
        first = len(traced)
        obj.get_u()  # valid after the copy's group: nothing traced
        assert len(traced) == first
        _, gradient = obj.get_Jg()
        return obj.get_u(), gradient

    rng = np.random.default_rng(0)
    vA = rng.normal(size=(N, n))
    vb = rng.normal(size=N)
    solution, gradient = jax.jit(step)(vA, vb)
    optimum = np.linalg.solve(vA.T @ vA + np.eye(n), vA.T @ vb)
    np.testing.assert_allclose(np.asarray(solution), optimum, rtol=1e-10)
    np.testing.assert_allclose(np.asarray(gradient), 0, atol=1e-10)
    count = len(traced)
    solution, _ = jax.jit(step)(vA, vb + 1)  # cached trace: no group traced again
    assert len(traced) == count
    optimum = np.linalg.solve(vA.T @ vA + np.eye(n), vA.T @ (vb + 1))
    np.testing.assert_allclose(np.asarray(solution), optimum, rtol=1e-10)


def test_set_checks_shape() -> None:
    code = Computation()
    code.declare_set(x)
    code.declare_get(x * 2, "get")
    obj = compile_python(code, "Shape", None, JaxFormat)()
    with pytest.raises(ValueError):
        obj.set_x(np.zeros(4))


def test_set_copies_the_value() -> None:
    code = Computation()
    code.declare_set(y)
    code.declare_get(y * 2, "get")
    obj = compile_python(code, "Copies", None, JaxFormat)()
    value = np.ones(4)
    obj.set_y(value)
    value[:] = 5
    np.testing.assert_allclose(np.asarray(obj.get()), 2)


def test_componentwise_without_jax_version() -> None:
    from pytenscalc.symbolic.componentwise import register

    register("numpy_only", lambda v: v * 3, "3*{x}")
    code = Computation()
    code.declare_set(x)
    code.declare_get(tc.componentwise(x, "numpy_only"), "get")
    with pytest.raises(ValueError, match="no JAX version"):
        compile_python(code, "NoJax", None, JaxFormat)
    register("with_jax", lambda v: v * 3, "3*{x}", jax_function=lambda v: v * 3)
    code = Computation()
    code.declare_set(x)
    code.declare_get(tc.componentwise(x, "with_jax"), "get")
    obj = compile_python(code, "WithJax", None, JaxFormat)()
    obj.set_x(VALUES["x"])
    np.testing.assert_allclose(np.asarray(obj.get()), 3 * VALUES["x"])


@pytest.mark.parametrize("kind", ["lu", "ldl", "chol"])
def test_factor_solve_under_vmap(kind: str) -> None:
    """The batching rule of the triangular solves: matrices batched or shared, right-hand sides
    batched or shared, against numpy; the permutation of the LU against JAX's."""
    from pytenscalc.codegen.backends.jax.jax_runtime import _lu_factors, factorize

    rng = np.random.default_rng(3)
    n, batch = 7, 4
    matrices = rng.standard_normal((batch, n, n))  # shape: (batch, n, n)
    matrices = matrices @ matrices.transpose(0, 2, 1) + n * np.eye(n)  # symmetric positive definite
    rights = rng.standard_normal((batch, n, 2))  # shape: (batch, n, 2)

    def solve(matrix: jax.Array, right: jax.Array) -> jax.Array:
        return factorize(kind, matrix).solve(right)

    expected = np.linalg.solve(matrices, rights)  # shape: (batch, n, 2)
    both = jax.vmap(solve)(matrices, rights)
    np.testing.assert_allclose(both, expected, rtol=1e-10)
    shared_matrix = jax.vmap(solve, in_axes=(None, 0))(matrices[0], rights)
    np.testing.assert_allclose(shared_matrix, np.linalg.solve(matrices[0], rights), rtol=1e-10)
    shared_right = jax.vmap(solve, in_axes=(0, None))(matrices, rights[0])
    np.testing.assert_allclose(shared_right, np.linalg.solve(matrices, rights[0]), rtol=1e-10)
    if kind == "lu":
        general = rng.standard_normal((batch, n, n))  # needs row swaps
        permutations = jax.vmap(lambda m: _lu_factors(m)[1])(general)
        np.testing.assert_array_equal(permutations, jax.vmap(jax.lax.linalg.lu)(general)[2])


def test_sets_invalidate_only_their_groups() -> None:
    check_lazy_flags(compile_python(lazy_computation(), "LazyFlags", None, JaxFormat)())
