"""Symbolic gradients and Hessians against finite differences."""

from __future__ import annotations

import numpy as np
import pytest
from helpers import check_gradient, random_values

import pytenscalc as tc

A = tc.variable("A", 4, 3)
x = tc.variable("x", 3)
y = tc.variable("y", 4)
S = tc.variable("S", 3, 3)
T = tc.variable("T", 2, 3, 4)
s = tc.variable("s")
VARIABLES = [A, x, y, S, T, s]
VALUES = random_values(VARIABLES, seed=3)
POSITIVE = random_values(VARIABLES, seed=4, positive=True)


@pytest.mark.parametrize(
    "build",
    [
        lambda: A @ x,
        lambda: tc.sum_squares(A @ x - y),
        lambda: x * x,
        lambda: s * x,
        lambda: tc.where(1.0, x * x, s * x) + tc.where(tc.constant(0.0), x, s * x),
        lambda: tc.where(s >= 100, x, s * x * x),
        lambda: x @ S @ x,
        lambda: tc.sum_squares(x, S),
        lambda: tc.quad_over_lin(A @ x - y, 1 + tc.sum_squares(x)),
        lambda: tc.sum(tc.quad_over_lin(A * x[0], 1 + y**2, axis=1)),
        lambda: (A @ x) * y,
        lambda: x[1:] * x[:2],
        lambda: x[[0, 0, 2]] * x[1],
        lambda: tc.reshape(tc.tprod(x, (1,), x, (2,)), (9,)),
        lambda: tc.concatenate([x * x, x * s]),
        lambda: tc.diag(x) @ x,
        lambda: tc.diag(x, 1) @ tc.concatenate([x, s.reshape(1)]),
        lambda: tc.trace(tc.tprod(x, (1,), x, (2,))),
        lambda: tc.transpose(tc.tprod(x, (1,), x, (2,))) @ x,
        lambda: tc.sum(tc.tprod(x, (1,), x, (2,)), 1),
        lambda: tc.repmat(x, (1, 2)) * tc.repmat(x, (1, 2)),
        lambda: tc.subsasgn(tc.zeros(3, 3), (slice(None), 1), x * x),
        lambda: tc.vec2tensor(x * x, (2, 2), [[0, 0], [1, 1], [0, 1]]),
        lambda: tc.exp(x) + tc.sin(x) * tc.cos(x),
        lambda: tc.atan(x) + tc.tan(x / 4),
        lambda: tc.componentwise(x, "ddatan"),
        lambda: tc.square(x) + tc.cube(x),
        lambda: tc.softplus(x) + tc.sigmoid(x),
        lambda: tc.normpdf(x),
        lambda: x / (1 + x * x),
        lambda: s / (2 + x * x),
        lambda: (x * x) / (2 + s * s),
        lambda: s / (2 + s * s),
        lambda: tc.norm(x),
        lambda: tc.tprod(x, (1,), x, (2,), x, (3,)),
    ],
)
def test_gradient_general(build) -> None:
    check_gradient(build(), x, VALUES)


@pytest.mark.parametrize(
    "build",
    [
        lambda: tc.log(x),
        lambda: tc.sqrt(x),
        lambda: x**2.5,
        lambda: x**-1.5,
        lambda: tc.abs(x),
        lambda: tc.norm(x, 3),
        lambda: tc.relu(x),
    ],
)
def test_gradient_positive(build) -> None:
    check_gradient(build(), x, POSITIVE)


def test_gradient_matrix_variable() -> None:
    check_gradient(tc.sum_squares(A @ x - y), A, VALUES)
    check_gradient(A.T @ y, A, VALUES)
    check_gradient(tc.tprod(T, (1, -1, -2), A, (-2, -1)), T, VALUES)


SPD = S @ S.T + 3 * tc.eye(3)


@pytest.mark.parametrize("factorize", [tc.lu, tc.ldl, tc.lu_sym])
@pytest.mark.parametrize(
    "build",
    [
        lambda F: tc.logdet(F),
        lambda F: tc.det(F),
        lambda F: tc.traceinv(F),
        lambda F: tc.inv(F),
        lambda F: tc.solve(F, x),
    ],
)
def test_gradient_linear_algebra(factorize, build) -> None:
    check_gradient(build(factorize(SPD)), S, VALUES, tolerance=1e-5)


# nonsymmetric: ldl and lu_sym factor tril(A) + tril(A, -1)', which their derivatives must follow
NONSYMMETRIC = SPD + 0.5 * S


@pytest.mark.parametrize("factorize", [tc.ldl, tc.lu_sym])
@pytest.mark.parametrize(
    "build",
    [
        lambda F: tc.logdet(F),
        lambda F: tc.det(F),
        lambda F: tc.traceinv(F),
        lambda F: tc.inv(F),
        lambda F: tc.solve(F, x),
    ],
)
def test_gradient_lower_triangle_factorizations(factorize, build) -> None:
    check_gradient(build(factorize(NONSYMMETRIC)), S, VALUES, tolerance=1e-5)


def test_gradient_mldivide_matrix_rhs() -> None:
    M = SPD + tc.tprod(x, (1,), x, (2,))
    check_gradient(tc.solve(tc.lu(M), tc.tprod(x, (1,), x, (2,))), x, VALUES, tolerance=1e-5)
    check_gradient(tc.solve(M, x), x, VALUES, tolerance=1e-5)


def test_gradient_of_other_variable_is_zero() -> None:
    assert tc.gradient(A @ y.T.T[:3], x).kind == "zeros"
    assert tc.gradient(x, x).kind == "eye"


def test_gradient_cache() -> None:
    f = tc.sum_squares(A @ x - y)
    assert tc.gradient(f, x) is tc.gradient(f, x)


def test_hessian_shapes() -> None:
    f = tc.sum_squares(A @ x - y)
    assert tc.hessian(f, x).shape == (3, 3)
    assert tc.hessian(f, x, A).shape == (3, 4, 3)
    np.testing.assert_allclose(
        tc.evaluate(tc.hessian(f, x), VALUES), 2 * VALUES["A"].T @ VALUES["A"]
    )


def test_not_differentiable() -> None:
    with pytest.raises(NotImplementedError):
        tc.gradient(tc.max(x), x)
    with pytest.raises(TypeError):
        tc.gradient(x, x * 2)


def test_substitute() -> None:
    f = tc.sum_squares(A @ x - y)
    z = tc.variable("z", 3)
    g = tc.substitute(f, x, z * 2)
    values = {**VALUES, "z": VALUES["x"] / 2}
    np.testing.assert_allclose(tc.evaluate(g, values), tc.evaluate(f, VALUES))
    # substituting zeros simplifies the products
    assert tc.substitute(A @ x, x, tc.zeros(3)).kind == "zeros"
    # several variables from one vector
    w = tc.variable("w", 7)
    g = tc.substitute(f, [x, y], w)
    values = {**VALUES, "w": np.concatenate([VALUES["x"], VALUES["y"]])}
    np.testing.assert_allclose(tc.evaluate(g, values), tc.evaluate(f, VALUES))


def test_substitute_all_is_simultaneous() -> None:
    """A variable in a new expression is not replaced: substituting ``u`` by ``u + d`` and ``d``
    by ``2 d`` in ``u * d`` gives ``(u + d) * 2 d``, not ``(u + 2 d) * 2 d`` as two substitutions
    in turn would (the trial point of the equilibrium and min-max line searches)."""
    u = tc.variable("u", 3)
    d = tc.variable("d", 3)
    g = tc.substitute_all(u * d, [(u, u + d), (d, 2 * d)])
    values = {"u": np.array([1.0, 2.0, 3.0]), "d": np.array([0.5, -1.0, 4.0])}
    expected = (values["u"] + values["d"]) * 2 * values["d"]
    np.testing.assert_allclose(tc.evaluate(g, values), expected)
    # the form with several variables from one vector is simultaneous too
    g = tc.substitute(u * d, [u, d], tc.concatenate([u + d, 2 * d]))
    np.testing.assert_allclose(tc.evaluate(g, values), expected)
    with pytest.raises(ValueError, match="replaced twice"):
        tc.substitute_all(u, [(u, d), (u, 2 * d)])


def test_gradient_with_sparse_constant() -> None:
    import scipy.sparse

    P = tc.constant(scipy.sparse.csr_array([[1.0, 0.0, 2.0], [0.0, 0.0, 3.0], [4.0, 0.0, 0.0]]))
    check_gradient(tc.sum_squares(P @ (x * x) - y[:3]), x, VALUES)
    check_gradient(P * S, S, VALUES)


@pytest.mark.parametrize("shapes", [((), ()), ((3,), ()), ((), (3,)), ((3,), (3,))])
def test_division_by_a_large_value_does_not_overflow(shapes: tuple) -> None:
    """The square of the denominator overflows, but its derivatives do not need it."""
    a, b = tc.variable("a", *shapes[0]), tc.variable("b", *shapes[1])
    values = {"a": np.full(shapes[0], 3e200), "b": np.full(shapes[1], 2e200)}
    ratio = tc.sum(a / b)
    count = max(np.size(values["a"]), np.size(values["b"])) / np.size(values["b"])
    first = tc.gradient(ratio, b)  # -a / b**2
    np.testing.assert_allclose(tc.evaluate(first, values), -count * 7.5e-201, rtol=1e-12)
    second = tc.gradient(tc.gradient(tc.sum(2 / (tc.exp(2 * b) + 1)), b), b)
    result = tc.evaluate(
        second, {"b": np.full(shapes[1], 200.0)}
    )  # exp(400), whose square overflows
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result, 0, atol=1e-150)
