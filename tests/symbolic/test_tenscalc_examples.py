"""Ports of TensCalc's tests in ``examples/testing/``: ``testLinearAlgebra.m``,
``testComponentwise.m``, ``testNorms.m``, ``testVec2Tensor.m``, ``testLogDet.m`` and
``testFactorizations.m``.

Each MATLAB test builds expressions, computes them with ``class2compute`` (MATLAB) and
``cmex2compute`` (C), and compares them with MATLAB's own functions and with finite differences.
Here every expression is computed with ``evaluate``, the Python backend and the C backend, and
compared with numpy. Indices are 0-based and ``reshape`` is row-major (see the guide for TensCalc users).
"""

from __future__ import annotations

import shutil
from collections.abc import Callable

import numpy as np
import pytest

import pytenscalc as tc
from pytenscalc.codegen import Computation, compile_c, compile_python
from pytenscalc.codegen.backends.python import VALUE_FORMATS

BACKENDS = ["evaluate", *VALUE_FORMATS] + (["c"] if shutil.which("cc") else [])


def _compute(
    expressions: list[tc.Expression],
    variables: list[tc.Expression],
    values: dict[str, np.ndarray],
    backend: str,
    folder,
) -> list[np.ndarray]:
    """Values of expressions with one backend."""
    if backend == "evaluate":
        return [np.asarray(v, dtype=float) for v in tc.evaluate(expressions, values)]
    code = Computation()
    for variable in variables:
        code.declare_set(variable)
    code.declare_get(expressions, "get")
    if backend in VALUE_FORMATS:
        obj = compile_python(code, "Example", None, VALUE_FORMATS[backend])()
    else:
        obj = compile_c(code, "Example", folder)()
    for variable in variables:
        getattr(obj, f"set_{variable.name}")(values[variable.name])
    result = obj.get()
    return list(result) if len(expressions) > 1 else [result]


def _numerical_gradient(
    f: Callable[[np.ndarray], np.ndarray], x: np.ndarray, step: float = 1e-6
) -> np.ndarray:
    """Central-difference derivative, with shape ``f(x).shape + x.shape``."""
    x = np.asarray(x, dtype=float)
    value = np.asarray(f(x))
    result = np.zeros(value.shape + x.shape)  # shape: f(x).shape + x.shape
    for index in np.ndindex(x.shape):
        e = np.zeros_like(x)
        e[index] = step
        result[(...,) + index] = (np.asarray(f(x + e)) - np.asarray(f(x - e))) / (2 * step)
    return result


# ----------------------------------------------------------------------
# testLinearAlgebra.m
# ----------------------------------------------------------------------

N, n = 5, 3


def _symmetric(a: np.ndarray) -> np.ndarray:
    return np.tril(a) + np.tril(a, -1).T


def _linear_algebra_values() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    a = rng.normal(size=(N, N))
    if np.linalg.det(a) < 0:
        a = -a
    return {"A": a, "As": _symmetric(a), "B": rng.normal(size=(N, n))}


def _lower(d: np.ndarray) -> np.ndarray:
    """Derivative with respect to a full matrix ``A`` factored by ``ldl``, from the derivative
    ``d`` with respect to the symmetric matrix ``tril(A) + tril(A, -1)'`` that ``ldl`` factors
    (last two axes): ``d[i, j] + d[j, i]`` below the diagonal, ``d[i, i]`` on it, 0 above it."""
    swapped = np.swapaxes(d, -1, -2)
    lower = np.tril(np.ones(d.shape[-2:]), -1)
    return (d + swapped) * lower + d * np.eye(d.shape[-1])


def _d_inverse(a: np.ndarray) -> np.ndarray:
    """``d inv(A) / dA``: entry ``(:, :, i, j)`` is ``-inv(A) e_ij inv(A)``."""
    inverse = np.linalg.inv(a)
    return -np.einsum("ai,jb->abij", inverse, inverse)


def _d_transpose() -> np.ndarray:
    result = np.zeros((N, N, N, N))
    for i in range(N):
        for j in range(N):
            result[i, j, j, i] = 1
    return result


def _d_diagonal() -> np.ndarray:
    result = np.zeros((N, N, N))
    for i in range(N):
        result[i, i, i] = 1
    return result


def _zero(*shape: int) -> Callable[..., np.ndarray]:
    return lambda a, s, b: np.zeros(shape)


def _inverse_t(a):
    return np.linalg.inv(a).T


# name: (expression, numpy value, dy/dA, dy/dAs, comparison of the gradients with finite
# differences: "close" or None; ldl reads the lower triangle of its matrix, and so do its
# derivatives (``_lower``), which testLinearAlgebra.m's ``fixdiff`` works around for TensCalc
LINEAR_ALGEBRA = {
    "solve_lu": (
        lambda A, As, B: tc.solve(tc.lu(A), B),
        lambda a, s, b: np.linalg.solve(a, b),
        lambda a, s, b: np.einsum("akij,kb->abij", _d_inverse(a), b),
        _zero(N, n, N, N),
        "close",
    ),
    "solve_ldl": (
        lambda A, As, B: tc.solve(tc.ldl(As), B),
        lambda a, s, b: np.linalg.solve(s, b),
        _zero(N, n, N, N),
        lambda a, s, b: _lower(np.einsum("akij,kb->abij", _d_inverse(s), b)),
        "close",
    ),
    "solve_ldl_nonsymmetric": (
        lambda A, As, B: tc.solve(tc.ldl(A), B),
        lambda a, s, b: np.linalg.solve(_symmetric(a), b),
        lambda a, s, b: _lower(np.einsum("akij,kb->abij", _d_inverse(s), b)),
        _zero(N, n, N, N),
        "close",
    ),
    "det_lu": (
        lambda A, As, B: tc.det(tc.lu(A)),
        lambda a, s, b: np.linalg.det(a),
        lambda a, s, b: np.linalg.det(a) * _inverse_t(a),
        _zero(N, N),
        "close",
    ),
    "det_ldl": (
        lambda A, As, B: tc.det(tc.ldl(As)),
        lambda a, s, b: np.linalg.det(s),
        _zero(N, N),
        lambda a, s, b: _lower(np.linalg.det(s) * _inverse_t(s)),
        "close",
    ),
    "traceinv_lu": (
        lambda A, As, B: tc.traceinv(tc.lu(A)),
        lambda a, s, b: np.trace(np.linalg.inv(a)),
        lambda a, s, b: -_inverse_t(a) @ _inverse_t(a),
        _zero(N, N),
        "close",
    ),
    "traceinv_ldl": (
        lambda A, As, B: tc.traceinv(tc.ldl(As)),
        lambda a, s, b: np.trace(np.linalg.inv(s)),
        _zero(N, N),
        lambda a, s, b: _lower(-np.linalg.inv(s) @ np.linalg.inv(s)),
        "close",
    ),
    "traceinv_ldl_nonsymmetric": (
        lambda A, As, B: tc.traceinv(tc.ldl(A)),
        lambda a, s, b: np.trace(np.linalg.inv(_symmetric(a))),
        lambda a, s, b: _lower(-np.linalg.inv(s) @ np.linalg.inv(s)),
        _zero(N, N),
        "close",
    ),
    "logdet_lu": (
        lambda A, As, B: tc.logdet(tc.lu(A)),
        lambda a, s, b: np.log(np.linalg.det(a)),
        lambda a, s, b: _inverse_t(a),
        _zero(N, N),
        "close",
    ),
    "logdet_ldl": (
        lambda A, As, B: tc.logdet(tc.ldl(As)),
        lambda a, s, b: np.log(np.linalg.det(s)),
        _zero(N, N),
        lambda a, s, b: _lower(np.linalg.inv(s)),
        "close",
    ),
    "logdet_ldl_nonsymmetric": (
        lambda A, As, B: tc.logdet(tc.ldl(A)),
        lambda a, s, b: np.log(np.linalg.det(_symmetric(a))),
        lambda a, s, b: _lower(np.linalg.inv(s)),
        _zero(N, N),
        "close",
    ),
    "diag": (
        lambda A, As, B: tc.diag(A),
        lambda a, s, b: np.diag(a),
        lambda a, s, b: _d_diagonal(),
        _zero(N, N, N),
        "close",
    ),
    "trace": (
        lambda A, As, B: tc.trace(A),
        lambda a, s, b: np.trace(a),
        lambda a, s, b: np.eye(N),
        _zero(N, N),
        "close",
    ),
    "transpose": (
        lambda A, As, B: tc.transpose(A),
        lambda a, s, b: a.T,
        lambda a, s, b: _d_transpose(),
        _zero(N, N, N, N),
        "close",
    ),
    "ctranspose": (
        lambda A, As, B: A.T,
        lambda a, s, b: a.T,
        lambda a, s, b: _d_transpose(),
        _zero(N, N, N, N),
        "close",
    ),
    "inv_lu": (
        lambda A, As, B: tc.inv(tc.lu(A)),
        lambda a, s, b: np.linalg.inv(a),
        lambda a, s, b: _d_inverse(a),
        _zero(N, N, N, N),
        "close",
    ),
    "inv_ldl": (
        lambda A, As, B: tc.inv(tc.ldl(As)),
        lambda a, s, b: np.linalg.inv(s),
        _zero(N, N, N, N),
        lambda a, s, b: _lower(_d_inverse(s)),
        "close",
    ),
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", list(LINEAR_ALGEBRA))
def test_linear_algebra(name: str, backend: str, tmp_path) -> None:
    expression, value, d_a, d_as, _ = LINEAR_ALGEBRA[name]
    values = _linear_algebra_values()
    A = tc.variable("A", N, N)
    As = tc.variable("As", N, N)
    B = tc.variable("B", N, n)
    y = expression(A, As, B)
    expressions = [y]
    if d_a is not None:
        expressions += [tc.as_dense(tc.gradient(y, A)), tc.as_dense(tc.gradient(y, As))]
    got = _compute(expressions, [A, As, B], values, backend, tmp_path)
    a, s, b = values["A"], values["As"], values["B"]
    np.testing.assert_allclose(got[0], value(a, s, b), rtol=1e-10, atol=1e-12)
    if d_a is None:
        return
    np.testing.assert_allclose(got[1], d_a(a, s, b), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(got[2], d_as(a, s, b), rtol=1e-10, atol=1e-12)
    numerical_a = _numerical_gradient(lambda t: value(t, s, b), a)
    # As enters only through ldl, which reads its lower triangle
    numerical_s = _numerical_gradient(lambda t: value(a, _symmetric(t), b), s)
    np.testing.assert_allclose(got[1], numerical_a, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(got[2], numerical_s, rtol=1e-6, atol=1e-6)


# ----------------------------------------------------------------------
# testComponentwise.m
# ----------------------------------------------------------------------

# name: (function, first derivative, second derivative), all with numpy
COMPONENTWISE = {
    "softplus": (
        lambda x: tc.softplus(x),
        lambda x: np.exp(x) / (1 + np.exp(x)),
        lambda x: np.exp(x) / (1 + np.exp(x)) ** 2,
    ),
    "normpdf": (
        lambda x: tc.normpdf(x),
        lambda x: -x * np.exp(-(x**2) / 2) / np.sqrt(2 * np.pi),
        lambda x: (x**2 - 1) * np.exp(-(x**2) / 2) / np.sqrt(2 * np.pi),
    ),
    "atan": (lambda x: tc.atan(x), lambda x: 1 / (1 + x**2), lambda x: -2 * x / (1 + x**2) ** 2),
    "square": (lambda x: tc.square(x), lambda x: 2 * x, lambda x: 2 * np.ones_like(x)),
    "cube": (lambda x: tc.cube(x), lambda x: 3 * x**2, lambda x: 6 * x),
    "sqrt": (lambda x: tc.sqrt(x), lambda x: 0.5 / np.sqrt(x), lambda x: -0.25 * x**-1.5),
    "exp": (lambda x: tc.exp(x), np.exp, np.exp),
    "log": (lambda x: tc.log(x), lambda x: 1 / x, lambda x: -1 / x**2),
    "sin": (lambda x: tc.sin(x), np.cos, lambda x: -np.sin(x)),
    "cos": (lambda x: tc.cos(x), lambda x: -np.sin(x), lambda x: -np.cos(x)),
    "tan": (
        lambda x: tc.tan(x),
        lambda x: 1 / np.cos(x) ** 2,
        lambda x: 2 / np.cos(x) ** 2 * np.tan(x),
    ),
    "power4": (lambda x: x**4, lambda x: 4 * x**3, lambda x: 12 * x**2),
    "round": (lambda x: tc.round(x), np.zeros_like, np.zeros_like),
    "ceil": (lambda x: tc.ceil(x), np.zeros_like, np.zeros_like),
    "floor": (lambda x: tc.floor(x), np.zeros_like, np.zeros_like),
    "sign": (lambda x: tc.sign(x), np.zeros_like, np.zeros_like),
    "abs": (lambda x: tc.abs(x), np.sign, np.zeros_like),
    "relu": (lambda x: tc.relu(x), lambda x: np.heaviside(x, 0.5), np.zeros_like),
}

_NUMPY_FUNCTIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "softplus": lambda x: np.log(1 + np.exp(x)),
    "normpdf": lambda x: np.exp(-(x**2) / 2) / np.sqrt(2 * np.pi),
    "atan": np.arctan,
    "square": lambda x: x**2,
    "cube": lambda x: x**3,
    "sqrt": np.sqrt,
    "exp": np.exp,
    "log": np.log,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "power4": lambda x: x**4,
    "round": np.round,
    "ceil": np.ceil,
    "floor": np.floor,
    "sign": np.sign,
    "abs": np.abs,
    "relu": lambda x: np.maximum(x, 0),
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", list(COMPONENTWISE))
def test_componentwise(name: str, backend: str, tmp_path) -> None:
    function, first, second = COMPONENTWISE[name]
    x = tc.variable("x", 2)
    y = function(x)
    dy = tc.gradient(y, x)
    d2y = tc.gradient(dy, x)
    value = np.random.default_rng(1).random(2)
    got = _compute([y, tc.as_dense(dy), tc.as_dense(d2y)], [x], {"x": value}, backend, tmp_path)
    expected_second = np.zeros((2, 2, 2))
    for i in range(2):
        expected_second[i, i, i] = second(value[i : i + 1])[0]
    np.testing.assert_allclose(got[0], _NUMPY_FUNCTIONS[name](value), rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(got[1], np.diag(first(value)), rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(got[2], expected_second, rtol=1e-13, atol=1e-14)


def _register_test_functions() -> None:
    """The functions given by handles at the top of testComponentwise.m."""
    tc.register("example_cos", np.cos, "cos({x})")
    tc.register(
        "example_sin",
        np.sin,
        "sin({x})",
        lambda x: tc.componentwise(x, "example_cos_d"),
    )
    tc.register(
        "example_cos_d",
        np.cos,
        "cos({x})",
        lambda x: -tc.componentwise(x, "example_sin"),
    )
    tc.register(
        "example_double",
        lambda x: 2 * x,
        "2*{x}",
        lambda x: 2 * tc.ones(x.shape),
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_registered_functions(backend: str, tmp_path) -> None:
    _register_test_functions()
    a = tc.variable("a", 2)
    sine = tc.componentwise(a, "example_sin")
    double = tc.componentwise(a, "example_double")
    d_sine = tc.gradient(sine, a)
    d2_sine = tc.gradient(d_sine, a)
    d_double = tc.gradient(double, a)
    d2_double = tc.gradient(d_double, a)
    expressions = [a, tc.componentwise(a, "example_cos"), sine, double]
    expressions += [tc.as_dense(e) for e in (d_sine, d2_sine, d_double, d2_double)]
    value = np.array([2.0, 3.0])
    got = _compute(expressions, [a], {"a": value}, backend, tmp_path)
    second = np.zeros((2, 2, 2))
    second[[0, 1], [0, 1], [0, 1]] = -np.sin(value)
    expected = [value, np.cos(value), np.sin(value), 2 * value, np.diag(np.cos(value)), second]
    expected += [2 * np.eye(2), np.zeros((2, 2, 2))]
    for g, e in zip(got, expected):
        np.testing.assert_allclose(g, e, rtol=1e-14, atol=1e-15)


# ----------------------------------------------------------------------
# testNorms.m
# ----------------------------------------------------------------------

NORM_SIZE, NORM_COLUMNS = 5, 3

# name: (function, numpy function, matrix too, gradient of the vector norm)
NORMS = {
    "p0.5": (lambda x: tc.norm(x, 0.5), lambda x: np.linalg.norm(x, 0.5), False, True),
    "1": (lambda x: tc.norm(x, 1), lambda x: np.linalg.norm(x, 1), True, True),
    "inf": (lambda x: tc.norm(x, np.inf), lambda x: np.linalg.norm(x, np.inf), True, False),
    "sum_squares": (lambda x: tc.sum_squares(x), lambda x: np.sum(x**2), True, True),
    "default": (lambda x: tc.norm(x), np.linalg.norm, False, True),
    "2": (lambda x: tc.norm(x, 2), lambda x: np.linalg.norm(x, 2), False, True),
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", list(NORMS))
def test_norms(name: str, backend: str, tmp_path) -> None:
    function, numpy_function, matrix, differentiable = NORMS[name]
    rng = np.random.default_rng(2)
    values = {"x": rng.normal(size=NORM_SIZE), "xx": rng.normal(size=(NORM_SIZE, NORM_COLUMNS))}
    x = tc.variable("x", NORM_SIZE)
    xx = tc.variable("xx", NORM_SIZE, NORM_COLUMNS)
    y = function(x)
    expressions = [y]
    if differentiable:
        dy = tc.gradient(y, x)
        expressions += [tc.as_dense(dy), tc.as_dense(tc.gradient(dy, x))]
    if matrix:
        expressions.append(function(xx))
    got = _compute(expressions, [x, xx], values, backend, tmp_path)
    np.testing.assert_allclose(got[0], numpy_function(values["x"]), rtol=1e-12)
    if differentiable:
        first = _numerical_gradient(numpy_function, values["x"])
        second = _numerical_gradient(
            lambda t: _numerical_gradient(numpy_function, t, 1e-5), values["x"], 1e-4
        )
        np.testing.assert_allclose(got[1], first, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(got[2], second, rtol=1e-3, atol=1e-4)
    if matrix:
        np.testing.assert_allclose(got[-1], numpy_function(values["xx"]), rtol=1e-12)


# ----------------------------------------------------------------------
# testVec2Tensor.m
# ----------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_vec2tensor(backend: str, tmp_path) -> None:
    subscripts = np.stack([np.arange(0, 12, 3), np.arange(1, 12, 3)], axis=1)  # 0-based
    size = int(subscripts.max()) + 1
    x = tc.variable("x", len(subscripts) - 1)
    x0 = tc.concatenate([tc.zeros(1), x])
    xx = tc.vec2tensor(x0, (size, size), subscripts)
    v1 = tc.variable("v1", size)
    rows, columns = np.nonzero(np.ones((size, size)))
    lower = rows >= columns
    v2 = tc.variable("v2", int(lower.sum()))
    tril_v = tc.vec2tensor(v2, (size, size), np.stack([rows[lower], columns[lower]], axis=1))
    strictly = rows > columns
    diagonal = rows == columns
    v3 = tc.variable("v3", int(strictly.sum() + diagonal.sum()))
    symmetric_subscripts = np.concatenate(
        [
            np.stack([rows[strictly], columns[strictly]], axis=1),
            np.stack([rows[diagonal], columns[diagonal]], axis=1),
            np.stack([columns[strictly], rows[strictly]], axis=1),
        ]
    )
    sym_v = tc.vec2tensor(
        tc.concatenate([v3, v3[: int(strictly.sum())]]), (size, size), symmetric_subscripts
    )
    expressions = {
        "diagx": tc.diag(x0),
        "ddiagx": tc.as_dense(tc.gradient(tc.diag(x0), x)),
        "xx": xx,
        "dxx": tc.as_dense(tc.gradient(xx, x)),
        "dxxTimes": tc.as_dense(tc.gradient(xx * xx, x)),
        "dxxMtimes": tc.as_dense(tc.gradient(xx @ xx, x)),
        "dxxPlus": tc.as_dense(tc.gradient(xx + xx, x)),
        "diagv": tc.diag(v1, 0),
        "diagvp1": tc.diag(v1, 1),
        "diagvm1": tc.diag(v1, -1),
        "trilv": tril_v,
        "symv": sym_v,
    }
    rng = np.random.default_rng(3)
    values = {
        "x": rng.normal(size=x.shape),
        "v1": rng.normal(size=size),
        "v2": rng.normal(size=v2.shape),
    }
    values["v3"] = values["v2"].copy()
    got = dict(
        zip(
            expressions,
            _compute(list(expressions.values()), [x, v1, v2, v3], values, backend, tmp_path),
        )
    )

    def numpy_xx(t: np.ndarray) -> np.ndarray:
        result = np.zeros((size, size))  # shape: (size, size)
        result[subscripts[1:, 0], subscripts[1:, 1]] = t
        return result

    def numpy_diagx(t: np.ndarray) -> np.ndarray:
        return np.diag(np.concatenate([[0.0], t]))

    v1_value = values["v1"]
    np.testing.assert_array_equal(got["diagv"], np.diag(v1_value))
    np.testing.assert_array_equal(got["diagvp1"], np.diag(v1_value, 1))
    np.testing.assert_array_equal(got["diagvm1"], np.diag(v1_value, -1))
    np.testing.assert_array_equal(np.triu(got["trilv"], 1), 0)
    np.testing.assert_array_equal(got["symv"], got["symv"].T)
    np.testing.assert_array_equal(got["xx"], numpy_xx(values["x"]))
    np.testing.assert_array_equal(got["diagx"], numpy_diagx(values["x"]))
    x_value = values["x"]
    for name, reference in (
        ("ddiagx", numpy_diagx),
        ("dxx", numpy_xx),
        ("dxxTimes", lambda t: numpy_xx(t) * numpy_xx(t)),
        ("dxxMtimes", lambda t: numpy_xx(t) @ numpy_xx(t)),
        ("dxxPlus", lambda t: numpy_xx(t) + numpy_xx(t)),
    ):
        np.testing.assert_allclose(
            got[name], _numerical_gradient(reference, x_value), atol=1e-8, err_msg=name
        )


# ----------------------------------------------------------------------
# testLogDet.m
# ----------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_logdet(backend: str, tmp_path) -> None:
    size = 5
    mask = np.ones((size, size))
    mask[0, size - 1] = mask[size - 1, 0] = 0
    mask[0, 2] = mask[2, 0] = 0
    A = tc.variable("A", size, size)
    AS = A * tc.constant(mask)
    expressions = {
        "AS": tc.as_dense(AS),
        "traceAS": tc.trace(AS),
        "gtraceAS": tc.as_dense(tc.gradient(tc.trace(AS), A)),
        "logdetLUAS": tc.logdet(tc.lu(AS)),
        "logdetLDLAS": tc.logdet(tc.ldl(AS)),
        "mldLUAS": tc.solve(tc.lu(AS), tc.eye(size)),
        "glogdetLDLAS": tc.as_dense(tc.gradient(tc.logdet(tc.ldl(AS)), A)),
        "glogdetLUAS": tc.as_dense(tc.gradient(tc.logdet(tc.lu(AS)), A)),
        "traceinvLUAS": tc.traceinv(tc.lu(AS)),
        "traceinvLDLAS": tc.traceinv(tc.ldl(AS)),
        "gtraceinvLDLAS": tc.as_dense(tc.gradient(tc.traceinv(tc.ldl(AS)), A)),
        "gtraceinvLUAS": tc.as_dense(tc.gradient(tc.traceinv(tc.lu(AS)), A)),
        "invLUAS": tc.inv(tc.lu(AS)),
        "invLDLAS": tc.inv(tc.ldl(AS)),
        "ginvLDLAS": tc.as_dense(tc.gradient(tc.inv(tc.ldl(AS)), A)),
    }
    rng = np.random.default_rng(4)
    a = rng.random((size, size))
    a = a @ a.T
    if np.linalg.det(a * mask) < 0:
        a = -a
    got = dict(
        zip(expressions, _compute(list(expressions.values()), [A], {"A": a}, backend, tmp_path))
    )
    a_masked = a * mask
    inverse = np.linalg.inv(a_masked)
    expected = {
        "AS": a_masked,
        "traceAS": np.trace(a_masked),
        "gtraceAS": _numerical_gradient(lambda t: np.trace(t * mask), a),
        "logdetLUAS": np.log(np.linalg.det(a_masked)),
        "logdetLDLAS": np.log(np.linalg.det(a_masked)),
        "mldLUAS": inverse,
        # ldl reads the lower triangle, and so do its derivatives
        "glogdetLDLAS": _numerical_gradient(
            lambda t: np.log(np.linalg.det(_symmetric(t * mask))), a
        ),
        "glogdetLUAS": _numerical_gradient(lambda t: np.log(np.linalg.det(t * mask)), a),
        "traceinvLUAS": np.trace(inverse),
        "traceinvLDLAS": np.trace(inverse),
        "gtraceinvLDLAS": _numerical_gradient(
            lambda t: np.trace(np.linalg.inv(_symmetric(t * mask))), a
        ),
        "gtraceinvLUAS": _numerical_gradient(lambda t: np.trace(np.linalg.inv(t * mask)), a),
        "invLUAS": inverse,
        "invLDLAS": inverse,
        # not checked by testLogDet.m
        "ginvLDLAS": _numerical_gradient(lambda t: np.linalg.inv(_symmetric(t * mask)), a),
    }
    for name, value in expected.items():
        np.testing.assert_allclose(got[name], value, rtol=1e-6, atol=1e-6, err_msg=name)


# ----------------------------------------------------------------------
# testFactorizations.m
# ----------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_factorizations(backend: str, tmp_path) -> None:
    """Factors of sparse matrices; testFactorizations.m removes about 25% of the entries of ``A``
    (any entry) and of the symmetric ``As`` (not the diagonal, so that LDL needs no pivoting)."""
    size = 5
    rng = np.random.default_rng(5)
    rows, columns = np.nonzero(np.ones((size, size)))
    removed = rng.integers(0, size * size, size=size * size // 4)
    kept = np.setdiff1d(np.arange(size * size), removed)
    a = tc.variable("a", len(kept))
    A = tc.vec2tensor(a, (size, size), np.stack([rows[kept], columns[kept]], axis=1))
    removed = rng.integers(0, size * size, size=size * size // 4)
    removed = removed[rows[removed] != columns[removed]]
    kept = np.setdiff1d(np.arange(size * size), removed)
    i, j = rows[kept], columns[kept]
    on, below = i == j, i > j
    symmetric_subscripts = np.concatenate(
        [
            np.stack([i[on], j[on]], axis=1),
            np.stack([i[below], j[below]], axis=1),
            np.stack([j[below], i[below]], axis=1),
        ]
    )
    count_below = int(below.sum())
    a_s = tc.variable("as", int(on.sum()) + count_below)
    As = tc.vec2tensor(
        tc.concatenate([a_s, a_s[a_s.shape[0] - count_below :]]),
        (size, size),
        symmetric_subscripts,
    )
    expressions = [
        As,
        tc.ldl_d(tc.ldl(As)),
        tc.ldl_l(tc.ldl(As)),
        A,
        tc.lu_l(tc.lu(A)),
        tc.lu_u(tc.lu(A)),
    ]
    values = {"a": rng.random(a.shape), "as": rng.random(a_s.shape)}
    got = _compute(expressions, [a, a_s], values, backend, tmp_path)
    as_value, d, lower, a_value, lu_lower, lu_upper = got
    np.testing.assert_allclose(lower @ np.diag(d) @ lower.T, as_value, atol=1e-12)
    np.testing.assert_allclose(lu_lower @ lu_upper, a_value, atol=1e-12)
