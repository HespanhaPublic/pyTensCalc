"""Python/numpy backend: generated classes against the reference evaluator, in every value
format."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
import scipy.sparse
from helpers import random_values

import pytenscalc as tc
from pytenscalc.codegen import Computation, compile_python, generate_python
from pytenscalc.codegen.backends.python import VALUE_FORMATS, load_python, write_python

A = tc.variable("A", 4, 3)
x = tc.variable("x", 3)
y = tc.variable("y", 4)
S = tc.variable("S", 3, 3)
s = tc.variable("s")
VARIABLES = [A, x, y, S, s]
VALUES = random_values(VARIABLES, seed=5)

SPD = S @ S.T + 3 * tc.eye(3)

EXPRESSIONS = [
    A @ x,
    tc.sum_squares(A @ x - y),
    tc.gradient(tc.sum_squares(A @ x - y), x),
    tc.hessian(tc.sum_squares(A @ x - y), x),
    x * x + s,
    A[1:3, ::2],
    A.reshape(2, 6),
    tc.concatenate([x, y]),
    tc.diag(x, 1),
    tc.vec2tensor(x, (2, 2), [[0, 0], [1, 1], [0, 1]]),
    tc.exp(x) / (1 + tc.square(x)),
    tc.abs(x) ** 2.5,
    s / x,
    A.T,
    tc.max(A, 0),
    tc.maximum(x, 0.0),
    tc.where(tc.sum(x), x, 2.0),
    tc.where(tc.sum(x) - tc.sum(x), tc.log(-x * x), x),
    tc.solve(tc.ldl(SPD), x),
    tc.logdet(tc.lu(SPD)),
    tc.inv(tc.ldl(SPD)),
    tc.gradient(tc.logdet(tc.ldl(SPD)), S),
    tc.hessian(tc.logdet(tc.ldl(SPD + 0.5 * S)), S),  # nonsymmetric: derivatives of the lower part
    tc.largest_step(x * x + 1, -x),
    tc.constant([[1.0, 2.0], [3.0, 4.0]]) @ x[:2],
    tc.timeseries.derivative(A, s),
    tc.timeseries.integral(A, s),
    tc.timeseries.integrate(A, y, s, method="trapezoidal"),
    tc.timeseries.cross(A.T, tc.exp(A.T)),
    tc.timeseries.rotation(A, S),
    tc.timeseries.ode(A, tc.sin, s, method="rk4"),
]


def _compile_all(expressions: list[tc.Expression], value_format: str) -> object:
    code = Computation()
    for variable in VARIABLES:
        code.declare_set(variable)
    code.declare_get(expressions, "get_all")
    cls = compile_python(code, "AllExpressions", None, VALUE_FORMATS[value_format])
    obj = cls()
    for variable in VARIABLES:
        getattr(obj, f"set_{variable.name}")(VALUES[variable.name])
    return obj


@pytest.mark.parametrize("value_format", VALUE_FORMATS)
@pytest.mark.parametrize("k", range(len(EXPRESSIONS)))
def test_matches_evaluate(k: int, value_format: str) -> None:
    obj = _compile_all([EXPRESSIONS[k]], value_format)
    np.testing.assert_allclose(obj.get_all(), tc.evaluate(EXPRESSIONS[k], VALUES), atol=1e-12)


@pytest.mark.parametrize("value_format", VALUE_FORMATS)
def test_many_outputs_at_once(value_format: str) -> None:
    obj = _compile_all(EXPRESSIONS, value_format)
    for got, expected in zip(obj.get_all(), tc.evaluate(EXPRESSIONS, VALUES)):
        np.testing.assert_allclose(got, expected, atol=1e-12)


@pytest.mark.parametrize("value_format", VALUE_FORMATS)
def test_newton_step_lq(value_format: str) -> None:
    """Port of examples/csparse/tutorialLQ.m: one Newton step solves a least-squares problem."""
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
    code.declare_get([J, g, H], "get_Jgh")
    code.declare_get(u, "get_u")
    code.declare_copy(u, u - tc.solve(tc.ldl(H), g), "newton_step")
    obj = compile_python(code, "LQ", None, VALUE_FORMATS[value_format])()
    rng = np.random.default_rng(0)
    vA = rng.normal(size=(N, n))
    vb = rng.normal(size=N)
    obj.set_A(vA)
    obj.set_b(vb)
    obj.set_u(np.zeros(n))
    J0, _, H0 = obj.get_Jgh()
    np.testing.assert_allclose(H0, 2 * (vA.T @ vA + np.eye(n)))
    obj.newton_step()
    J1, g1, _ = obj.get_Jgh()
    optimum = np.linalg.solve(vA.T @ vA + np.eye(n), vA.T @ vb)
    np.testing.assert_allclose(obj.get_u(), optimum)
    np.testing.assert_allclose(g1, 0, atol=1e-10)
    assert J1 < J0


def test_lazy_recomputation() -> None:
    code = Computation()
    code.declare_set(A)
    code.declare_set(x)
    code.declare_get(tc.sum_squares(A), "get_a")
    code.declare_get(A @ x, "get_ax")
    obj = compile_python(code, "Lazy")()
    calls: list[str] = []
    for name in dir(obj):
        if name.startswith("_group"):
            method = getattr(obj, name)

            def traced(method=method, name=name) -> None:
                calls.append(name)
                method()

            setattr(obj, name, traced)
    obj.set_A(np.ones((4, 3)))
    obj.set_x(np.ones(3))
    obj.get_a()
    obj.get_ax()
    first = list(calls)
    calls.clear()
    obj.get_a()
    obj.get_ax()
    assert calls == []  # nothing changed
    obj.set_x(np.zeros(3))
    obj.get_a()
    assert calls == []  # norm2(A) does not depend on x
    obj.get_ax()
    assert len(calls) == 1
    assert len(first) == 2


def lazy_computation() -> Computation:
    """Sets of ``A`` and ``x``, gets of ``norm2(A)`` (not depending on ``x``) and ``A @ x``."""
    code = Computation()
    code.declare_set(A)
    code.declare_set(x)
    code.declare_get(tc.sum_squares(A), "get_a")
    code.declare_get(A @ x, "get_ax")
    return code


def check_lazy_flags(obj: object) -> None:
    """A set clears the valid flags of the groups that depend on it, and only those; a get
    computes only the groups it needs (the flags of the others stay as they are)."""
    obj.set_A(np.ones((4, 3)))
    obj.set_x(np.ones(3))
    assert float(obj.get_a()) == 12.0
    obj.get_ax()
    assert all(bool(v) for v in obj._valid)
    obj.set_x(np.arange(3.0))
    stale = [not bool(v) for v in obj._valid]
    assert any(stale) and not all(stale)  # the groups of norm2(A) stay valid
    assert float(obj.get_a()) == 12.0
    assert [not bool(v) for v in obj._valid] == stale  # norm2(A) computed nothing
    np.testing.assert_allclose(obj.get_ax(), 3.0 * np.ones(4))
    assert all(bool(v) for v in obj._valid)


@pytest.mark.parametrize("value_format", VALUE_FORMATS)
def test_lazy_flags(value_format: str) -> None:
    check_lazy_flags(
        compile_python(lazy_computation(), "Lazy", None, VALUE_FORMATS[value_format])()
    )


def test_unset_variable_is_an_error() -> None:
    code = Computation()
    code.declare_set(A)
    code.declare_get(A @ x, "get")
    with pytest.raises(ValueError, match="never set or copied into"):
        generate_python(code, "Bad")


def accumulator() -> Computation:
    """A sum ``total`` that is only copied into, never set (as the gradients of tutorialNN1)."""
    total = tc.variable("total", 2)
    step = tc.variable("step", 2)
    code = Computation()
    code.declare_set(step)
    code.declare_copy(total, tc.as_dense(tc.zeros(2)), "reset")
    code.declare_copy(total, total + step, "accumulate")
    code.declare_get([total, tc.sum_squares(total)], "get")
    return code


def check_accumulator(obj: object) -> None:
    """Values of the computation of :func:`accumulator`: NaN before the reset, then the sums."""
    assert not hasattr(obj, "set_total")
    total, norm = obj.get()
    assert np.all(np.isnan(total)) and np.isnan(norm)
    obj.reset()
    obj.set_step([1.0, 2.0])
    obj.accumulate()
    obj.set_step([3.0, -1.0])
    obj.accumulate()
    total, norm = obj.get()
    np.testing.assert_allclose(total, [4.0, 1.0])
    np.testing.assert_allclose(norm, 17.0)


@pytest.mark.parametrize("value_format", sorted(VALUE_FORMATS))
def test_copy_into_variable_not_set(value_format: str) -> None:
    code = accumulator()
    check_accumulator(compile_python(code, "Accumulator", None, VALUE_FORMATS[value_format])())


def test_set_checks_shape() -> None:
    code = Computation()
    code.declare_set(x)
    code.declare_get(x * 2, "get")
    obj = compile_python(code, "Shape")()
    with pytest.raises(ValueError):
        obj.set_x(np.zeros(4))


def test_generated_source_is_saved(tmp_path) -> None:
    code = Computation()
    code.declare_set(x)
    code.declare_get(tc.sum_squares(x), "get_norm")
    path = tmp_path / "generated.py"
    cls = compile_python(code, "Saved", path)
    assert "class Saved" in path.read_text()
    obj = cls()
    obj.set_x([1.0, 2.0, 2.0])
    assert obj.get_norm() == 9.0


def test_saved_module_with_data_loads_alone(tmp_path) -> None:
    """A format that keeps data out of the source saves it next to the module, which then imports
    on its own."""
    import importlib.util

    code = Computation()
    code.declare_set(A)
    code.declare_set(x)
    code.declare_get(tc.sum_squares(A @ x), "get_norm")
    path = tmp_path / "saved_sparse.py"
    compile_python(code, "SavedSparse", path, VALUE_FORMATS["python-sparse"])
    assert path.with_suffix(".pkl").exists()
    spec = importlib.util.spec_from_file_location("saved_sparse", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    obj = module.SavedSparse()
    obj.set_A(VALUES["A"])
    obj.set_x(VALUES["x"])
    np.testing.assert_allclose(obj.get_norm(), np.sum((VALUES["A"] @ VALUES["x"]) ** 2))


# --- sparse values (the SciPy format keeps these sparse; the other formats see them dense) -----

P_VALUE = np.array([[1.0, 0, 2], [0, 0, 3], [4, 0, 0], [0, 5, 0]])  # shape: (4, 3)
P = tc.constant(scipy.sparse.csr_array(P_VALUE))
D = tc.diag(x)
E = tc.eye(3)

SPARSE_EXPRESSIONS = {
    "P @ x": P @ x,
    "P.T @ y": P.T @ y,
    "P @ S": P @ S,
    "S @ D": S @ D,
    "P * A": P * A,
    "P.T @ P": P.T @ P,
    "D @ D + E": D @ D + E,
    "D + S": D + S,
    "s * D": s * D,
    "cat": tc.concatenate([P, A], axis=1),
    "cat sparse": tc.concatenate([P, P @ D], axis=0),
    "subsref": P[1:3, ::2],
    "reshape": P.reshape(2, 6),
    "transpose": (P @ D).T,
    "square": tc.square(D),
    "exp": tc.exp(D),
    "divide": D / (S * S + 1),
    "sum_squares": tc.sum_squares(P * A),
    "quad_over_lin": tc.quad_over_lin(P @ D, 1 + y * y, axis=1),
    "quadratic form": tc.tprod(x, (-1,), D @ S, (-1, -2), x, (-2,)),
    "diagonal": tc.diag(D @ S),
    "row sums": tc.tprod(P, (1, -1)),
    "outer": tc.tprod(P @ x, (1,), x, (2,)),
    "as_dense": tc.as_dense(D),
    "max": tc.max(P @ D, 0),
    "solve": tc.solve(tc.ldl(SPD + D @ D), x),
    "solve lu": tc.solve(tc.lu(SPD + P.T @ P), x),
    "logdet": tc.logdet(tc.ldl(SPD + D @ D)),
    "gradient": tc.gradient(tc.sum_squares(P @ (x * x) - y), x),
    "hessian": tc.hessian(tc.sum_squares(P @ (x * x) - y), x),
}

# storage chosen by the SciPy format for some of them
SPARSE_STORAGE = {
    "P @ x": "dense",
    "P @ S": "dense",
    "S @ D": "dense",
    "P * A": "sparse",
    "P.T @ P": "sparse",
    "D @ D + E": "sparse",
    "D + S": "dense",
    "s * D": "sparse",
    "cat": "sparse",
    "subsref": "sparse",
    "reshape": "sparse",
    "transpose": "sparse",
    "square": "sparse",
    "exp": "dense",
    "divide": "sparse",
    "as_dense": "dense",
}


@pytest.mark.parametrize("value_format", VALUE_FORMATS)
@pytest.mark.parametrize("name", SPARSE_EXPRESSIONS)
def test_sparse_values_match_evaluate(name: str, value_format: str) -> None:
    expression = SPARSE_EXPRESSIONS[name]
    obj = _compile_all([expression], value_format)
    np.testing.assert_allclose(obj.get_all(), tc.evaluate(expression, VALUES), atol=1e-12)


@pytest.mark.parametrize("name", SPARSE_STORAGE)
def test_scipy_format_storage(name: str) -> None:
    from pytenscalc.codegen.backends.python.formats import ScipyFormat

    code = Computation()
    for variable in VARIABLES:
        code.declare_set(variable)
    code.declare_get(SPARSE_EXPRESSIONS[name], "get_all")
    graph = code.graph()
    value_format = ScipyFormat(code, graph)
    k = graph.index[SPARSE_EXPRESSIONS[name].key]
    assert value_format.storage[k] == SPARSE_STORAGE[name]


def test_scipy_format_ldl_reuses_analysis() -> None:
    """QDLDL's ordering and analysis are kept while the pattern does not change, and ``ldl_l`` and
    ``ldl_d`` are its factors: ``matrix = ldl_l diag(ldl_d) ldl_l'``."""
    from pytenscalc.codegen.backends.python import runtime

    factor = tc.ldl(SPD + D @ D)
    code = Computation()
    for variable in VARIABLES:
        code.declare_set(variable)
    code.declare_get([tc.solve(factor, x), tc.ldl_l(factor), tc.ldl_d(factor)], "get_all")
    obj = compile_python(code, "Factor", None, VALUE_FORMATS["python-scipy"])()
    rng = np.random.default_rng(1)
    for _ in range(3):
        values = {name: rng.normal(size=v.shape) for name, v in VALUES.items()}
        for variable in VARIABLES:
            getattr(obj, f"set_{variable.name}")(values[variable.name])
        solution, lower, diagonal = obj.get_all()
        matrix = values["S"] @ values["S"].T + 3 * np.eye(3) + np.diag(values["x"] ** 2)
        np.testing.assert_allclose(matrix @ solution, values["x"], atol=1e-10)
        np.testing.assert_allclose(lower @ np.diag(diagonal) @ lower.T, matrix, atol=1e-10)
    (factor_value,) = [v for v in vars(obj).values() if isinstance(v, runtime.ScipyFactor)]
    assert factor_value.analyses == 1


@pytest.mark.parametrize("name", ["python-sparse", "python-scipy"])
def test_ldl_without_correct_digits_is_solved_with_pivoting(name: str) -> None:
    """A tiny first pivot, 1e-20, takes every digit of the solution of an LDL without pivoting: the
    system is then solved with pivoting, and the inertia still comes from the LDL."""
    matrix = tc.variable("M", 2, 2)
    b = tc.variable("b", 2)
    code = Computation()
    code.declare_set(matrix)
    code.declare_set(b)
    factor = tc.ldl(matrix)
    code.declare_get([tc.solve(factor, b), tc.ldl_d(factor)], "get_all")
    obj = compile_python(code, "Pivoting", None, VALUE_FORMATS[name])()
    obj.set_b(np.array([1.0, 2.0]))
    for value in ([[1e-20, 1.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1e-20]]):
        obj.set_M(np.array(value))
        solution, diagonal = obj.get_all()
        np.testing.assert_allclose(np.array(value) @ solution, [1.0, 2.0], atol=1e-12)
        assert sorted(np.sign(diagonal)) == [-1.0, 1.0]


def test_scipy_ldl_of_zero_matrix_fails() -> None:
    """A matrix whose lower triangle stores no entry (all zeros, as the trial dual matrix of a full
    affine step can be) gives a failed factorization, not an IndexError."""
    import scipy.sparse as sp

    from pytenscalc.codegen.backends.python import runtime
    from pytenscalc.codegen.core.orderings import VanishingPivotWarning

    upper = runtime._upper_with_diagonal(sp.csr_array((3, 3)))
    np.testing.assert_array_equal(upper.toarray(), np.zeros((3, 3)))
    assert upper.nnz == 3  # explicit zeros on the diagonal, as QDLDL needs
    lower = sp.tril(sp.csr_array(np.array([[2.0, 0, 0], [1, 0, 0], [0, 0, 3]])), format="csr")
    np.testing.assert_array_equal(
        runtime._upper_with_diagonal(lower).toarray(), [[2, 1, 0], [0, 0, 0], [0, 0, 3]]
    )
    with pytest.warns(VanishingPivotWarning):
        assert runtime.ScipyFactor("ldl").factor(np.zeros((3, 3))).failed


def test_copy_destination_shape() -> None:
    """A copy into a variable whose name is set with another shape is an error."""
    a = tc.variable("a", 3)
    b = tc.variable("b", 4)
    code = Computation()
    code.declare_set(a)
    code.declare_set(b)
    code.declare_copy(tc.variable("a", 4), b, "copy_b")
    with pytest.raises(ValueError, match="shapes"):
        code.graph()


@pytest.mark.parametrize("value_format", sorted(VALUE_FORMATS))
def test_lu_pivot_threshold_is_ignored(value_format: str) -> None:
    """The Python formats pivot at run time: an LU with a pivot threshold solves exactly, even
    with a zero diagonal."""
    M = tc.variable("M", 3, 3)
    b = tc.variable("b", 3)
    code = Computation()
    code.declare_set(M)
    code.declare_set(b)
    code.declare_get(tc.solve(tc.lu(M, pivot_threshold=1e-8), b), "get")
    obj = compile_python(code, "Guard", None, VALUE_FORMATS[value_format])()
    matrix = np.array([[0.0, 2.0, 1.0], [1.0, 1.0, 0.0], [3.0, 0.0, 1.0]])
    obj.set_M(matrix)
    obj.set_b([1.0, 2.0, 3.0])
    np.testing.assert_allclose(obj.get(), np.linalg.solve(matrix, [1.0, 2.0, 3.0]), rtol=1e-12)


def test_code_statistics(tmp_path) -> None:
    """The class of a computation has the statistics of its code generation."""
    A = tc.variable("A", (3, 3))
    x = tc.variable("x", 3)
    code = Computation()
    code.declare_set(A)
    code.declare_set(x)
    code.declare_get(A @ x, "get_y")
    without_file = compile_python(code, "Stats").code_statistics
    assert set(without_file) == {"graph"}
    assert without_file["graph"]["nodes_by_kind"]["variable"] == 2
    statistics = compile_python(code, "Stats", tmp_path / "Stats.py").code_statistics
    assert statistics["files"]["Stats.py"]["lines"] > 0


@pytest.mark.parametrize("value_format", list(VALUE_FORMATS))
def test_reductions_of_nan(value_format) -> None:
    """``min``, ``max`` and ``norminf`` of values with a NaN are NaN, as in numpy and the C code
    (a NaN pivot makes the smallest inequality of a solver NaN, outside)."""
    x = tc.variable("x", 4)
    code = Computation()
    code.declare_set(x)
    code.declare_get([tc.min(x), tc.max(x), tc.norminf(x)], "get")
    obj = compile_python(code, "NanReductions", value_format=VALUE_FORMATS[value_format])()
    obj.set_x(np.array([1.0, np.nan, -2.0, 3.0]))
    np.testing.assert_array_equal([float(v) for v in obj.get()], [np.nan] * 3)


@pytest.mark.parametrize("value_format", list(VALUE_FORMATS))
def test_write_and_load_round_trip(value_format, tmp_path) -> None:
    """A class saved by ``write_python`` and read back by ``load_python`` gives the outputs of
    ``compile_python``'s class on random inputs; a saved module that keeps data in its pickle
    file also runs when imported on its own."""
    code = Computation()
    for variable in VARIABLES:
        code.declare_set(variable)
    code.declare_get(EXPRESSIONS, "get_all")
    path = tmp_path / "RoundTrip.py"
    write_python(code, "RoundTrip", path, VALUE_FORMATS[value_format])
    loaded = load_python(path, "RoundTrip")
    compiled = compile_python(code, "RoundTrip", None, VALUE_FORMATS[value_format])
    classes = [loaded, compiled]
    data_file = path.with_suffix(".pkl")
    if data_file.exists():
        specification = importlib.util.spec_from_file_location("round_trip_module", path)
        assert specification is not None and specification.loader is not None
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        classes.append(module.RoundTrip)
    for seed in range(3):
        values = random_values(VARIABLES, seed=seed)
        outputs = []
        for cls in classes:
            obj = cls()
            for variable in VARIABLES:
                getattr(obj, f"set_{variable.name}")(values[variable.name])
            outputs.append(obj.get_all())
        for other in outputs[1:]:
            for got, expected in zip(other, outputs[0]):
                np.testing.assert_array_equal(_dense(got), _dense(expected))


def _dense(value) -> np.ndarray:
    """A value of a get as a dense array (the sparse formats may return scipy matrices)."""
    return value.toarray() if scipy.sparse.issparse(value) else np.asarray(value)


@pytest.mark.parametrize("value_format", VALUE_FORMATS)
def test_single_precision_matches_evaluate(value_format: str) -> None:
    """In single precision, every value the class stores is float32, the gets return float64,
    and the values match the reference evaluator (in double) to about float32's precision."""
    code = Computation("single")
    for variable in VARIABLES:
        code.declare_set(variable)
    code.declare_get(EXPRESSIONS, "get_all")
    cls = compile_python(code, "Single", None, VALUE_FORMATS[value_format])
    obj = cls()
    for variable in VARIABLES:
        getattr(obj, f"set_{variable.name}")(VALUES[variable.name])
    got = obj.get_all()
    expected = tc.evaluate(EXPRESSIONS, VALUES)
    for k, (value, reference) in enumerate(zip(got, expected)):
        assert value.dtype == np.float64, k
        scale = max(1.0, float(np.max(np.abs(reference), initial=0.0)))
        np.testing.assert_allclose(value, reference, rtol=0, atol=1e-5 * scale, err_msg=str(k))
    stored = [v for name, v in vars(obj).items() if isinstance(v, np.ndarray)]
    assert stored and all(v.dtype == np.float32 for v in stored)
