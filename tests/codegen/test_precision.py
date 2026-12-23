"""Computations with parts in single precision (``tc.single``, ``tc.double``)."""

from __future__ import annotations

import platform
import shutil

import numpy as np
import pytest

import pytenscalc as tc
from pytenscalc.codegen.backends.c.c_backend import compile_c, generate_c
from pytenscalc.codegen.backends.c.c_blocks import generate_c_blocks
from pytenscalc.codegen.core.computation import Computation

needs_cc = pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
C_BACKENDS = [
    pytest.param(blocks, options, id=name)
    for name, blocks, options in (
        ("c", False, {}),
        ("c, no reuse", False, {"reuse_memory": False}),
        ("c, no loops", False, {"min_instructions_for_loop": 0}),
        ("c-blocks", True, {}),
        ("c-blocks, unrolled", True, {"unroll_loops": 4}),
    )
]
n = 12
A = tc.variable("A", n, n)
b = tc.variable("b", n)
_rng = np.random.default_rng(0)
A0 = _rng.standard_normal((n, n))
b0 = _rng.standard_normal(n)
W = A @ A.T + 5 * tc.eye(n, n)
W0 = A0 @ A0.T + 5 * np.eye(n)
VALUES = {"A": A0, "b": b0}


def _computation(expressions: list[tc.Expression]) -> Computation:
    code = Computation()
    code.declare_set(A, "set_A")
    code.declare_set(b, "set_b")
    code.declare_get(expressions, "get_all")
    return code


def _run(expressions, tmp_path, blocks, options):
    computation = compile_c(
        _computation(expressions), "precision", folder=tmp_path, blocks=blocks, **options
    )()
    computation.set_A(A0)
    computation.set_b(b0)
    result = computation.get_all()
    return result if len(expressions) > 1 else [result]


EXPRESSIONS = {
    "sum of products": tc.single(A) @ tc.single(b),
    "function": 2 * tc.exp(tc.single(b)) + 1,
    "reduction": tc.norminf(tc.single(b)),
    "minimum": tc.min(tc.single(A) + 0.1),
    "constants": tc.concatenate([tc.single(b), tc.single(b)[:3] + 0.3], axis=0) * 0.1,
    "indexing": tc.single(A)[2:5, :].T,
    "diagonal": tc.ldl_d(tc.ldl(tc.single(W))),
}


@needs_cc
@pytest.mark.parametrize("blocks, options", C_BACKENDS)
def test_values_are_single(blocks, options, tmp_path) -> None:
    """The values computed from single ones are float32 numbers, close to those in double."""
    single = _run(list(EXPRESSIONS.values()), tmp_path, blocks, options)
    exact = tc.evaluate([tc.substitute(e, b, b) for e in EXPRESSIONS.values()], VALUES)
    for name, value, reference in zip(EXPRESSIONS, single, exact):
        assert np.array_equal(value, np.float32(value)), name
        np.testing.assert_allclose(value, reference, rtol=1e-4, atol=1e-5, err_msg=name)


@needs_cc
@pytest.mark.parametrize("blocks, options", C_BACKENDS)
def test_refinement_recovers_double(blocks, options, tmp_path) -> None:
    """Factors and solves in single, with the residual in double: the first solution has single's
    accuracy, and two steps of refinement with the same factors reach double's."""
    for factorize in (tc.ldl, tc.lu):
        factor = factorize(tc.single(W))
        solutions = [tc.double(tc.solve(factor, tc.single(b)))]
        for _ in range(2):
            x = solutions[-1]
            solutions.append(x + tc.solve(factor, tc.single(b - W @ x)))
        first, _, refined = _run(solutions, tmp_path, blocks, options)
        exact = np.linalg.solve(W0, b0)
        assert 1e-10 < np.abs(first - exact).max() < 1e-5
        np.testing.assert_allclose(refined, exact, atol=1e-13)


@needs_cc
@pytest.mark.parametrize("precision", ["double", "single"])
def test_same_precisions_on_every_backend(precision, tmp_path) -> None:
    """Which outputs are single is the same on every backend, arrays of constants included."""
    from pytenscalc.codegen.backends.python.python_backend import compile_python
    from pytenscalc.solvers.optimize_solver import _value_format

    table = tc.constant(np.linspace(0.1, 1.3, n))
    expressions = [
        tc.single(b) + table, tc.single(b) * table + b, tc.double(b) * table, b * table,
        tc.single(W) @ table, tc.double(tc.single(b)) / 3, tc.exp(tc.single(b)[2:7]) * 0.1,
        tc.ldl_d(tc.ldl(tc.single(W))), tc.solve(tc.lu(tc.double(W)), tc.single(b)),
        tc.solve(tc.lu(tc.single(W)), tc.single(b)), tc.sum_squares(tc.single(b)), tc.sum(table * 0.7),
    ]  # fmt: skip
    code = Computation(precision)
    code.declare_set(A, "set_A")
    code.declare_set(b, "set_b")
    for k, expression in enumerate(expressions):
        code.declare_get(expression, f"get{k}")
    computations = {
        "c": compile_c(code, "same", tmp_path / "c")(),
        "c-blocks": compile_c(code, "same", tmp_path / "blocks", blocks=True)(),
        **{
            name: compile_python(code, "Same", value_format=_value_format(name))()
            for name in ("python", "python-sparse", "python-scipy")
        },
    }
    singles = {}
    for name, computation in computations.items():
        computation.set_A(A0)
        computation.set_b(b0)
        values = [np.asarray(getattr(computation, f"get{k}")()) for k in range(len(expressions))]
        singles[name] = [bool(np.all(v == np.float32(v))) for v in values]
    default = precision == "single"
    expected = [True, default, False, default, True, False, True, True, False, True, True, default]
    assert singles == dict.fromkeys(computations, expected)


@needs_cc
@pytest.mark.parametrize("blocks, options", C_BACKENDS)
def test_mixed_operands_give_double(blocks, options, tmp_path) -> None:
    """An operation with a double operand is computed in double."""
    values = _run([tc.single(b) * b, tc.double(tc.single(b)) / 3], tmp_path, blocks, options)
    np.testing.assert_allclose(values[0], np.float32(b0) * b0, rtol=1e-15)
    np.testing.assert_allclose(values[1], np.float64(np.float32(b0)) / 3, rtol=1e-15)


@needs_cc
@pytest.mark.parametrize("blocks", [False, True])
def test_copies_through_single(blocks, tmp_path) -> None:
    """A copy whose source is in single precision rounds the value of the variable, in double."""
    code = Computation()
    code.declare_set(b, "set_b")
    code.declare_copy(b, tc.single(b), "round_b")
    code.declare_get(b, "get_b")
    computation = compile_c(code, "copies", folder=tmp_path, blocks=blocks)()
    computation.set_b(b0)
    computation.round_b()
    assert np.array_equal(computation.get_b(), np.float64(np.float32(b0)))


def test_only_with_singles() -> None:
    """The code of a computation without ``tc.single`` has no float array."""
    for generate in (generate_c, generate_c_blocks):
        assert "float *f" not in generate(_computation([W @ b])).source
        assert "float *f" in generate(_computation([tc.single(b) * 2])).source


@pytest.mark.parametrize("value_format", ["python", "python-sparse", "python-scipy"])
def test_python_backends(value_format) -> None:
    from pytenscalc.codegen.backends.python.python_backend import compile_python
    from pytenscalc.solvers.optimize_solver import _value_format

    x = tc.double(tc.solve(tc.ldl(tc.single(W)), tc.single(b)))
    code = _computation([x, tc.single(b)])
    computation = compile_python(code, "Mixed", value_format=_value_format(value_format))()
    computation.set_A(A0)
    computation.set_b(b0)
    solution, rounded = computation.get_all()
    assert np.array_equal(rounded, np.float32(b0))
    assert 1e-10 < np.abs(solution - np.linalg.solve(W0, b0)).max() < 1e-5


def test_gradient() -> None:
    """The derivative of the conversions is 1."""
    gradient = tc.gradient(tc.sum(tc.square(tc.double(tc.single(b)))), b)
    np.testing.assert_allclose(tc.evaluate(gradient, VALUES), 2 * b0, rtol=1e-6)


@pytest.mark.parametrize("backend", ["python", "python-sparse", "python-scipy", "c", "c-blocks"])
def test_default_single_overruled_by_double(backend, tmp_path) -> None:
    """With ``Computation("single")`` the variables are rounded, and what follows a ``tc.double`` is
    computed in double."""
    from pytenscalc.codegen.backends.python.python_backend import compile_python
    from pytenscalc.solvers.optimize_solver import _value_format

    code = Computation("single")
    code.declare_set(b, "set_b")
    code.declare_get([b / 3, tc.double(b) / 3, tc.double(b) + b / 3], "get_all")
    if backend.startswith("python"):
        computation = compile_python(code, "Default", value_format=_value_format(backend))()
    elif shutil.which("cc") is None:
        pytest.skip("needs a C compiler")
    else:
        computation = compile_c(code, "default", tmp_path, blocks=backend == "c-blocks")()
    computation.set_b(b0)
    third, exact, mixed = computation.get_all()
    rounded = np.float64(np.float32(b0))
    np.testing.assert_array_equal(third, np.float32(b0) / np.float32(3))
    np.testing.assert_allclose(exact, rounded / 3, rtol=1e-15)
    np.testing.assert_allclose(mixed, rounded + third, rtol=1e-15)


@needs_cc
@pytest.mark.parametrize("blocks", [False, True])
def test_subnormal_numbers_are_flushed(blocks, tmp_path) -> None:
    """Values in single precision below the smallest normal float become 0, and the processor's
    mode is restored after the computation."""
    code = Computation()
    code.declare_set(b, "set_b")
    code.declare_get([tc.single(b) * 1e-20, b * 1e-300], "get_all")
    computation = compile_c(code, "subnormal", tmp_path, blocks=blocks)()
    computation.set_b(np.full(n, 1e-20))
    flushed, _ = computation.get_all()
    if platform.machine().lower() in ("x86_64", "amd64", "arm64", "aarch64"):
        np.testing.assert_array_equal(flushed, 0)
    assert np.full(1, 1e-300)[0] * 1e-10 > 0
