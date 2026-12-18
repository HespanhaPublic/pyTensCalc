"""C backends (``c``, scalar instructions, and ``c-blocks``, loop nests over blocks): generated
libraries against the reference evaluator."""

from __future__ import annotations

import shutil

import numpy as np
import pytest
from test_codegen_python import (
    EXPRESSIONS,
    VALUES,
    VARIABLES,
    accumulator,
    check_accumulator,
    check_lazy_flags,
    lazy_computation,
)
from test_scalarize import (
    FACTOR_EXPRESSIONS,
    FACTOR_VARIABLES,
    MORE_EXPRESSIONS,
    MORE_VALUES,
    MORE_VARIABLES,
    _factor_values,
    zero_pivot_case,
)

import pytenscalc as tc
from pytenscalc.codegen import CSparse, compile_c, generate_c
from pytenscalc.codegen.backends.c.c_blocks import generate_c_blocks

pytestmark = pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")


@pytest.fixture(scope="module", params=[False, True], ids=["c", "c-blocks"])
def blocks(request) -> bool:
    """Whether the test runs on the backend ``c-blocks`` (else ``c``)."""
    return request.param


M = tc.variable("M", 3, 3)
W = tc.variable("W", 8, 8)
w = tc.variable("w", 8)

CASES = {
    "basic": (EXPRESSIONS, VARIABLES, VALUES),
    "more": (
        MORE_EXPRESSIONS,
        MORE_VARIABLES + [M],
        dict(MORE_VALUES, M=np.arange(9.0).reshape(3, 3) + 1),
    ),
    "factor": (FACTOR_EXPRESSIONS, FACTOR_VARIABLES + [W, w], _factor_values()),
}


def _compile(expressions, variables, name: str, tmp_path_factory, blocks: bool) -> type:
    code = CSparse()
    for variable in variables:
        code.declare_set(variable)
    for k, expression in enumerate(expressions):
        code.declare_get(expression, f"get{k}")
    return compile_c(code, name, tmp_path_factory.mktemp(name), blocks=blocks)


@pytest.fixture(scope="module")
def computations(tmp_path_factory, blocks) -> dict:
    result = {}
    for name, (expressions, variables, values) in CASES.items():
        obj = _compile(expressions, variables, name, tmp_path_factory, blocks)()
        for variable in variables:
            getattr(obj, f"set_{variable.name}")(values[variable.name])
        result[name] = obj
    return result


@pytest.mark.parametrize(
    "blocks, case, k",
    [
        pytest.param(blocks, name, k, id=f"{'c-blocks' if blocks else 'c'}-{name}-{k}")
        for blocks in (False, True)
        for name, (expressions, _, _) in CASES.items()
        for k in range(len(expressions))
        # not on c-blocks: lu(S .* mask), the mask a constant with a zero diagonal, since the
        # blocks treat constants as dense and the pivoting does not see their zeros (a known
        # limitation, tested by test_dense_constant_hides_zeros_from_pivoting)
        if not (blocks and name == "factor" and k in (0, 1, 2))
    ],
    indirect=["blocks"],
    scope="module",
)
def test_matches_evaluate(computations, blocks, case: str, k: int) -> None:
    expressions, _, values = CASES[case]
    got = getattr(computations[case], f"get{k}")()
    np.testing.assert_allclose(got, tc.evaluate(expressions[k], values), rtol=1e-10, atol=1e-12)


def test_newton_step_lq(tmp_path, blocks) -> None:
    """Port of examples/csparse/tutorialLQ.m: one Newton step solves a least-squares problem."""
    N, n = 20, 5
    A = tc.variable("A", N, n)
    b = tc.variable("b", N)
    u = tc.variable("u", n)
    J = tc.norm2(A @ u - b) + tc.norm2(u)
    g = tc.gradient(J, u)
    H = tc.hessian(J, u)
    code = CSparse()
    for variable in (A, b, u):
        code.declare_set(variable)
    code.declare_get([J, g, H], "get_Jgh")
    code.declare_get(u, "get_u")
    code.declare_copy(u, u - tc.mldivide(tc.ldl(H), g), "newton_step")
    obj = compile_c(code, "LQ", tmp_path, blocks=blocks)()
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


def test_sets_invalidate_and_instances_are_independent(tmp_path, blocks) -> None:
    A = tc.variable("A", 4, 3)
    x = tc.variable("x", 3)
    code = CSparse()
    code.declare_set(A)
    code.declare_set(x)
    code.declare_get(tc.norm2(A), "get_a")
    code.declare_get(A @ x, "get_ax")
    cls = compile_c(code, "Lazy", tmp_path, blocks=blocks)
    first, second = cls(), cls()
    first.set_A(np.ones((4, 3)))
    first.set_x(np.ones(3))
    second.set_A(2 * np.ones((4, 3)))
    second.set_x(np.ones(3))
    assert first.get_a() == 12.0
    np.testing.assert_allclose(first.get_ax(), 3.0)
    first.set_x(np.arange(3.0))
    np.testing.assert_allclose(first.get_ax(), 3.0 * np.ones(4))
    assert first.get_a() == 12.0
    assert second.get_a() == 48.0
    np.testing.assert_allclose(second.get_ax(), 6.0)


def test_sets_invalidate_only_their_groups(tmp_path, blocks) -> None:
    check_lazy_flags(compile_c(lazy_computation(), "LazyFlags", tmp_path, blocks=blocks)())


def test_unset_variable_gives_nan(tmp_path, blocks) -> None:
    x = tc.variable("x", 3)
    code = CSparse()
    code.declare_set(x)
    code.declare_get(tc.norm2(x), "get")
    obj = compile_c(code, "Unset", tmp_path, blocks=blocks)()
    assert np.isnan(obj.get())
    with pytest.raises(ValueError):
        obj.set_x(np.zeros(4))


def test_long_reductions_compile(tmp_path, blocks) -> None:
    """Reductions over more operands than the compiler's nesting limit (256 in clang)."""
    x = tc.variable("x", 600)
    expressions = [tc.norminf(x), tc.max(x), tc.min(x), tc.max(tc.maximum(x, 0))]
    code = CSparse()
    code.declare_set(x)
    code.declare_get(expressions, "get")
    obj = compile_c(code, "LongReductions", tmp_path, blocks=blocks)()
    value = np.sin(np.arange(600.0))
    obj.set_x(value)
    np.testing.assert_allclose(obj.get(), tc.evaluate(expressions, {"x": value}))


@pytest.mark.parametrize("size", [12, 13, 403])
def test_reductions_with_several_accumulators(tmp_path, blocks, size) -> None:
    """The loops of ``min``, ``max``, ``norminf`` and ``clp`` with independent accumulators
    over interleaved points give the values of one chain, also with NaNs (which ``fmin`` and
    ``fmax`` skip) and with the extremum at each position modulo the accumulators."""
    x = tc.variable("x", size)
    dx = tc.variable("dx", size)
    expressions = [tc.min(x), tc.max(x), tc.norminf(x), tc.clp(x, dx)]
    code = CSparse()
    code.declare_set(x)
    code.declare_set(dx)
    code.declare_get(expressions, "get")
    obj = compile_c(code, f"SplitReductions{size}", tmp_path, blocks=blocks)()
    assert "a0=a,a1=a,a2=a,a3=a" in (tmp_path / f"SplitReductions{size}.c").read_text()
    rng = np.random.default_rng(size)
    for position in range(5):
        value = rng.standard_normal(size)  # shape: (size,)
        value[position] = 10.0
        value[position + 1] = -10.0
        value[size - 1 - position] = np.nan
        step = rng.standard_normal(size)  # shape: (size,)
        obj.set_x(value)
        obj.set_dx(step)
        clean = value[~np.isnan(value)]
        quotients = -value / step  # shape: (size,)
        expected = [
            clean.min(),
            clean.max(),
            np.abs(clean).max(),
            quotients[(step < 0) & ~np.isnan(quotients)].min(),
        ]
        np.testing.assert_array_equal(obj.get(), expected)


def test_copy_reads_all_sources_first(tmp_path, blocks) -> None:
    x = tc.variable("x", 2)
    y = tc.variable("y", 2)
    code = CSparse()
    code.declare_set(x)
    code.declare_set(y)
    code.declare_copy([x, y], [y, x + y], "swap")
    code.declare_get([x, y], "get")
    obj = compile_c(code, "Copy", tmp_path, blocks=blocks)()
    obj.set_x([1.0, 2.0])
    obj.set_y([3.0, 4.0])
    obj.swap()
    vx, vy = obj.get()
    np.testing.assert_allclose(vx, [3.0, 4.0])
    np.testing.assert_allclose(vy, [4.0, 6.0])


def test_copy_into_variable_not_set(tmp_path, blocks) -> None:
    check_accumulator(compile_c(accumulator(), "Accumulator", tmp_path, blocks=blocks)())


def test_lu_pivot_threshold(tmp_path, blocks) -> None:
    """The C code perturbs a zero pivot of the fixed order; refinement recovers the solution."""
    M, b, values, expressions = zero_pivot_case()
    code = CSparse()
    code.declare_set(M)
    code.declare_set(b)
    code.declare_get(expressions, "get")
    obj = compile_c(code, "Guard", tmp_path, blocks=blocks)()
    obj.set_M(values["M"])
    obj.set_b(values["b"])
    plain, refined = obj.get()
    assert not np.all(np.isfinite(plain))
    np.testing.assert_allclose(refined, np.linalg.solve(values["M"], values["b"]), rtol=1e-12)


def test_cannot_return_a_factorization() -> None:
    S = tc.variable("S", 3, 3)
    code = CSparse()
    code.declare_set(S)
    code.declare_get(tc.ldl(S), "get")
    with pytest.raises(TypeError, match="factorization"):
        generate_c(code)
    with pytest.raises(TypeError, match="factorization"):
        generate_c_blocks(code)


def test_function_size_and_optimization_level(tmp_path) -> None:
    """``max_operands_per_function`` sets the size of the C functions and ``max_operands_for_o1``
    the optimization level; the values do not change."""
    code = CSparse()
    for variable in (W, w):
        code.declare_set(variable)
    code.declare_get(tc.mldivide(tc.ldl(W @ W.T + 8 * tc.eye(8)), w), "get")
    rng = np.random.default_rng(3)
    values = {"W": rng.random((8, 8)), "w": rng.random(8)}

    def parts(max_operands: int) -> int:
        source = generate_c(code, "parts", max_operands_per_function=max_operands).source
        return source.count("TC_NOINLINE static void group")

    assert parts(50) > 2 * parts(2000)
    results = []
    for name, max_operands, max_for_o1, flag in [
        ("large", 2000, 10**9, "-O1"),
        ("small", 50, 0, "-O0"),
    ]:
        cls = compile_c(
            code, name, tmp_path / name,
            max_operands_per_function=max_operands, max_operands_for_o1=max_for_o1,
        )  # fmt: skip
        assert cls.build["flags"] == [flag]
        obj = cls()
        obj.set_W(values["W"])
        obj.set_w(values["w"])
        results.append(obj.get())
    np.testing.assert_allclose(results[0], results[1], rtol=1e-12)
    np.testing.assert_allclose(results[0], tc.evaluate(code.gets[0].expressions[0], values))


@pytest.mark.parametrize("case", list(CASES))
def test_loops_give_the_same_values(case, tmp_path) -> None:
    """``min_instructions_for_loop`` writes runs of similar instructions as loops; the values are
    the same, bit for bit, as without loops."""
    expressions, variables, values = CASES[case]
    code = CSparse()
    for variable in variables:
        code.declare_set(variable)
    for k, expression in enumerate(expressions):
        code.declare_get(expression, f"get{k}")
    assert "ptrdiff_t i;" not in generate_c(code, "none", min_instructions_for_loop=0).source
    assert "ptrdiff_t i;" in generate_c(code, "loops", min_instructions_for_loop=2).source
    results = []
    for name, min_length in [("none", 0), ("loops", 2)]:
        obj = compile_c(code, name, tmp_path / name, min_instructions_for_loop=min_length)()
        for variable in variables:
            getattr(obj, f"set_{variable.name}")(values[variable.name])
        results.append([getattr(obj, f"get{k}")() for k in range(len(expressions))])
    for without, with_loops in zip(*results):
        np.testing.assert_array_equal(with_loops, without)


def test_segments_of_array_match_list() -> None:
    from pytenscalc.codegen.backends.c.c_backend import _segments

    rows = [(0, 5), (1, 6), (2, 7), (4, 8), (6, 9), (7, 0), (9, 0), (11, 0)]
    expected = [(0, 3), (3, 2), (5, 3)]
    assert _segments(rows) == expected
    assert _segments(np.array(rows)) == expected
    assert _segments(rows, [1, 1, 1, 1, -1, -1, -1, -1]) == [(0, 3), (3, 1), (4, 2), (6, 2)]


def test_rebuild_into_the_same_folder(tmp_path) -> None:
    """A different computation built under the same name into the same folder, while the first
    library is loaded, runs its own code (a library is never loaded twice from one path), and
    replaces the first library's file."""
    from pytenscalc.codegen.backends.c.c_backend import _library_suffix

    y = tc.variable("y", 2)
    values = []
    instances = []
    for factor in (2.0, 3.0):
        code = CSparse()
        code.declare_set(y)
        code.declare_get(factor * y, "get")
        instance = compile_c(code, "same", tmp_path)()
        instance.set_y(np.array([1.0, 2.0]))
        values.append(instance.get())
        instances.append(instance)
    np.testing.assert_array_equal(values[0], [2.0, 4.0])
    np.testing.assert_array_equal(values[1], [3.0, 6.0])
    assert len(list(tmp_path.glob(f"same-*{_library_suffix()}"))) == 1
