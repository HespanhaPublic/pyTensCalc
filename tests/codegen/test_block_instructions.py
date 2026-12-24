"""Block instructions (step 3 of the developer notes, "The backend c-blocks"): expanded into
scalar instructions, they give the values of ``scalarize`` to rounding on every node, and their
number does not grow with the sizes."""

from __future__ import annotations

import contextlib
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
from test_blocks import BENCHMARKS, EXPRESSIONS, VARIABLES, _benchmark, _code

import pytenscalc as tc
from pytenscalc.codegen.core.block_instructions import (
    FACTORIZATION_KINDS,
    BlockInstruction,
    block_instructions,
    expand,
)
from pytenscalc.codegen.core.blocks import MAX_SPLIT, _Join, block_sparsities
from pytenscalc.codegen.core.computation import Computation
from pytenscalc.codegen.core.interpreter import run_instructions
from pytenscalc.codegen.core.scalarization import scalarize

FACTORS = ("ldl", "lu", "lu_sym")  # values depend on the ordering, which follows the patterns

A = tc.variable("A", 3, 4)
B = tc.variable("B", 4, 2)
x = tc.variable("x", 4)
S = tc.variable("S", 3, 3)
w = tc.variable("w", 3)
s = tc.variable("s")

# expressions with symmetric, transposed or uniform values
MORE_EXPRESSIONS = [
    A.T @ A,
    tc.tprod(x, (1,), x, (2,)),
    A.T @ tc.diag(w) @ A,
    S + S.T,
    (S + S.T) @ x[:3],
    x[:3] @ (S + S.T),
    tc.diag(x) @ B,
    B.T @ tc.diag(x),
    s * tc.eye(4),
    tc.ones(3, 3) @ S,
]


def _values(graph, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {n.name: rng.normal(size=n.shape) for n in graph.nodes if n.kind == "variable"}


def _check(code: Computation, scan_constants: bool | None = None) -> None:
    """Every node's value from the expanded block instructions against scalarize's (with the
    nonzeros of constants listed, as scalarize does, when ``scan_constants``)."""
    graph = code.graph()
    program = block_instructions(graph, block_sparsities(graph, scan_constants=scan_constants))
    table, sparsities = expand(program)
    reference = scalarize(graph)
    values = _values(graph)
    found = run_instructions(table, values)
    expected = run_instructions(reference.table, values)
    for node, got, want in zip(graph.nodes, sparsities, reference.sparsities):
        if node.kind in FACTORS:
            continue
        np.testing.assert_allclose(
            got.value(found),
            want.value(expected),
            rtol=1e-9,
            atol=1e-9,
            equal_nan=True,
            err_msg=f"value of {node.kind}",
        )


@pytest.mark.parametrize("k", range(len(EXPRESSIONS)))
def test_values_match_scalarize(k: int) -> None:
    _check(_code([EXPRESSIONS[k]]))


def _more_code(expressions: list[tc.Expression]) -> Computation:
    code = Computation()
    for variable in [*VARIABLES, w]:
        code.declare_set(variable)
    code.declare_get(expressions, "get_all")
    return code


@pytest.mark.parametrize("k", range(len(MORE_EXPRESSIONS)))
def test_symmetric_and_transposed_values(k: int) -> None:
    _check(_more_code([MORE_EXPRESSIONS[k]]))


def test_marks_save_instructions() -> None:
    program = block_instructions(_more_code(MORE_EXPRESSIONS).graph())
    assert program.triangular_blocks >= 4  # A' A, x x', A' diag(w) A, S + S'
    assert program.transposed_nodes >= 1  # B' diag(x) from diag(x) B
    assert program.equal_nodes >= 1  # x' (S + S') from (S + S') x
    assert program.uniform_blocks >= 1  # s eye, ones @ S
    graph = program.graph
    symmetric = [n.kind for n, mark in zip(graph.nodes, program.symmetric) if mark]
    assert symmetric.count("tprod") >= 4
    _check(_more_code(MORE_EXPRESSIONS))


C = tc.variable("C", 6, 4)
M = tc.variable("M", 6, 6)
y6 = tc.variable("y6", 6)


@pytest.mark.parametrize(
    "expression, symmetric",
    [
        (C.T @ tc.diag(y6) @ C, True),
        (C.T @ (tc.diag(y6) @ C), True),
        (C.T @ (M + M.T) @ C, True),
        (C.T @ (C @ (C.T @ C)), True),  # C' C C' C
        (C.T @ M @ C, False),  # M not symmetric
        (C.T @ tc.diag(y6) @ (C + 1), False),
        (C.T @ (C @ (C.T @ (C + 1))), False),
    ],
)
def test_products_built_in_steps(expression: tc.Expression, symmetric: bool) -> None:
    """A product of nested ``tprod`` is marked symmetric when its flat product is its own
    transpose, and then computed in a triangle."""
    code = Computation()
    code.rewrite_rules = ()  # C' C C' (C + 1) stays one product, not a sum with C' C C' C
    for variable in (C, M, y6):
        code.declare_set(variable)
    code.declare_get([expression], "get")
    program = block_instructions(code.graph())
    root = len(program.graph.nodes) - 1
    assert program.graph.nodes[root].kind == "tprod"
    assert program.symmetric[root] == symmetric
    assert (program.triangular_blocks >= 1) == symmetric
    _check(code)


def test_lower_triangle_only() -> None:
    """A' A with A dense: the products are computed in the lower triangle only."""
    code = Computation()
    code.declare_set(A)
    code.declare_get([A.T @ A], "get")
    program = block_instructions(code.graph())
    products = [i for i in program.instructions if i.type == "product" and len(i.operands) == 2]
    assert products and all(i.triangle is not None for i in products)
    assert sum(i.size for i in products) == 3 * (4 * 5 // 2)  # 3 terms, 10 entries
    _check(code)


@pytest.mark.parametrize("name", ["sls_box", "l2", "l1l2", "mpc_unicycle"])
def test_benchmark_values_match_scalarize(name: str) -> None:
    _check(_benchmark(name))


def test_digit_split() -> None:
    """``4 r + c = 12 d + 4 b + a`` (two linear indices of a reshape) is solved exactly."""
    join = _Join()
    r, c, d, b, a = join.coordinates((6, 4, 2, 3, 4))
    join.equal((0, {r: 4, c: 1}), (0, {d: 12, b: 4, a: 1}))
    reduced = join.reduce([(0, {r: 1}), (0, {c: 1})], keep=frozenset((d, b, a)))
    assert reduced is not None
    forms, counts, _ = reduced
    assert forms == [(0, {d: 3, b: 1}), (0, {a: 1})]
    assert set(counts) == {d, b, a}


def test_instruction_size_with_triangle() -> None:
    step = BlockInstruction("load", 0.0, (4, 4), None, triangle=(1, 0, 0))
    assert step.size == 10
    step = BlockInstruction("load", 0.0, (4, 4), None, triangle=(1, 0, -1))
    assert step.size == 6


# ----------------------------------------------------------------------
# the scaling test of step 3: the same numbers at ten times the sizes
# ----------------------------------------------------------------------


def _benchmark_at(name: str, size: int) -> Computation:
    sys.path.insert(0, str(BENCHMARKS))
    try:
        import bench_pytenscalc as bench
        import census_patterns
    finally:
        sys.path.remove(str(BENCHMARKS))
    problem = {
        "sls_box": lambda: bench.sls_box(size, 8),
        "l2": lambda: bench.l2_smoothing(size),
        "l1l2": lambda: bench.l1l2_smoothing(size),
        "mpc_unicycle": lambda: bench.mpc_unicycle_problem(size),  # horizon of size samples
    }[name]()
    captured: list = []
    with (
        tempfile.TemporaryDirectory() as folder,
        census_patterns.capture(captured, lambda: name, replace_c=False, stop=True),
        contextlib.suppress(census_patterns._Stop),
    ):
        problem.build("python", Path(folder))
    return captured[0].code


@pytest.mark.parametrize("name", ["sls_box", "l2", "l1l2", "mpc_unicycle"])
def test_instructions_do_not_grow_with_the_sizes(name: str) -> None:
    """At 10 times the sizes, the same block instructions outside the factorizations (up to
    their numbers), in about the same time. The MPC's horizons are 50 and 500: below 30 its
    numbers of instructions vary with the horizon (237 at 5, 272 at 10, 268 at 20; the merges of
    blocks depend on the order of their inputs), from 30 on they are the same."""
    counts = []
    for size in (200, 2000):
        graph = _benchmark_at(name, size).graph()
        start = time.perf_counter()
        program = block_instructions(graph)
        seconds = time.perf_counter() - start - program.blocks.fallback_seconds
        assert set(program.reasons) <= {
            "ldl: factorization",
            "ldl_d: factorization",
            "solve: factorization",
        }
        steps = [i for i in program.instructions if i.type != "scalar"]
        counts.append(
            (
                len(steps),
                sorted((i.type, len(i.counts), len(i.operands), i.accumulate) for i in steps),
            )
        )
        assert seconds < 2.0
    assert counts[0] == counts[1]


# ----------------------------------------------------------------------
# a wider set of examples: the other codegen tests' expressions, and constructions chosen to
# exercise each rule (sparse, banded, strided, reversed and 3-D operands, near-misses of the
# symmetric marks, structures whose sizes grow)
# ----------------------------------------------------------------------


def _code_with(expressions: list[tc.Expression], variables: list[tc.Expression]) -> Computation:
    code = Computation()
    for variable in variables:
        code.declare_set(variable)
    code.declare_get(expressions, "get_all")
    return code


def _other_lists() -> list[tuple[str, tc.Expression, list[tc.Expression]]]:
    import test_codegen_python
    import test_scalarize

    more = [*test_scalarize.MORE_VARIABLES, tc.variable("M", 3, 3)]
    factors = [*test_scalarize.FACTOR_VARIABLES, tc.variable("W", 8, 8), tc.variable("w", 8)]
    return (
        [("python", e, test_codegen_python.VARIABLES) for e in test_codegen_python.EXPRESSIONS]
        + [("scalarize", e, more) for e in test_scalarize.MORE_EXPRESSIONS]
        + [("factors", e, factors) for e in test_scalarize.FACTOR_EXPRESSIONS]
    )


OTHER_LISTS = _other_lists()


@pytest.mark.parametrize("k", range(len(OTHER_LISTS)))
def test_other_test_lists(k: int) -> None:
    _, expression, variables = OTHER_LISTS[k]
    code = _code_with([expression], variables)
    from test_scalarize import ZERO_DIAGONAL

    _check(code)
    if not any(node.same_as(ZERO_DIAGONAL) for node in code.graph().nodes):
        _check(code, scan_constants=False)  # else see test_dense_constant_hides_zeros_from_pivoting
    _check(code, scan_constants=True)


def test_dense_constant_hides_zeros_from_pivoting() -> None:
    """A constant taken as one dense block (``scan_constants=False``) hides its zeros from a
    factorization: LU of a matrix with a constant zero diagonal pivots on a zero. By default the
    constant's nonzeros, few blocks, are its pattern, and LU pivots off the diagonal, as
    scalarize."""
    from test_scalarize import FACTOR_VARIABLES, ZERO_DIAGONAL

    code = _code_with([tc.solve(tc.lu(ZERO_DIAGONAL), tc.variable("x", 3))], FACTOR_VARIABLES)
    with pytest.raises(AssertionError, match="nan"):
        _check(code, scan_constants=False)
    _check(code)
    _check(code, scan_constants=True)


P = tc.variable("P", 5, 5)
Q = tc.variable("Q", 5, 5)
R = tc.variable("R", 4, 6)
u = tc.variable("u", 5)
v = tc.variable("v", 6)
Z = tc.variable("Z", 3, 4, 5)
c = tc.variable("c")
WIDE_VARIABLES = [P, Q, R, u, v, Z, c]
BAND = tc.diag(u) + tc.diag(u[:4], 1) + tc.diag(u[1:], -1)  # tridiagonal
SPARSE5 = tc.constant(
    np.where(np.arange(25).reshape(5, 5) % 3 == 0, 1.0 + np.arange(25.0).reshape(5, 5), 0.0)
)
DIFFERENCES = tc.eye(5)[1:, :] - tc.eye(5)[:-1, :]  # 4 x 5, a band of -1 and 1

WIDE_EXPRESSIONS = [
    # subsref: reversed, strided, irregular, repeated, of sparse operands
    P[::-1, ::2],
    P[4:0:-2, 1:],
    P[[3, 0, 3], :],
    BAND[1:4, ::-1],
    BAND[[0, 2, 4], [1, 2, 3]],
    Z[:, 1, ::-2],
    Z[2, ::3, [4, 0]],
    tc.diag(u)[::2, ::2],
    # reshape and transposes
    tc.diag(u).reshape(25),
    tc.diag(u).reshape(5, 5, 1),
    BAND.reshape(25).reshape(5, 5).T,
    P[::2, :].reshape(15),
    Z.reshape(12, 5),
    Z.reshape(3, 20).T,
    tc.transpose(Z, (1, 2, 0)).reshape(20, 3),
    tc.transpose(Z, (2, 0, 1))[1:, :, 2],
    BAND.T,
    # cat, repmat, tile, subsasgn, vec2tensor
    tc.concatenate([BAND, tc.zeros(5, 2), P[:, :2]], axis=1),
    tc.concatenate([tc.diag(u), tc.diag(u)], axis=0),
    tc.concatenate([Z, Z[:, :, ::-1]], axis=2),
    tc.concatenate(
        [
            tc.concatenate([tc.diag(u), tc.zeros(5, 5)], axis=1),
            tc.concatenate([tc.zeros(5, 5), BAND], axis=1),
        ],
        axis=0,
    ),
    tc.repmat(tc.diag(u[:2]), (3, 2)),
    tc.tile(u, (2, 2)),
    tc.subsasgn(BAND, (slice(0, 5, 2), slice(1, 4)), tc.ones(3, 3)),
    tc.subsasgn(tc.zeros(6, 6), (slice(1, 6), slice(0, 5)), BAND),
    tc.vec2tensor(v, (3, 4), [[0, 0], [2, 3], [1, 1], [0, 3], [2, 0], [1, 2]]),
    tc.vec2tensor(u, (5, 5), [[i, 4 - i] for i in range(5)]),  # anti-diagonal
    tc.vec2tensor(
        R, (2, 3, 2), [[0, 0, 0], [0, 1, 1], [1, 2, 0], [1, 0, 1], [0, 2, 1], [1, 1, 0]], axis=1
    ),
    # plus: overlapping patterns, signs, transposes
    BAND + tc.diag(u[:3], 2) - tc.diag(u[1:], -1),
    BAND - BAND.T,
    P - P.T,
    P + P.T + BAND,
    SPARSE5 + tc.diag(u) - 2 * SPARSE5.T,
    tc.diag(u) + tc.ones(5, 5),
    # tprod: bands, three operands, repeated labels, traces, sums over pairs
    BAND @ BAND,
    BAND @ P @ BAND,
    DIFFERENCES.T @ DIFFERENCES,
    DIFFERENCES @ DIFFERENCES.T,
    DIFFERENCES @ P @ DIFFERENCES.T,
    tc.tprod(P, (1, -1), Q, (-1, -2), P, (2, -2)),
    tc.tprod(Z, (-1, 1, -2), Z, (-1, 2, -2)),
    tc.tprod(Z[:, :, :3], (1, -1, 1)),
    tc.tprod(Z, (-1, -2, -3)),
    tc.tprod(P, (-1, -1), Q, (1, 2)),
    tc.tprod(BAND, (1, 2), BAND, (1, 2)),
    tc.tprod(u, (1,), u, (2,), v, (3,)),
    tc.tprod(tc.diag(u), (1, -1), BAND, (-1, 2)),
    tc.einsum("ij,jk,kl->il", BAND, P, BAND),
    tc.einsum("ijk,ijk->j", Z, Z),
    tc.trace(BAND @ P),
    # near-misses of the symmetric marks (must not be marked)
    P @ P,
    P - P.T + P @ P.T,
    tc.tprod(P, (-1, 1), Q, (-1, -2), P, (-2, 2)),  # A' Q A with Q not symmetric
    tc.tprod(P, (-1, 1), Q + Q.T, (-1, -2), P, (-2, 2)),  # with it symmetric
    tc.tprod(P, (1, -1), P, (-1, 2)),
    tc.tprod(u, (1,), v[:5], (2,)),
    tc.concatenate(
        [
            tc.concatenate([P + P.T, R[:, :5].T], axis=1),
            tc.concatenate([R[:, :5], tc.zeros(4, 4)], axis=1),
        ],
        axis=0,
    ),
    tc.concatenate(
        [
            tc.concatenate([P + P.T, R[:, :5].T], axis=1),
            tc.concatenate([R[:, 1:], tc.zeros(4, 4)], axis=1),
        ],
        axis=0,
    ),
    (P + P.T) / c,
    tc.exp(P + P.T),
    (P + P.T)[::2, ::2],
    (P + P.T)[::2, 1::2],
    # equal and transposed products written differently
    tc.tprod(tc.diag(u), (1, -1), P, (-1, 2)) + tc.tprod(P, (1, 2), u, (1,)),
    tc.tprod(P, (-1, 1), tc.diag(u), (-1, 2)) + (tc.diag(u) @ P).T,
    # rdivide, componentwise, reductions, largest_step
    BAND / (1 + tc.square(P)),
    c / (1 + tc.square(BAND)),
    BAND / c,
    tc.cos(BAND),
    tc.exp(Z[:, ::2, :]),
    tc.relu(BAND - P),
    tc.max(Z, (0, 2)),
    tc.min(Z, 1),
    tc.max(BAND, 0),
    tc.tensor_any(BAND, 1),
    tc.tensor_all(P, 0),
    tc.tensor_all(BAND, 0),
    tc.min(BAND, 1),
    tc.max(BAND, (0, 1)),
    tc.max(tc.concatenate([P, BAND], axis=0), 0),  # slices that miss entries
    tc.tensor_all(tc.concatenate([P, BAND], axis=0), 1),  # complete and incomplete slices
    tc.min(tc.concatenate([P, BAND], axis=0), 1),
    tc.minimum(BAND, P),
    tc.maximum(BAND, tc.diag(u)),
    tc.minimum(tc.diag(u), BAND),
    tc.maximum(BAND, BAND.T + tc.diag(u[:4], 1)),
    tc.maximum(BAND, c),
    tc.where(tc.sum(u), BAND, tc.diag(u)),
    tc.where(tc.sum(u) - tc.sum(u), tc.log(-u * u), u),
    tc.sum_squares(BAND @ u),
    tc.norminf(BAND),
    tc.norm1(BAND @ u),
    tc.largest_step(tc.square(u) + 1, BAND @ u),
    tc.largest_step(tc.diag(u) + 2 * tc.eye(5), BAND),
    tc.largest_step(tc.square(BAND) + 1, BAND @ tc.diag(u)),
    # uniform values and constants
    tc.ones(5, 5) @ P,
    c * tc.ones(3, 4) + tc.ones(3, 4),
    tc.constant(np.full((3, 3), 2.0)) @ P[:3, :3],
    SPARSE5 @ BAND,
    DIFFERENCES * c,
    # derivatives
    tc.gradient(tc.sum_squares(BAND @ u - u), u),
    tc.hessian(tc.sum_squares(BAND @ u - u) + tc.sum(tc.exp(DIFFERENCES @ u)), u),
    tc.hessian(tc.tprod(u, (-1,), Q, (-1, -2), u, (-2,)), u),
    tc.hessian(tc.sum(tc.log(1 + tc.square(R @ v))), v),
    tc.gradient(tc.sum_squares(Z), Z),
    tc.gradient(tc.tprod(P, (-1, -2), P, (-1, -2)), P),
]


@pytest.mark.parametrize("k", range(len(WIDE_EXPRESSIONS)))
def test_wide_expressions(k: int) -> None:
    code = _code_with([WIDE_EXPRESSIONS[k]], WIDE_VARIABLES)
    program = block_instructions(code.graph())
    reasons = [r for r in program.reasons if not r.startswith(FACTORIZATION_PREFIXES)]
    assert not reasons, f"nodes computed by scalar instructions: {reasons}"
    _check(code)


FACTORIZATION_PREFIXES = FACTORIZATION_KINDS  # the kinds of the reasons left to scalars


def _structures(n: int) -> list[tc.Expression]:
    """Constructions whose block structure stays and whose blocks grow with ``n``."""
    x = tc.variable("x", n)
    X = tc.variable("X", 3, n)
    s = tc.variable("s")
    D = tc.eye(n)[1:, :] - tc.eye(n)[:-1, :]  # differences
    second = D[1:, 1:] @ D[:, :-1].T if n > 2 else D  # a second difference
    stage = tc.variable("G", 2, 2)
    block_diagonal = tc.reshape(
        tc.tprod(tc.eye(n), (1, 3), stage, (2, 4)), (2 * n, 2 * n)
    )  # kron(I, G)
    shift = tc.concatenate([tc.zeros(1, n), tc.eye(n)[:-1, :]], axis=0)
    dynamics = tc.eye(n) - 0.5 * shift  # x[t] - 0.5 x[t-1]
    return [
        D.T @ tc.diag(x[1:]) @ D + s * tc.eye(n),
        second @ x[1:],
        tc.hessian(tc.sum_squares(D @ x) + tc.sum(tc.exp(x)), x),
        tc.hessian(tc.sum(tc.sqrt(1 + tc.square(D @ x))), x),
        block_diagonal @ tc.reshape(X[:2, :].T, (2 * n,)),
        block_diagonal.T @ block_diagonal,
        dynamics.T @ dynamics,
        tc.concatenate(
            [tc.concatenate([D.T @ D, D.T], axis=1), tc.concatenate([D, -tc.eye(n - 1)], axis=1)],
            axis=0,
        )
        @ tc.concatenate([x, x[1:]]),
        tc.repmat(x, (1, 3)).T @ X.T,
        X @ dynamics @ X.T,
        tc.max(X @ D.T, 1),
        tc.largest_step(tc.square(X) + 1, X @ dynamics),
    ]


@pytest.mark.parametrize("k", range(len(_structures(6))))
def test_structures(k: int) -> None:
    """Values at a small size, and the same instructions at a larger size and 10 times it (at the
    small size, the costs of two alternatives can compare the other way)."""
    counts = []
    for n in (6, 12, 120):
        expression = _structures(n)[k]
        variables = [
            tc.variable("x", n),
            tc.variable("X", 3, n),
            tc.variable("s"),
            tc.variable("G", 2, 2),
        ]
        code = _code_with([expression], variables)
        if n == 6:
            _check(code)
            continue
        program = block_instructions(code.graph())
        reasons = [r for r in program.reasons if not r.startswith(FACTORIZATION_PREFIXES)]
        assert not reasons, f"nodes computed by scalar instructions: {reasons}"
        counts.append(
            sorted(
                (i.type, len(i.counts), len(i.operands), i.accumulate) for i in program.instructions
            )
        )
    assert counts[0] == counts[1]


def test_copies_computed_in_place() -> None:
    """A concatenation of computed vectors: each is computed in place in the concatenation (no
    copy left); a vector concatenated twice keeps its copies; the values do not change."""
    x = tc.variable("x", 5)
    y = tc.variable("y", 4)
    in_place = tc.concatenate([x * x, tc.exp(y)])
    twice = tc.concatenate([tc.sin(y), tc.sin(y)])
    code = _code_with([in_place, tc.sum_squares(in_place), twice], [x, y])
    program = block_instructions(code.graph())
    copies = [
        i
        for i in program.instructions
        if i.type == "product" and len(i.operands) == 1 and i.parameters == 1 and not i.accumulate
    ]
    assert program.in_place_copies == 2
    assert len(copies) == 2  # the two copies of sin(y)
    assert sum(s.size == 0 for s in program.storages) == 2
    _check(code)


def test_shifted_slices_evaluate_their_function_once() -> None:
    """sin and cos of two shifted slices of one vector (as the unicycle's dynamics): each
    function becomes one step over the union of the slices (the graph's
    :func:`~pytenscalc.codegen.core.rewrites.sink_slices`), the fills of cos(0) before its steps go,
    and the values do not change."""
    x = tc.variable("x", 3, 8)
    later = x[2, 1:]
    earlier = x[2, :-1]
    expressions = [
        tc.sin(later) * tc.cos(earlier),
        tc.cos(later) + tc.sin(earlier),
        tc.sin(x[0, :3]) + tc.sin(x[0, 5:]),  # runs apart (a gap of two): not merged
    ]
    code = _code_with(expressions, [x])
    program = block_instructions(code.graph())
    steps = [i for i in program.instructions if i.type == "componentwise"]
    names = sorted((i.parameters[0], i.counts) for i in steps)
    assert names == [("cos", (8,)), ("sin", (3,)), ("sin", (3,)), ("sin", (8,))]
    assert program.dead_fills > 0
    assert not any(i.type == "load" and i.parameters == 1.0 for i in program.instructions)
    _check(code)


def test_fill_kept_when_read_before_overwritten() -> None:
    """A fill read before any write over it stays (cos of a vector with structural zeros: the
    fill is the value at the zeros)."""
    x = tc.variable("x", 4)
    sparse = tc.concatenate([x[:2], tc.zeros(2)])
    code = _code_with([tc.cos(sparse)], [x])
    program = block_instructions(code.graph())
    assert program.dead_fills == 0
    _check(code)


# ----------------------------------------------------------------------
# the counters of the program's statistics, and the limit of the cuts of inexact joins
# ----------------------------------------------------------------------


def test_mirrored_blocks() -> None:
    """A symmetric matrix of several blocks (a KKT matrix ``[P + P', R'; R, 0]``) reads its
    strictly lower block from the transposed upper one; ``A' A`` with A dense is one block,
    computed in its lower triangle, with nothing mirrored."""
    kkt = tc.concatenate(
        [
            tc.concatenate([P + P.T, R[:, :5].T], axis=1),
            tc.concatenate([R[:, :5], tc.zeros(4, 4)], axis=1),
        ],
        axis=0,
    )
    code = _code_with([kkt], [P, R])
    program = block_instructions(code.graph())
    assert program.mirrored_blocks >= 1
    _check(code)
    code = _code_with([A.T @ A], [A])
    program = block_instructions(code.graph())
    assert program.mirrored_blocks == 0
    assert program.triangular_blocks == 1
    _check(code)


def test_shared_blocks() -> None:
    """The gradient of ``|B u - u|^2`` with B tridiagonal computes blocks with the same steps for
    several nodes, stored once; ``exp(x)`` has nothing to share."""
    code = _code_with([tc.gradient(tc.sum_squares(BAND @ u - u), u)], [u])
    program = block_instructions(code.graph())
    assert program.shared_blocks >= 1
    _check(code)
    code = _code_with([tc.exp(u)], [u])
    program = block_instructions(code.graph())
    assert program.shared_blocks == 0
    _check(code)


@pytest.mark.parametrize("extra", [0, 1])
def test_cuts_of_inexact_joins_up_to_max_split(extra: int, monkeypatch) -> None:
    """``B[1:N-1, ::-1]`` with B tridiagonal of size N: the reversed diagonal block of the slice
    is placed by cutting it into its ``N - 2`` values. With ``N - 2 = MAX_SPLIT`` it is still
    computed by block instructions; with ``MAX_SPLIT + 1`` the cut is refused and the node falls
    back to scalar instructions (a reason in the program). The values are right in both."""
    from pytenscalc.codegen.core import block_instructions as module

    cuts: list[int] = []
    original = module._slice

    def recorded(piece, i):
        cuts.append(piece.block.counts[i])
        return original(piece, i)

    monkeypatch.setattr(module, "_slice", recorded)
    size = MAX_SPLIT + 2 + extra
    v = tc.variable("v", size)
    band = tc.diag(v) + tc.diag(v[:-1], 1) + tc.diag(v[1:], -1)
    code = _code_with([band[1 : size - 1, ::-1]], [v])
    code.rewrite_rules = ()  # the slice of the sum, not the sum of the slices
    program = block_instructions(code.graph())
    if extra == 0:
        assert max(cuts) == MAX_SPLIT
        assert not program.reasons
    else:
        assert not cuts
        assert set(program.reasons) == {"subsref: bound on several coordinates"}
    _check(code)
