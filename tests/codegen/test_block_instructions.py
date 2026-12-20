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
    BlockInstruction,
    block_instructions,
    expand,
)
from pytenscalc.codegen.core.blocks import _Join, block_sparsities
from pytenscalc.codegen.core.csparse import CSparse
from pytenscalc.codegen.core.interpreter import run_instructions
from pytenscalc.codegen.core.scalarize import scalarize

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


def _check(code: CSparse, scan_constants: bool = False) -> None:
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


def _more_code(expressions: list[tc.Expression]) -> CSparse:
    code = CSparse()
    for variable in [*VARIABLES, w]:
        code.declare_set(variable)
    code.declare_get(expressions, "get_all")
    return code


@pytest.mark.parametrize("k", range(len(MORE_EXPRESSIONS)))
def test_symmetric_and_transposed_values(k: int) -> None:
    _check(_more_code([MORE_EXPRESSIONS[k]]))


def test_marks_save_instructions() -> None:
    program = block_instructions(_more_code(MORE_EXPRESSIONS).graph())
    assert program.triangular_blocks >= 2  # A' A, x x', A' diag(w) A
    assert program.transposed_nodes >= 1  # B' diag(x) from diag(x) B
    assert program.equal_nodes >= 1  # x' (S + S') from (S + S') x
    assert program.uniform_blocks >= 1  # s eye, ones @ S
    graph = program.graph
    symmetric = [n.kind for n, mark in zip(graph.nodes, program.symmetric) if mark]
    assert symmetric.count("tprod") >= 3
    _check(_more_code(MORE_EXPRESSIONS))


def test_lower_triangle_only() -> None:
    """A' A with A dense: the products are computed in the lower triangle only."""
    code = CSparse()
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


def _benchmark_at(name: str, size: int) -> CSparse:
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
    }[name]()
    captured: list = []
    with (
        tempfile.TemporaryDirectory() as folder,
        census_patterns.capture(captured, lambda: name, replace_c=False, stop=True),
        contextlib.suppress(census_patterns._Stop),
    ):
        problem.build("python", Path(folder))
    return captured[0].code


@pytest.mark.parametrize("name", ["sls_box", "l2", "l1l2"])
def test_instructions_do_not_grow_with_the_sizes(name: str) -> None:
    """At 10 times the sizes, the same block instructions outside the factorizations (up to
    their numbers), in about the same time. The MPC is left out: its blocks (step 2) vary by
    about 1% with T (the merges of blocks depend on the order of their inputs)."""
    counts = []
    for size in (50, 500):
        graph = _benchmark_at(name, size).graph()
        start = time.perf_counter()
        program = block_instructions(graph)
        seconds = time.perf_counter() - start - program.blocks.fallback_seconds
        assert set(program.reasons) <= {
            "ldl: factorization",
            "ldl_d: factorization",
            "mldivide: factorization",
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


def _code_with(expressions: list[tc.Expression], variables: list[tc.Expression]) -> CSparse:
    code = CSparse()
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

    if not any(node.same_as(ZERO_DIAGONAL) for node in code.graph().nodes):
        _check(code)  # else see test_dense_constant_hides_zeros_from_pivoting
    _check(code, scan_constants=True)


def test_dense_constant_hides_zeros_from_pivoting() -> None:
    """A constant is one dense block by default, so a factorization does not see its zeros as
    structural: LU of a matrix with a constant zero diagonal pivots on a zero (scalarize, and
    ``scan_constants=True``, pivot off the diagonal)."""
    from test_scalarize import FACTOR_VARIABLES, ZERO_DIAGONAL

    code = _code_with([tc.mldivide(tc.lu(ZERO_DIAGONAL), tc.variable("x", 3))], FACTOR_VARIABLES)
    with pytest.raises(AssertionError, match="nan"):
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
    # rdivide, componentwise, reductions, clp
    BAND / (1 + tc.sqr(P)),
    c / (1 + tc.sqr(BAND)),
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
    tc.norm2(BAND @ u),
    tc.norminf(BAND),
    tc.norm1(BAND @ u),
    tc.clp(tc.sqr(u) + 1, BAND @ u),
    tc.clp(tc.diag(u) + 2 * tc.eye(5), BAND),
    tc.clp(tc.sqr(BAND) + 1, BAND @ tc.diag(u)),
    # uniform values and constants
    tc.ones(5, 5) @ P,
    c * tc.ones(3, 4) + tc.ones(3, 4),
    tc.constant(np.full((3, 3), 2.0)) @ P[:3, :3],
    SPARSE5 @ BAND,
    DIFFERENCES * c,
    # derivatives
    tc.gradient(tc.norm2(BAND @ u - u), u),
    tc.hessian(tc.norm2(BAND @ u - u) + tc.sum(tc.exp(DIFFERENCES @ u)), u),
    tc.hessian(tc.tprod(u, (-1,), Q, (-1, -2), u, (-2,)), u),
    tc.hessian(tc.sum(tc.log(1 + tc.sqr(R @ v))), v),
    tc.gradient(tc.norm2(Z), Z),
    tc.gradient(tc.tprod(P, (-1, -2), P, (-1, -2)), P),
]


@pytest.mark.parametrize("k", range(len(WIDE_EXPRESSIONS)))
def test_wide_expressions(k: int) -> None:
    code = _code_with([WIDE_EXPRESSIONS[k]], WIDE_VARIABLES)
    program = block_instructions(code.graph())
    reasons = [r for r in program.reasons if not r.startswith(FACTORIZATION_PREFIXES)]
    assert not reasons, f"nodes computed by scalar instructions: {reasons}"
    _check(code)


FACTORIZATION_PREFIXES = ("ldl", "lu", "mldivide", "mrdivide", "inv", "det", "logdet", "traceinv")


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
        tc.hessian(tc.norm2(D @ x) + tc.sum(tc.exp(x)), x),
        tc.hessian(tc.sum(tc.sqrt(1 + tc.sqr(D @ x))), x),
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
        tc.clp(tc.sqr(X) + 1, X @ dynamics),
    ]


@pytest.mark.parametrize("k", range(len(_structures(6))))
def test_structures(k: int) -> None:
    """Values at a small size, and the same instructions at 10 times the size."""
    counts = []
    for n in (6, 60):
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
    code = _code_with([in_place, tc.norm2(in_place), twice], [x, y])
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
    :func:`~pytenscalc.symbolic.slices.sink_slices`), the fills of cos(0) before its steps go,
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
