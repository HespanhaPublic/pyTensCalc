"""Block sparsity (step 2 of the developer notes, "The backend c-blocks"): for every node of
the test graphs, the blocks are disjoint and their union is the pattern ``scalarize`` gives."""

from __future__ import annotations

import contextlib
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

import pytenscalc as tc
from pytenscalc.codegen.core.blocks import (
    BlockSparsity,
    block_sparsities,
    blocks_from_indices,
    union,
)
from pytenscalc.codegen.core.csparse import CSparse
from pytenscalc.codegen.core.scalarize import scalarize
from pytenscalc.symbolic.affine import AffineBlock

BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"

A = tc.variable("A", 3, 4)
B = tc.variable("B", 4, 2)
x = tc.variable("x", 4)
y = tc.variable("y", 3)
s = tc.variable("s")
S = tc.variable("S", 3, 3)
T = tc.variable("T", 2, 3, 4)
v = tc.variable("v", 12)
SPD = S @ S.T + 3 * tc.eye(3)
VARIABLES = [A, B, x, y, s, S, T, v]

EXPRESSIONS = [
    A @ x,
    A @ B,
    A.T @ y,
    x * x + s,
    A[1:3, ::2],
    A[::-1, 1],
    A[[0, 2], :],
    A.reshape(2, 6),
    A.reshape(12),
    v.reshape(3, 4),
    v[2:10].reshape(2, 4),
    tc.diag(v[1:9]).reshape(4, 16),
    T.reshape(6, 4),
    tc.concatenate([x, x]),
    tc.concatenate([A, tc.zeros(2, 4), A], axis=0),
    tc.diag(x, 1),
    tc.diag(x, -1) @ tc.diag(x, 1),
    tc.diag(x) @ B,
    tc.diag(x) + tc.eye(4),
    tc.diag(x) + tc.tprod(x, (1,), x, (2,)),
    tc.diag(x, 1) + tc.diag(x, -1) + tc.eye(5),
    tc.vec2tensor(x, (2, 2), [[0, 0], [1, 1], [0, 1], [1, 0]]),
    tc.vec2tensor(x, (3, 3), [[0, 0], [1, 1], [2, 1], [0, 2]]),
    tc.subsasgn(A, (slice(1, 3), slice(0, 4, 2)), tc.ones(2, 2)),
    tc.subsasgn(tc.zeros(5, 5), (slice(1, 4), slice(1, 4)), S),
    tc.repmat(x, (1, 3)),
    tc.repmat(A, (2, 2)),
    tc.exp(x) / (1 + tc.sqr(x)),
    s / x,
    tc.max(A, 0),
    tc.min(tc.diag(x), 1),
    tc.maximum(tc.diag(x), tc.eye(4)),
    tc.clp(x * x + 1, -x),
    tc.norm2(tc.diag(x) @ A.T),
    tc.einsum("ijk,jk->i", T, A),
    tc.tprod(T, (1, -1, 2), A, (-1, 3)),
    tc.trace(tc.diag(x)),
    tc.mldivide(tc.ldl(SPD), y),
    tc.logdet(tc.lu(SPD)),
    tc.inv(tc.ldl(SPD)),
    tc.gradient(tc.logdet(tc.ldl(SPD)), S),
    tc.hessian(tc.norm2(A @ x - y) + tc.sum(tc.exp(x)), x),
    tc.gradient(tc.diag(x) @ A.T @ y, x),
    tc.constant([[1.0, 0.0], [3.0, 4.0]]) @ x[:2],
]


def _code(expressions: list[tc.Expression]) -> CSparse:
    code = CSparse()
    for variable in VARIABLES:
        code.declare_set(variable)
    code.declare_get(expressions, "get_all")
    return code


def _check(code: CSparse) -> tuple[int, int]:
    """Compare every node's blocks with scalarize's pattern; returns (blocks, nonzeros)."""
    graph = code.graph()
    scalar = scalarize(graph)
    blocks = block_sparsities(graph, scan_constants=True)
    total_blocks = 0
    for node, expected, found in zip(graph.nodes, scalar.sparsities, blocks.sparsities):
        indices = found.indices()
        assert len(np.unique(indices)) == len(indices), f"overlapping blocks in {node.kind}"
        assert np.array_equal(indices, expected.indices), f"wrong pattern of {node.kind}"
        total_blocks += len(found.blocks)
    return total_blocks, sum(len(s.indices) for s in scalar.sparsities)


@pytest.mark.parametrize("k", range(len(EXPRESSIONS)))
def test_blocks_match_scalarize(k: int) -> None:
    _check(_code([EXPRESSIONS[k]]))


def test_constants_are_one_block() -> None:
    code = _code([tc.constant([[1.0, 0.0], [3.0, 4.0]]) @ x[:2]])
    result = block_sparsities(code.graph())
    constant = [s for n, s in zip(result.graph.nodes, result.sparsities) if n.kind == "constant"]
    assert constant[0].blocks == (AffineBlock((0, 0), ((0, 1), (1, 0)), (2, 2)),)


def test_union_of_a_dense_block_and_its_diagonal() -> None:
    dense = AffineBlock.product([AffineBlock.run(0, 1, 5), AffineBlock.run(0, 1, 5)])
    diagonal = AffineBlock((0, 0), ((1, 1),), (5,))
    assert union([[diagonal], [dense]]) == [dense]


def test_union_of_overlapping_boxes() -> None:
    a = AffineBlock.product([AffineBlock.run(0, 1, 4), AffineBlock.run(0, 1, 4)])
    b = AffineBlock.product([AffineBlock.run(2, 1, 4), AffineBlock.run(1, 1, 5)])
    shape = (6, 6)
    blocks = union([[a], [b]])
    found = BlockSparsity(shape, tuple(blocks)).indices()
    expected = np.union1d(
        BlockSparsity(shape, (a,)).indices(), BlockSparsity(shape, (b,)).indices()
    )
    assert np.array_equal(found, expected)


def test_blocks_from_indices_finds_a_band() -> None:
    n = 10
    matrix = np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)
    indices = np.flatnonzero(matrix)
    blocks = blocks_from_indices(indices, (n, n))
    assert np.array_equal(BlockSparsity((n, n), tuple(blocks)).indices(), indices)
    assert len(blocks) <= 4


# ----------------------------------------------------------------------
# the benchmarks, small
# ----------------------------------------------------------------------


def _benchmark(name: str):
    sys.path.insert(0, str(BENCHMARKS))
    try:
        import bench_pytenscalc as bench
        import census_patterns
    finally:
        sys.path.remove(str(BENCHMARKS))
    problem = {
        "sls_box": lambda: bench.sls_box(20, 4),
        "l2": lambda: bench.l2_smoothing(20),
        "l1l2": lambda: bench.l1l2_smoothing(20),
        "mpc_unicycle": lambda: bench.mpc_unicycle_problem(6),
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
def test_benchmark_blocks_match_scalarize(name: str) -> None:
    _check(_benchmark(name))


def _benchmark_at(name: str, size: int):
    sys.path.insert(0, str(BENCHMARKS))
    try:
        import bench_pytenscalc as bench
        import census_patterns
    finally:
        sys.path.remove(str(BENCHMARKS))
    problem = {"sls_box": lambda: bench.sls_box(size, 8), "l2": lambda: bench.l2_smoothing(size)}[
        name
    ]()
    captured: list = []
    with (
        tempfile.TemporaryDirectory() as folder,
        census_patterns.capture(captured, lambda: name, replace_c=False, stop=True),
        contextlib.suppress(census_patterns._Stop),
    ):
        problem.build("python", Path(folder))
    return captured[0].code


@pytest.mark.parametrize("name", ["sls_box", "l2"])
def test_blocks_do_not_grow_with_the_sizes(name: str) -> None:
    """The scaling test of step 2: at 10 times the sizes, the same numbers of
    blocks and rule time outside the factorizations (which fall back to scalars until step 5)."""
    counts = []
    for size in (50, 500):
        graph = _benchmark_at(name, size).graph()
        start = time.perf_counter()
        result = block_sparsities(graph)
        rules = time.perf_counter() - start - result.fallback_seconds
        assert set(result.fallbacks) <= {"ldl", "ldl_d", "mldivide"}
        counts.append(
            sum(
                len(s.blocks)
                for n, s in zip(graph.nodes, result.sparsities)
                if n.kind not in ("ldl", "ldl_d", "mldivide")
            )
        )
        assert rules < 1.0
    assert counts[0] == counts[1]
