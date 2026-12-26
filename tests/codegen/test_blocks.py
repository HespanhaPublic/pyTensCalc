"""Block sparsity (step 2 of the developer notes, "The backend c-blocks"): for every node of
the test graphs, the blocks are disjoint and their union is the pattern ``scalarize`` gives."""

from __future__ import annotations

import contextlib
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

import pytenscalc as tc
from pytenscalc.codegen.core.blocks import (
    BlockSparsity,
    block_sparsities,
    blocks_from_indices,
    merge,
    union,
)
from pytenscalc.codegen.core.computation import Computation
from pytenscalc.codegen.core.scalarization import scalarize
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
    tc.exp(x) / (1 + tc.square(x)),
    s / x,
    tc.max(A, 0),
    tc.min(tc.diag(x), 1),
    tc.maximum(tc.diag(x), tc.eye(4)),
    tc.largest_step(x * x + 1, -x),
    tc.sum_squares(tc.diag(x) @ A.T),
    tc.einsum("ijk,jk->i", T, A),
    tc.tprod(T, (1, -1, 2), A, (-1, 3)),
    tc.trace(tc.diag(x)),
    tc.solve(tc.ldl(SPD), y),
    tc.logdet(tc.lu(SPD)),
    tc.inv(tc.ldl(SPD)),
    tc.gradient(tc.logdet(tc.ldl(SPD)), S),
    tc.hessian(tc.sum_squares(A @ x - y) + tc.sum(tc.exp(x)), x),
    tc.gradient(tc.diag(x) @ A.T @ y, x),
    tc.constant([[1.0, 0.0], [3.0, 4.0]]) @ x[:2],
]


def _code(expressions: list[tc.Expression]) -> Computation:
    code = Computation()
    for variable in VARIABLES:
        code.declare_set(variable)
    code.declare_get(expressions, "get_all")
    return code


def _check(code: Computation) -> tuple[int, int]:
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
    # with scan_constants=False; by default the nonzeros (few blocks) are the pattern
    code = _code([tc.constant([[1.0, 0.0], [3.0, 4.0]]) @ x[:2]])
    for scan, nnz in ((False, 4), (None, 3)):
        result = block_sparsities(code.graph(), scan_constants=scan)
        constant = [
            s for n, s in zip(result.graph.nodes, result.sparsities) if n.kind == "constant"
        ]
        if scan is False:
            assert constant[0].blocks == (AffineBlock((0, 0), ((0, 1), (1, 0)), (2, 2)),)
        assert constant[0].nnz == nnz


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
    """The scaling test of step 2: at 10 times the sizes (from 200: at 50, the order of the operands,
    set by a hash, can change a count by one), the same numbers of
    blocks and rule time outside the factorizations (which fall back to scalars until step 5)."""
    counts = []
    for size in (200, 2000):
        graph = _benchmark_at(name, size).graph()
        start = time.perf_counter()
        result = block_sparsities(graph)
        rules = time.perf_counter() - start - result.fallback_seconds
        assert set(result.fallbacks) <= {"ldl", "ldl_d", "solve"}
        counts.append(
            sum(
                len(s.blocks)
                for n, s in zip(graph.nodes, result.sparsities)
                if n.kind not in ("ldl", "ldl_d", "solve")
            )
        )
        assert rules < 1.0
    assert counts[0] == counts[1]


def test_constants_scanned_when_few_blocks():
    # a constant's nonzeros are its pattern when they form at most MAX_CONSTANT_BLOCKS blocks (or
    # are few: next test), else it is one dense block; True and False force either
    from pytenscalc.codegen.core.blocks import MAX_CONSTANT_BLOCKS

    x = tc.variable("x", 30, 30)
    band = np.triu(np.tril(np.full((30, 30), 2.0), 1), -1)  # tridiagonal: 3 blocks
    holes = np.full((30, 30), 2.0) - 2 * np.eye(30)  # zero diagonal: 57 blocks
    for value, scanned in ((band, True), (holes, False)):
        constant = tc.constant(value)
        code = Computation()
        code.declare_set(x)
        code.declare_get([constant * x], "get_all")
        graph = code.graph()
        k = next(i for i, node in enumerate(graph.nodes) if node.kind == "constant")
        default = block_sparsities(graph).sparsities[k]
        listed = block_sparsities(graph, scan_constants=True).sparsities[k]
        dense = block_sparsities(graph, scan_constants=False).sparsities[k]
        assert len(dense.blocks) == 1 and dense.nnz == 900
        assert listed.nnz == np.count_nonzero(value)
        assert (len(listed.blocks) <= MAX_CONSTANT_BLOCKS) == scanned
        assert default.blocks == (listed.blocks if scanned else dense.blocks)


def test_constants_with_few_nonzeros_keep_their_zeros(monkeypatch):
    # scattered nonzeros, in many blocks: the pattern when they are few, in not too many blocks
    from pytenscalc.codegen.core import blocks

    rng = np.random.default_rng(0)
    few = (rng.random((40, 50)) < 0.04) * 1.5
    many = (rng.random((40, 50)) < 0.5) * 1.5

    def nonzeros(value: np.ndarray) -> tuple[int, int]:
        code = Computation()
        x = tc.variable("x", 50)
        code.declare_set(x)
        code.declare_get([tc.constant(value) @ x], "get_all")
        graph = code.graph()
        k = next(i for i, node in enumerate(graph.nodes) if node.kind == "constant")
        sparsity = block_sparsities(graph).sparsities[k]
        return sparsity.nnz, len(sparsity.blocks)

    nnz, count = nonzeros(few)
    assert nnz == np.count_nonzero(few) and count > blocks.MAX_CONSTANT_BLOCKS
    assert nonzeros(many) == (many.size, 1)
    monkeypatch.setattr(blocks, "MAX_SPARSE_BLOCKS", count - 1)
    assert nonzeros(few) == (few.size, 1)


def test_merge_does_not_depend_on_the_order_of_the_blocks():
    # single entries of a grid, shuffled, merge into the grid
    rng = np.random.default_rng(0)
    entries = [AffineBlock((2 * i, 3 * j)) for i in range(6) for j in range(8)]
    expected = merge(entries)
    assert len(expected) == 1 and expected[0].size == 48
    for _ in range(3):
        assert merge([entries[k] for k in rng.permutation(48)]) == expected


def _random_blocks(rng: np.random.Generator, count: int) -> list[AffineBlock]:
    """Disjoint blocks of a matrix of 12 x 12: runs along a row, a column or a diagonal."""
    blocks: list[AffineBlock] = []
    taken: set[tuple[int, ...]] = set()
    for _ in range(count):
        step = [(0, 1), (0, 2), (1, 0), (3, 0), (1, 1), (1, -1)][rng.integers(6)]
        start = tuple(int(v) for v in rng.integers(0, 12, 2))
        length = int(rng.integers(1, 6))
        entries = [tuple(s + k * d for s, d in zip(start, step)) for k in range(length)]
        if any(not (0 <= v < 12) for e in entries for v in e) or taken.intersection(entries):
            continue
        taken.update(entries)
        blocks.append(AffineBlock(start, (step,), (length,)).normalized())
    return blocks


def _entries(blocks: list[AffineBlock]) -> list[tuple[int, ...]]:
    return sorted(tuple(entry) for block in blocks for entry in block.subscripts().T.tolist())


def test_union_and_merge_keep_the_entries_of_irregular_blocks():
    # each entry of the operands once
    rng = np.random.default_rng(0)
    for _ in range(200):
        groups = [_random_blocks(rng, 12) for _ in range(3)]
        assert _entries(merge(groups[0])) == _entries(groups[0])
        expected = sorted({entry for group in groups for entry in _entries(group)})
        assert _entries(union(groups)) == expected


def test_runs_that_share_a_value():
    # the test that skips pairs of blocks with interleaved subscripts, against the listed values
    from pytenscalc.codegen.core.blocks import Run, _share_value

    rng = np.random.default_rng(0)

    def values(run: Run) -> set[int]:
        if isinstance(run, frozenset):
            return set(run)
        return {run[0] + k * run[1] for k in range(run[2])}

    def random_run() -> Run:
        if rng.random() < 0.3:
            return frozenset(rng.integers(-20, 20, 4).tolist())
        count = int(rng.integers(1, 9))
        step = int(rng.choice([-7, -4, -3, -1, 1, 2, 3, 6, 8])) if count > 1 else 0
        return int(rng.integers(-20, 20)), step, count

    for _ in range(5000):
        a, b = random_run(), random_run()
        assert _share_value(a, b) == bool(values(a) & values(b)), (a, b)


def test_meeting_finds_every_combination_with_a_common_entry():
    # of the blocks of A[i, j] and B[j, k], those with a value of j in common
    from pytenscalc.codegen.core.blocks import meeting

    rng = np.random.default_rng(0)
    for _ in range(50):
        a, b = _random_blocks(rng, 10), _random_blocks(rng, 10)
        found = list(meeting([a, b], [(0, 1), (1, 2)]))
        assert found == sorted(found)
        for i, first in enumerate(a):
            columns = {j for _, j in _entries([first])}
            for k, second in enumerate(b):
                if columns & {j for j, _ in _entries([second])}:
                    assert (i, k) in found
    assert list(meeting([a, []], [(0, 1), (1, 2)])) == []


def test_dense_constant_with_zeros_warns_before_a_factorization():
    # a constant taken as one dense block (too many blocks of nonzeros) warns only when its values
    # reach a factorization; one with few blocks of nonzeros does not
    x = tc.variable("x", 30, 30)
    b = tc.variable("b", 30)
    holes = tc.constant(np.full((30, 30), 2.0) - 2 * np.eye(30))  # zero diagonal: 57 blocks
    band = tc.constant(np.triu(np.tril(np.full((30, 30), 2.0), 1), -1))  # tridiagonal: 3 blocks
    cases = (
        (tc.solve(tc.lu(holes * x + tc.eye(30, 30)), b), True),
        (holes * x, False),
        (tc.solve(tc.lu(band * x + tc.eye(30, 30)), b), False),
    )
    for expression, warns in cases:
        code = Computation()
        code.declare_set(x)
        code.declare_set(b)
        code.declare_get([expression], "get")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            block_sparsities(code.graph())
        found = [w for w in caught if issubclass(w.category, tc.ConstantZerosWarning)]
        assert bool(found) == warns
