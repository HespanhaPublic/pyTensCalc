"""The LDL factorization on stages (:mod:`pytenscalc.codegen.core.stage_ldl`, the solvers' option
``c_ldl_ordering="stages"``)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from test_orderings import _chains

from pytenscalc.codegen.core.blocks import blocks_from_indices
from pytenscalc.codegen.core.stage_ldl import (
    COSTLIER,
    LONG,
    OPTIONS,
    PIVOT_LATENCY,
    TERM_LATENCY,
    Line,
    NoStages,
    Rows,
    StageFactor,
    critical_path,
    factor_operations,
    factor_pivots,
    find_stages,
    fold_of,
    ldl_program,
    minimum_degree_operations,
    narrow_stages,
    run_program,
    solve_program,
    stage_factor,
)
from pytenscalc.symbolic.affine import AffineBlock


def _chain_blocks(stages: int) -> list[AffineBlock]:
    """The blocks of the pattern of :func:`test_orderings._chains`, as a solver's Newton matrix
    has them: one line along the stages for each coupling of two chains (both triangles)."""
    t = stages
    blocks = [AffineBlock((0, 0), ((1, 1),), (3 * t,))]
    for (r, c), count in (
        ((0, t), t),  # a_k with b_k
        ((0, 2 * t), t),  # a_k with c_k
        ((t, 2 * t), t),  # b_k with c_k
        ((0, 1), t - 1),  # a_k with a_k+1
        ((t, 2 * t + 1), t - 1),  # b_k with c_k+1
    ):
        blocks.append(AffineBlock((r, c), ((1, 1),), (count,)))
        blocks.append(AffineBlock((c, r), ((1, 1),), (count,)))
    return blocks


def _stage_factor(stages: int) -> StageFactor:
    return stage_factor(3 * stages, _chain_blocks(stages))


def _eliminate(rows: list[dict[int, int]], order: list[int]) -> list[list[int]]:
    """The rows of each column of L, eliminating on entries in ``order``."""
    remaining = [set(row) - {i} for i, row in enumerate(rows)]
    columns = []
    for v in order:
        others = remaining[v]
        columns.append(sorted(others))
        for u in others:
            remaining[u].discard(v)
            remaining[u] |= others - {u}
        remaining[v] = set()
    return columns


def test_pattern_equals_the_elimination_on_entries() -> None:
    """The ordering is a permutation, and the factor's pattern from the stages is that of the
    elimination on entries in the same order."""
    rows = _chains(40)
    pivots = factor_pivots(_stage_factor(40))
    order = [p for p, _ in pivots]
    assert sorted(order) == list(range(len(rows)))
    assert [column for _, column in pivots] == _eliminate(rows, order)


@pytest.mark.parametrize("folds", [False, True])
def test_ldl_and_solve_on_random_values(folds: bool) -> None:
    """The programs' solution of ``A x = b`` matches numpy's on random values (diagonally
    dominant) with the pattern of ``A``, eliminating from one end or from both."""
    rows = _chains(30)
    n = len(rows)
    rng = np.random.default_rng(0)
    a = np.zeros((n, n))
    for i, row in enumerate(rows):
        for j in row:
            if j < i:
                a[i, j] = a[j, i] = rng.standard_normal()
    a += np.diag(1 + np.abs(a).sum(axis=1))
    factor = stage_factor(3 * 30, _chain_blocks(30), folds=folds)
    assert (factor.fold is not None) == folds
    ldl = ldl_program(factor)
    solve = solve_program(factor, ldl.slots)
    slots = ldl.slots
    slots.place()
    folded = factor.fold.row if factor.fold is not None else (lambda row: row)
    memory = np.zeros(slots.size)
    for i, row in enumerate(rows):
        for j in row:
            if j <= i:
                memory[slots.slot(slots.key("F", folded(i), folded(j)))] = a[i, j]
    run_program(ldl, memory)
    b = rng.standard_normal(n)
    for i in range(n):
        memory[slots.slot(slots.key("y", folded(i)))] = b[i]
    run_program(solve, memory)
    x = np.array([memory[slots.slot(slots.key("y", folded(i)))] for i in range(n)])
    np.testing.assert_allclose(x, np.linalg.solve(a, b), rtol=1e-10, atol=1e-12)


def test_border_fill_from_a_sweep() -> None:
    """A border pivot reads its entries with other border rows, which the swept pivots fill in
    place: here a chain ``u`` (rows 0-11) coupled to a border row (13) and to a dense border
    (26-31), so that rows 13 and 26-31 get fill without a matrix entry (the Newton matrix of
    the matrix game in ``test_examples.py``, whose LDL on stages had a relative error of 0.08).
    The slots without an entry start with garbage, as from a previous factorization."""
    n = 32
    blocks = [
        AffineBlock((0, 0), ((1, 1),), (n,)),
        AffineBlock((0, 13), ((1, 0),), (12,)),
        AffineBlock((13, 0), ((0, 1),), (12,)),
        AffineBlock((0, 14), ((1, 1), (14, -14)), (12, 2)),
        AffineBlock((0, 26), ((0, 1), (1, 0)), (6, 13)),
        AffineBlock((26, 0), ((1, 0), (0, 1)), (6, 13)),
    ]
    rng = np.random.default_rng(0)
    a = np.zeros((n, n))
    for i, j in sorted(_entries(blocks)):
        if j < i:
            a[i, j] = a[j, i] = rng.standard_normal()
    a += np.diag(1 + np.abs(a).sum(axis=1))
    factor = stage_factor(n, blocks)
    assert factor.stages.border  # the case of the fix
    ldl = ldl_program(factor)
    solve = solve_program(factor, ldl.slots)
    slots = ldl.slots
    slots.place()
    folded = factor.fold.row if factor.fold is not None else (lambda row: row)
    memory = np.full(slots.size, 7.0)  # garbage
    for i in range(n):
        for j in range(i + 1):
            if a[i, j] != 0:
                memory[slots.slot(slots.key("F", folded(i), folded(j)))] = a[i, j]
    run_program(ldl, memory)
    b = rng.standard_normal(n)
    for i in range(n):
        memory[slots.slot(slots.key("y", folded(i)))] = b[i]
    run_program(solve, memory)
    x = np.array([memory[slots.slot(slots.key("y", folded(i)))] for i in range(n)])
    np.testing.assert_allclose(x, np.linalg.solve(a, b), rtol=1e-10, atol=1e-12)


def test_programs_do_not_grow_with_the_size() -> None:
    """At 4 times the stages, the same stages are simulated and the programs are as long."""
    small = _stage_factor(30)
    large = _stage_factor(120)
    assert small.simulated == large.simulated
    for program in (ldl_program, lambda f: solve_program(f, ldl_program(f).slots)):
        assert program(small).length() == program(large).length()


def _exact_critical_path(factor: StageFactor) -> int:
    """The latency model of :func:`critical_path` over every pivot of the factor."""
    finish: dict[int, int] = {}
    waiting: dict[int, list[int]] = {}  # row -> earlier pivots whose column holds it
    for pivot, column in factor_pivots(factor):
        earlier = waiting.pop(pivot, [])
        latency = PIVOT_LATENCY + TERM_LATENCY * math.ceil(math.log2(len(earlier) + 1))
        finish[pivot] = latency + max((finish[k] for k in earlier), default=0)
        for row in column:
            waiting.setdefault(row, []).append(pivot)
    return max(finish.values())


@pytest.mark.parametrize("options", OPTIONS)
def test_critical_path_estimate(options: tuple[int, bool]) -> None:
    """The estimate from a few iterations of each loop is within 10% of the longest chain over
    every pivot, at two sizes."""
    for stages in (30, 120):
        factor = stage_factor(3 * stages, _chain_blocks(stages), (options,))
        exact = _exact_critical_path(factor)
        assert abs(critical_path(factor) - exact) <= 0.1 * exact


def _entries(blocks: list[AffineBlock]) -> set[tuple[int, int]]:
    result = set()
    for block in blocks:
        for k in np.ndindex(*block.counts):
            result.add(
                tuple(
                    s + sum(n * step[d] for n, step in zip(k, block.steps))
                    for d, s in enumerate(block.start)
                )
            )
    return result


def test_fold_permutes_the_pattern() -> None:
    """The fold is a permutation that is its own inverse, and the folded blocks are the
    matrix's pattern permuted, each line with a row step not negative."""
    n, blocks = 3 * 31, _chain_blocks(31)
    fold = fold_of(find_stages(Rows(n, blocks)))
    assert fold is not None
    permutation = [fold.row(row) for row in range(n)]
    assert sorted(permutation) == list(range(n))
    assert all(fold.row(permutation[row]) == row for row in range(n))
    folded = fold.blocks(blocks)
    assert all(block.steps[0][0] >= 0 for block in folded if block.steps)
    assert _entries(folded) == {(permutation[r], permutation[c]) for r, c in _entries(blocks)}


def test_fold_of_a_line_across_many_chains() -> None:
    """A right-hand side along all the rows of stages with interleaved chains has a piece per row:
    too many to choose stages by, but once they are chosen the code can still be written."""
    stages, chains = 300, 2
    n = stages * chains
    blocks = [AffineBlock((0, 0), ((chains, chains),), (stages,))]
    blocks.append(AffineBlock((1, 1), ((chains, chains),), (stages,)))
    for r, c, count in ((0, 1, stages), (0, chains, stages - 1), (1, chains + 1, stages - 1)):
        blocks.append(AffineBlock((r, c), ((chains, chains),), (count,)))
        blocks.append(AffineBlock((c, r), ((chains, chains),), (count,)))
    fold = fold_of(find_stages(Rows(n, blocks)))
    assert fold is not None
    line = Line(0, 0, 1, 1, n)
    with pytest.raises(NoStages):
        fold.lines(line)
    rows = {
        k + i: folded.r0 + i * folded.dr
        for k, folded in fold.lines(line, limit=None)
        for i in range(folded.count)
    }
    assert rows == {row: fold.row(row) for row in range(n)}


def _joined_chains_blocks(t: int, joined: bool) -> list[AffineBlock]:
    """Two chains ``a`` and ``b`` (``a_k`` coupled with ``b_k`` and ``a_k+1``, ``b_k`` with
    ``b_k+1``) and the multipliers of their bounds, ``m`` of ``a`` then of ``b``, stored one after
    the other: coupled with them by one line of ``2 t`` entries (``joined``) or by two."""
    couplings = [((0, t), t), ((0, 1), t - 1), ((t, t + 1), t - 1)]
    couplings += [((0, 2 * t), 2 * t)] if joined else [((0, 2 * t), t), ((t, 3 * t), t)]
    blocks = [AffineBlock((0, 0), ((1, 1),), (4 * t,))]
    for (r, c), count in couplings:
        blocks.append(AffineBlock((r, c), ((1, 1),), (count,)))
        blocks.append(AffineBlock((c, r), ((1, 1),), (count,)))
    return blocks


@pytest.mark.parametrize("t", [30, 90])
def test_chains_stored_one_after_the_other_are_separated(t: int) -> None:
    """The multipliers of the bounds of two trajectories, coupled with them by one line, are two
    chains: read as one, stage k would be coupled with stage k + t, with a much costlier factor
    (as in the rocket problem of COPS, 13 to 40 times the operations)."""
    n, blocks = 4 * t, _joined_chains_blocks(t, joined=True)
    assert _entries(blocks) == _entries(_joined_chains_blocks(t, joined=False))
    assert find_stages(Rows(n, blocks)).width >= t - 1
    assert narrow_stages(n, blocks).width == 1
    factor = stage_factor(n, blocks, ldl=True)
    separate = stage_factor(n, _joined_chains_blocks(t, joined=False), ldl=True)
    assert factor_operations(factor) == factor_operations(separate)
    pivots = factor_pivots(factor)
    assert sorted(p for p, _ in pivots) == list(range(n))
    rows: list[dict[int, int]] = [{} for _ in range(n)]
    for r, c in _entries(blocks):
        rows[r][c] = 0
    assert [column for _, column in pivots] == _eliminate(rows, [p for p, _ in pivots])


def test_dense_matrix_has_no_stages() -> None:
    n = 20
    indices = np.arange(n * n, dtype=np.int64)
    with pytest.raises(NoStages):
        stage_factor(n, blocks_from_indices(indices, (n, n)))


def test_stages_coupled_with_all_the_others_are_refused() -> None:
    """A dense block along ``n`` stages, each coupled with all the others: no stage repeats, so
    that their elimination would only cost time and memory."""
    n = 40
    blocks = [AffineBlock((0, 0), ((1, 1),), (2 * n,))]
    blocks.append(AffineBlock((0, n), ((1, 1),), (n,)))
    blocks.append(AffineBlock((n, 0), ((1, 1),), (n,)))
    for d in range(1, n):  # each stage with the one d later
        blocks.append(AffineBlock((0, d), ((1, 1),), (n - d,)))
        blocks.append(AffineBlock((d, 0), ((1, 1),), (n - d,)))
    stages = find_stages(Rows(2 * n, blocks))
    assert stages.width == stages.count - 1
    with pytest.raises(NoStages, match="coupled with nearly all"):
        stage_factor(2 * n, blocks, ldl=True)
    stage_factor(2 * n, blocks)  # an LU keeps them: its other pivot order can be less accurate


def test_stages_costlier_than_minimum_degree_are_refused() -> None:
    """Two chains coupled at random, by single entries, have stages coupled across many of them,
    whose elimination costs many times that of minimum degree, which an LDL uses instead."""
    t = 100
    rng = np.random.default_rng(1)
    blocks = [AffineBlock((0, 0), ((1, 1),), (2 * t,))]
    pairs = [((0, t), t), ((0, 1), t - 1)]
    pairs += [((int(i), t + int(j)), 1) for i, j in rng.integers(0, t, size=(25, 2)) if i != j]
    for (r, c), count in pairs:
        steps, counts = (((1, 1),), (count,)) if count > 1 else ((), ())
        blocks.append(AffineBlock((r, c), steps, counts))
        blocks.append(AffineBlock((c, r), steps, counts))
    stages = narrow_stages(2 * t, blocks)
    assert stages.width >= LONG
    least = minimum_degree_operations(2 * t, blocks)
    assert factor_operations(stage_factor(2 * t, blocks)) > COSTLIER * least
    with pytest.raises(NoStages, match="more operations"):
        stage_factor(2 * t, blocks, ldl=True)


def test_minimum_degree_operations() -> None:
    """The operations counted are those of the elimination on entries."""
    from pytenscalc.codegen.core.factorizations import _symmetric_ordering

    n = 60
    # one value for each entry and its symmetric one, so that no pivot vanishes
    rows = [{j: min(i, j) * n + max(i, j) for j in row} for i, row in enumerate(_chains(20))]
    columns = _eliminate(rows, _symmetric_ordering(rows).tolist())
    expected = sum(len(c) * (len(c) + 3) // 2 for c in columns)
    assert minimum_degree_operations(n, _chain_blocks(20)) == expected


def _arx_kkt_blocks(T: int) -> tuple[int, list[AffineBlock]]:
    """The blocks of ``[[I, G'], [G, -e I]]``, the matrix of the least-squares start of the
    equality multipliers of the TensCalc paper's ARX MPC (``examples/tenscalc_paper/mpc_arx.py``,
    order 5, horizon ``T``): ``G`` the Jacobian of ``y1 = sum_i alpha_i y[...] + beta_i u[...]``
    with respect to the inputs and outputs, whose first 5 rows also read the past (short rows)."""
    import pytenscalc as tc
    from pytenscalc.codegen import Computation
    from pytenscalc.codegen.core.blocks import block_sparsities

    n = 5
    u_past, y0 = tc.variable("u_past", n - 1), tc.variable("y0", n)
    alpha, beta = tc.variable("alpha", n), tc.variable("beta", n)
    u_future, y1 = tc.variable("u_future", T), tc.variable("y1", T)
    y = tc.concatenate([y0, y1])
    u = tc.concatenate([u_past, u_future])
    model = y[n - 1 : n - 1 + T] * alpha[0] + u[n - 1 : n - 1 + T] * beta[0]
    for i in range(1, n):
        model = (
            model + y[n - 1 - i : n - 1 - i + T] * alpha[i] + u[n - 1 - i : n - 1 - i + T] * beta[i]
        )
    G = y1 - model
    G_u = tc.concatenate([tc.gradient(G, u_future), tc.gradient(G, y1)], axis=1)
    e = tc.variable("e")
    top = tc.concatenate([tc.eye(2 * T, 2 * T), G_u.T], axis=1)
    bottom = tc.concatenate([G_u, -e * tc.eye(T, T)], axis=1)
    matrix = tc.concatenate([top, bottom], axis=0)
    code = Computation()
    for v in (u_past, y0, alpha, beta, u_future, y1, e):
        code.declare_set(v)
    code.rewrite_rules = ()  # keep the matrix as written, to find it in the graph
    code.declare_get(matrix, "get")
    graph = code.graph()
    blocks = block_sparsities(graph)
    k = next(k for k, node in enumerate(graph.nodes) if node.same_as(matrix))
    return 3 * T, list(blocks.sparsities[k].blocks)


@pytest.mark.parametrize("T", [31, 32, 63])
def test_loop_bodies_read_only_written_entries(T: int) -> None:
    """A repeated stage repeats the pattern of the fill, not always the earlier pivots that the
    left-looking LDL reads: in the ARX MPC's matrix from ``T = 32`` on, a loop's first iteration
    read a short row's pivot (row 67) whose column holds that iteration's row only, so the
    later iterations read an entry that nothing writes (NaN on ``c-blocks``, whose memory starts
    as NaN; 0 in a zeroed memory, which hid it). The slots without a matrix entry start as NaN
    here."""
    n, blocks = _arx_kkt_blocks(T)
    rng = np.random.default_rng(0)
    a = np.zeros((n, n))
    for i, j in sorted(_entries(blocks)):
        if j < i:
            a[i, j] = a[j, i] = rng.standard_normal()
    a += np.diag(1 + np.abs(a).sum(axis=1))
    factor = stage_factor(n, blocks, ldl=True)
    ldl = ldl_program(factor)
    solve = solve_program(factor, ldl.slots)
    slots = ldl.slots
    slots.place()
    folded = factor.fold.row if factor.fold is not None else (lambda row: row)
    memory = np.full(slots.size, np.nan)
    for i in range(n):
        for j in range(i + 1):
            if a[i, j] != 0:
                memory[slots.slot(slots.key("F", folded(i), folded(j)))] = a[i, j]
    run_program(ldl, memory)
    b = rng.standard_normal(n)
    for i in range(n):
        memory[slots.slot(slots.key("y", folded(i)))] = b[i]
    run_program(solve, memory)
    x = np.array([memory[slots.slot(slots.key("y", folded(i)))] for i in range(n)])
    np.testing.assert_allclose(x, np.linalg.solve(a, b), rtol=1e-10, atol=1e-12)
