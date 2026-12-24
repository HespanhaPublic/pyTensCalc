"""The row matching and the numeric LU on stages (:mod:`pytenscalc.codegen.core.stage_lu`), and
their C code in ``c-blocks``."""

from __future__ import annotations

import re

import numpy as np
import pytest
import scipy.sparse
import scipy.sparse.linalg
from test_stage_ldl import _chain_blocks

import pytenscalc as tc
from pytenscalc.codegen import Computation, compile_c
from pytenscalc.codegen.backends.c.c_blocks import _slot_statements, generate_c_blocks
from pytenscalc.codegen.core import stage_ldl, stage_lu
from pytenscalc.codegen.core.blocks import block_sparsities
from pytenscalc.codegen.core.stage_ldl import (
    NoStages,
    StageFactor,
    factor_pivots,
    ldl_program,
    run_program,
    stage_factor,
)
from pytenscalc.codegen.core.stage_lu import (
    entry_key,
    lu_program,
    lu_solve_program,
    matched_stage_factor,
    permutation,
    permuted_blocks,
    row_matching,
)
from pytenscalc.symbolic.affine import AffineBlock

# The blocks of the equilibrium solver's Newton matrix W of mpcmhe_dcmotor_60_40 and _300_200
# (benchmarks/bench_pytenscalc.py), as (start, steps, counts): 502 of the 1,082 diagonal entries
# of the first are structurally zero.
_DCMOTOR = {
    (60, 40): (
        1082,
        [
            ((0, 0), ((59, 59), (202, 202)), (2, 2)),
            ((0, 502), ((1, 1), (702, -502)), (60, 2)),
            ((0, 762), ((1, 1), (0, 60)), (60, 2)),
            ((1, 1), ((1, 1), (202, 202)), (58, 2)),
            ((60, 60), ((0, 502),), (2,)),
            ((61, 562), ((0, 100),), (2,)),
            ((62, 62), ((99, 99),), (2,)),
            ((62, 662), ((1, 1), (600, -600)), (100, 2)),
            ((62, 882), ((1, 1), (0, 100)), (100, 2)),
            ((63, 63), ((1, 1),), (98,)),
            ((162, 162), ((1, 1), (200, 0)), (39, 2)),
            ((162, 362), ((1, 1),), (400,)),
            ((162, 363), ((1, 1), (100, 0), (200, 200)), (99, 2, 2)),
            ((262, 463), ((1, 1), (200, 200)), (99, 2)),
            ((402, 202), ((59, 59),), (2,)),
            ((403, 203), ((1, 1),), (58,)),
            ((562, 60), (), ()),
            ((562, 61), ((100, 0),), (2,)),
            ((562, 162), ((1, 1),), (200,)),
            ((563, 162), ((1, 1), (100, 100)), (99, 2)),
            ((563, 262), ((1, 1),), (99,)),
            ((762, 0), ((1, 1), (60, 0)), (60, 2)),
            ((762, 762), ((1, 1),), (320,)),
            ((882, 62), ((1, 1), (100, 0)), (100, 2)),
        ],
    ),
    (300, 200): (
        5402,
        [
            ((0, 0), ((299, 299), (1002, 1002)), (2, 2)),
            ((0, 2502), ((1, 1), (3502, -2502)), (300, 2)),
            ((0, 3802), ((1, 1), (0, 300)), (300, 2)),
            ((1, 1), ((1, 1), (1002, 1002)), (298, 2)),
            ((300, 300), ((0, 2502),), (2,)),
            ((301, 2802), ((0, 500),), (2,)),
            ((302, 302), ((499, 499),), (2,)),
            ((302, 3302), ((1, 1), (3000, -3000)), (500, 2)),
            ((302, 4402), ((1, 1), (0, 500)), (500, 2)),
            ((303, 303), ((1, 1),), (498,)),
            ((802, 802), ((1, 1), (1000, 0)), (199, 2)),
            ((802, 1802), ((1, 1),), (2000,)),
            ((802, 1803), ((1, 1), (500, 0), (1000, 1000)), (499, 2, 2)),
            ((1302, 2303), ((1, 1), (1000, 1000)), (499, 2)),
            ((2002, 1002), ((299, 299),), (2,)),
            ((2003, 1003), ((1, 1),), (298,)),
            ((2802, 300), (), ()),
            ((2802, 301), ((500, 0),), (2,)),
            ((2802, 802), ((1, 1),), (1000,)),
            ((2803, 802), ((1, 1), (500, 500)), (499, 2)),
            ((2803, 1302), ((1, 1),), (499,)),
            ((3802, 0), ((1, 1), (300, 0)), (300, 2)),
            ((3802, 3802), ((1, 1),), (1600,)),
            ((4402, 302), ((1, 1), (500, 0)), (500, 2)),
        ],
    ),
}

# The same for horizons T = 10 and L = 20 (tests/solvers/test_examples.py::test_mpcmhe_dcmotor):
# P W is folded, and a line of it starts a piece at the middle row of a reversed run.
_DCMOTOR_SMALL = (
    302,
    [
        ((0, 0), ((9, 9), (62, 62)), (2, 2)),
        ((0, 152), ((1, 1), (212, -152)), (10, 2)),
        ((0, 222), ((1, 1), (0, 10)), (10, 2)),
        ((1, 1), ((1, 1), (62, 62)), (8, 2)),
        ((10, 10), ((0, 152),), (2,)),
        ((11, 162), ((0, 30),), (2,)),
        ((12, 12), ((29, 29),), (2,)),
        ((12, 192), ((1, 1), (180, -180)), (30, 2)),
        ((12, 242), ((1, 1), (0, 30)), (30, 2)),
        ((13, 13), ((1, 1),), (28,)),
        ((42, 42), ((1, 1), (60, 0)), (19, 2)),
        ((42, 102), ((1, 1),), (120,)),
        ((42, 103), ((1, 1), (60, 60)), (29, 2)),
        ((72, 103), ((1, 1), (0, 30), (60, 60)), (29, 2, 2)),
        ((122, 62), ((9, 9),), (2,)),
        ((123, 63), ((1, 1),), (8,)),
        ((162, 10), (), ()),
        ((162, 11), ((30, 0),), (2,)),
        ((162, 42), ((1, 1),), (60,)),
        ((163, 42), ((1, 1),), (29,)),
        ((163, 72), ((1, 1), (30, 0)), (29, 2)),
        ((222, 0), ((1, 1), (10, 0)), (10, 2)),
        ((222, 222), ((1, 1),), (80,)),
        ((242, 12), ((1, 1), (30, 0)), (30, 2)),
    ],
)


def _dcmotor(size: tuple[int, int]) -> tuple[int, list[AffineBlock]]:
    n, literal = _DCMOTOR[size]
    return n, [AffineBlock(start, steps, counts) for start, steps, counts in literal]


def _entries(blocks: list[AffineBlock]) -> set[tuple[int, int]]:
    result = set()
    for block in blocks:
        for k in np.ndindex(*block.counts):
            result.add(
                tuple(
                    block.start[d] + sum(i * step[d] for i, step in zip(k, block.steps))
                    for d in range(2)
                )
            )
    return result


@pytest.mark.parametrize("size", list(_DCMOTOR))
def test_matching_puts_a_nonzero_on_every_diagonal_entry(size: tuple[int, int]) -> None:
    """The runs take every row once, the permuted blocks are ``P W``'s pattern, and its
    diagonal has no structural zero."""
    n, blocks = _dcmotor(size)
    entries = _entries(blocks)
    assert sum((i, i) not in entries for i in range(n)) > 0
    runs = row_matching(n, blocks)
    rows = permutation(n, runs)
    assert sorted(rows.tolist()) == list(range(n))
    position = np.empty(n, dtype=np.int64)
    position[rows] = np.arange(n)
    permuted = _entries(permuted_blocks(blocks, runs))
    assert permuted == {(int(position[r]), c) for r, c in entries}
    assert all((i, i) in permuted for i in range(n))


def test_matching_does_not_grow_with_the_size() -> None:
    """The same runs at both sizes, and the stage elimination of ``P W`` (``P W + (P W)'``)
    repeats its stages: the same simulated stages and the same LDL program."""
    results = []
    for size in _DCMOTOR:
        n, blocks = _dcmotor(size)
        runs = row_matching(n, blocks)
        factor = stage_factor(n, permuted_blocks(blocks, runs))
        results.append(
            (
                [(run.row_step > 0, run.count > 2) for run in runs],
                factor.simulated,
                ldl_program(factor).length(),
            )
        )
    assert results[0] == results[1]
    assert len(row_matching(*_dcmotor((60, 40)))) == 9


def test_fold_with_chains_starting_at_different_stages_is_not_kept() -> None:
    """``W``'s chains start at stages 0, 1 and 40: its fold does not pair the stages (k,
    count - 1 - k), and it would simulate every stage; ``stage_factor`` keeps an elimination that
    repeats."""
    simulated = []
    for size in _DCMOTOR:
        n, blocks = _dcmotor(size)
        factor = stage_factor(n, blocks)
        assert factor.fold is None
        simulated.append(factor.simulated)
    assert simulated[0] == simulated[1] < 60


def test_lu_in_the_stage_order_has_no_zero_pivots() -> None:
    """An LU without pivoting of ``P W`` in the stage order, on random values in [1, 1.5] (those
    the scalar LU pivots on), meets no zero pivot."""
    n, blocks = _dcmotor((60, 40))
    runs = row_matching(n, blocks)
    rows = permutation(n, runs)
    position = np.empty(n, dtype=np.int64)
    position[rows] = np.arange(n)
    order = np.array([p for p, _ in factor_pivots(stage_factor(n, permuted_blocks(blocks, runs)))])
    entries = np.array(sorted(_entries(blocks)))  # shape: (nonzeros, 2)
    rng = np.random.default_rng(0)
    for _ in range(5):
        values = rng.uniform(1, 1.5, len(entries))  # shape: (nonzeros,)
        matrix = scipy.sparse.csc_matrix(
            (values, (position[entries[:, 0]], entries[:, 1])), shape=(n, n)
        )
        ordered = matrix[order][:, order].tocsc()
        lu = scipy.sparse.linalg.splu(
            ordered,
            permc_spec="NATURAL",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
        assert (lu.perm_r == np.arange(n)).all()  # no row exchange: the stage order's pivots
        pivots = np.abs(lu.U.diagonal())  # shape: (n,)
        largest = abs(ordered).max(axis=0).toarray().ravel()  # shape: (n,)
        assert (pivots / largest).min() > 1e-6


def test_structurally_singular_matrix_raises() -> None:
    """A matrix with an empty column has no matching."""
    blocks = [
        AffineBlock((0, 0), ((1, 1),), (10,)),
        AffineBlock((10, 0), ((1, 0),), (2,)),  # rows 10 and 11 only in column 0
    ]
    with pytest.raises(NoStages):
        row_matching(12, blocks)


def _run_lu(
    factor: StageFactor,
    values: dict[tuple[int, int], float],
    threshold: float = 0.0,
    seed: int = 0,
    stale: float = 0.0,
) -> tuple[float, float, dict[int, float]]:
    """Run the LU and solve programs on a matrix's entries ``values``; return ``|L U - Q A Q'|``
    relative to ``|A|``, the solve's residual relative to ``|b|``, and the pivots by row. The
    other slots start at ``stale``, but the transposed entries at zero, as in ``c-blocks``, which
    zeroes only those."""
    n = max(max(i, j) for i, j in values) + 1
    fold = factor.fold.row if factor.fold is not None else (lambda row: row)
    pivots = [(fold(p), [fold(i) for i in c]) for p, c in factor_pivots(factor)]
    position = {p: q for q, (p, _) in enumerate(pivots)}
    program = lu_program(factor, threshold)
    slots = program.slots
    solve = lu_solve_program(factor, slots)
    for row in range(n):
        slots.key("y", row)
    pairs = {pair for i, j in values for pair in ((fold(i), fold(j)), (fold(j), fold(i)))}
    keys = {pair: entry_key(slots, position, *pair) for pair in pairs}
    slots.place()
    memory = np.full(slots.size, stale)  # shape: (slots.size,)
    for pair in pairs:  # zero where the matrix has no entry but the transposed one
        memory[slots.slot(keys[pair])] = 0.0
    for (i, j), value in values.items():
        memory[slots.slot(keys[(fold(i), fold(j))])] = value
    run_program(program, memory)
    rng = np.random.default_rng(seed)
    b = rng.standard_normal(n)  # shape: (n,)
    for row in range(n):
        memory[slots.slot(slots.key("y", fold(row)))] = b[row]
    run_program(solve, memory)
    x = np.array([memory[slots.slot(slots.key("y", fold(row)))] for row in range(n)])
    lower_entries, upper_entries = [], []
    for q, (p, column) in enumerate(pivots):
        upper_entries.append((q, q, memory[slots.slot(slots.key("U", p, p))]))
        for i in column:
            lower_entries.append((position[i], q, memory[slots.slot(slots.key("L", i, p))]))
            upper_entries.append((q, position[i], memory[slots.slot(slots.key("U", p, i))]))

    def sparse(triples: list[tuple[int, int, float]]) -> scipy.sparse.csr_matrix:
        r, c, v = zip(*triples)
        return scipy.sparse.csr_matrix((v, (r, c)), shape=(n, n))

    lower = sparse(lower_entries) + scipy.sparse.eye(n)
    upper = sparse(upper_entries)
    ordered = sparse([(position[fold(i)], position[fold(j)], v) for (i, j), v in values.items()])
    matrix = sparse([(i, j, v) for (i, j), v in values.items()])
    error = abs(lower @ upper - ordered).max() / abs(ordered).max()
    residual = np.abs(matrix @ x - b).max() / np.abs(b).max()
    diagonal = {p: memory[slots.slot(slots.key("U", p, p))] for p, _ in pivots}
    return float(error), float(residual), diagonal


def _random_values(blocks: list[AffineBlock], seed: int = 0) -> dict[tuple[int, int], float]:
    rng = np.random.default_rng(seed)
    return {entry: float(rng.uniform(1, 1.5)) for entry in sorted(_entries(blocks))}


@pytest.mark.parametrize("threshold", [0.0, 1e-8])
def test_lu_and_solve_of_the_permuted_matrix(threshold: float) -> None:
    """On random values in [1, 1.5] with the pattern of ``P W``, ``L U`` equals ``P W`` in the
    stage order and the solve's residual is small (about SuperLU's in the same order, 9e-13)."""
    n, blocks = _dcmotor((60, 40))
    permuted = permuted_blocks(blocks, row_matching(n, blocks))
    factor = stage_factor(n, permuted)
    error, residual, _ = _run_lu(factor, _random_values(permuted), threshold)
    assert error < 1e-12
    assert residual < 1e-10


@pytest.mark.parametrize("folds", [False, True])
def test_lu_and_solve_on_chains(folds: bool) -> None:
    """The LU of a matrix with a symmetric pattern and values that are not, eliminating from one
    end or from both (the fold), with sweeps and a loop over the repeated stages."""
    blocks = _chain_blocks(40)
    factor = stage_factor(120, blocks, folds=folds)
    assert (factor.fold is not None) == folds
    error, residual, _ = _run_lu(factor, _random_values(blocks))
    assert error < 1e-12
    assert residual < 1e-11


def test_lu_programs_do_not_grow_with_the_size() -> None:
    """The LU and solve programs of ``P W`` have as many operations at both sizes."""
    lengths = []
    for size in _DCMOTOR:
        n, blocks = _dcmotor(size)
        factor = stage_factor(n, permuted_blocks(blocks, row_matching(n, blocks)))
        program = lu_program(factor, 1e-8)
        lengths.append((program.length(), lu_solve_program(factor, program.slots).length()))
    assert lengths[0] == lengths[1]


def test_pivot_guard() -> None:
    """With a threshold, a zero pivot becomes the threshold times the largest absolute value of
    its column, and the factorization stays exact on the matrix with that pivot."""
    blocks = _chain_blocks(40)
    factor = stage_factor(120, blocks, folds=False)
    first = factor_pivots(factor)[0][0]
    values = _random_values(blocks)
    values[(first, first)] = 0.0
    _, _, diagonal = _run_lu(factor, values, threshold=1e-3)
    largest = max(abs(v) for (i, j), v in values.items() if j == first)
    assert diagonal[first] == pytest.approx(1e-3 * largest)
    values[(first, first)] = 1e-3 * largest
    error, residual, _ = _run_lu(factor, values, threshold=1e-3)
    assert error < 1e-12
    assert residual < 1e-9


@pytest.mark.parametrize("case", ["chains", "chains folded", "dcmotor", "border"])
def test_guard_scales_are_the_columns_largest_entries(case: str) -> None:
    """With a threshold so large that it replaces every pivot, each pivot is the threshold times
    the largest absolute value of its column of the matrix: the scales gathered by the operations
    (and, for the border, before them) cover every entry of the column and nothing else, though
    the slots of the fill hold stale values, as in ``c-blocks``. The case ``border`` is the matrix
    of ``test_stage_ldl.test_border_fill_from_a_sweep``, whose border rows get fill in place."""
    if case == "border":
        blocks = [
            AffineBlock((0, 0), ((1, 1),), (32,)),
            AffineBlock((0, 13), ((1, 0),), (12,)),
            AffineBlock((13, 0), ((0, 1),), (12,)),
            AffineBlock((0, 14), ((1, 1), (14, -14)), (12, 2)),
            AffineBlock((0, 26), ((0, 1), (1, 0)), (6, 13)),
            AffineBlock((26, 0), ((1, 0), (0, 1)), (6, 13)),
        ]
        factor = stage_factor(32, blocks)
        assert factor.stages.border
    elif case == "dcmotor":
        n, blocks = _dcmotor((60, 40))
        blocks = permuted_blocks(blocks, row_matching(n, blocks))
        factor = stage_factor(n, blocks)
    else:
        blocks = _chain_blocks(40)
        factor = stage_factor(120, blocks, folds=case == "chains folded")
    values = _random_values(blocks)
    threshold = 1e6
    _, _, diagonal = _run_lu(factor, values, threshold=threshold, stale=1e9)
    fold = factor.fold.row if factor.fold is not None else (lambda row: row)
    largest: dict[int, float] = {}
    for (i, j), value in values.items():
        largest[fold(j)] = max(largest.get(fold(j), 0.0), abs(value))
    for pivot, value in diagonal.items():
        assert abs(value) == pytest.approx(threshold * largest[pivot], rel=1e-12)


# ----------------------------------------------------------------------------------------------
# the LU on stages in the C backend c-blocks
# ----------------------------------------------------------------------------------------------


def _zero_block_solve(stages: int, threshold: float) -> tuple[Computation, list[tc.Expression]]:
    """``A \\ b`` for a matrix of three variables per stage whose second diagonal block is zero
    (as the equilibrium solver's ``W``: its rows need the matching), with chains between the
    stages; returns the computation and its parameters."""
    p = [tc.variable(f"p{i}", stages) for i in range(6)]
    q = [tc.variable(f"q{i}", stages - 1) for i in range(3)]
    b = tc.variable("b", 3 * stages)
    zero = tc.zeros(stages, stages)
    A = tc.vstack(
        [
            tc.hstack([tc.diag(p[0]) + tc.diag(q[0], 1), tc.diag(p[1]), zero]),
            tc.hstack([tc.diag(p[2]) + tc.diag(q[1], -1), zero, tc.diag(p[3])]),
            tc.hstack([zero, tc.diag(p[4]), tc.diag(p[5]) + tc.diag(q[2], 1)]),
        ]
    )
    code = Computation()
    for parameter in [*p, *q, b]:
        code.declare_set(parameter)
    code.declare_get([tc.solve(tc.lu(A, threshold), b), A], "get")
    return code, [*p, *q, b]


@pytest.mark.parametrize("threshold", [0.0, 1e-8])
def test_c_blocks_solves_with_the_stage_lu(tmp_path, threshold: float) -> None:
    """On ``c-blocks``, an ``lu`` whose consumers are solves of vectors is factored on stages,
    and its solve matches numpy's."""
    code, parameters = _zero_block_solve(40, threshold)
    blocks = block_sparsities(code.graph(), ldl_ordering="stages")
    assert len(blocks.row_matchings) == 1
    solver = compile_c(code, "StageLU", tmp_path, blocks=True)()
    rng = np.random.default_rng(0)
    for parameter in parameters:
        getattr(solver, f"set_{parameter.name}")(rng.uniform(1, 1.5, parameter.shape[0]))
    b = rng.standard_normal(parameters[-1].shape[0])  # shape: (120,)
    solver.set_b(b)
    x, A = solver.get()
    np.testing.assert_allclose(x, np.linalg.solve(A, b), rtol=1e-10, atol=1e-12)


def _saddle_blocks(stages: int) -> list[AffineBlock]:
    """A matrix of 2 variables per stage with a symmetric pattern, ``[[D, B'], [B, 0]]``: ``D``
    diagonal and ``B`` with a diagonal and a subdiagonal, as the Newton matrix of an optimization
    with a dynamical constraint."""
    n = stages
    return [
        AffineBlock((0, 0), ((1, 1),), (n,)),
        AffineBlock((n, 0), ((1, 1),), (n,)),
        AffineBlock((n + 1, 0), ((1, 1),), (n - 1,)),
        AffineBlock((0, n), ((1, 1),), (n,)),
        AffineBlock((0, n + 1), ((1, 1),), (n - 1,)),
    ]


@pytest.mark.parametrize("threshold", [0.0, 1e-8])
def test_symmetric_pattern_with_a_zero_diagonal_block_is_not_permuted(threshold: float) -> None:
    """With a symmetric pattern, the zeros of the diagonal are pivoted once filled, with no row
    permutation (whose fill was 15 times the operations on an MPC), and the LU is exact though
    the slots of the fill hold stale values."""
    stages = 40
    blocks = _saddle_blocks(stages)
    assert len(row_matching(2 * stages, blocks)) > 1
    runs, permuted, factor = matched_stage_factor(2 * stages, blocks)
    assert permutation(2 * stages, runs).tolist() == list(range(2 * stages))
    error, residual, _ = _run_lu(factor, _random_values(permuted), threshold, stale=1e9)
    assert error < 1e-12
    assert residual < 1e-9


def test_c_blocks_lu_of_a_saddle_matrix(tmp_path) -> None:
    """On ``c-blocks``, the LU of a matrix with a zero diagonal block and a symmetric pattern,
    called twice (the slots then hold the values of the first call)."""
    stages = 40
    p = [tc.variable(f"p{i}", stages) for i in range(3)]
    q = [tc.variable(f"q{i}", stages - 1) for i in range(2)]
    b = tc.variable("b", 2 * stages)
    A = tc.vstack(
        [
            tc.hstack([tc.diag(p[0]), tc.diag(p[1]) + tc.diag(q[0], 1)]),
            tc.hstack([tc.diag(p[2]) + tc.diag(q[1], -1), tc.zeros(stages, stages)]),
        ]
    )
    code = Computation()
    for parameter in [*p, *q, b]:
        code.declare_set(parameter)
    code.declare_get([tc.solve(tc.lu(A), b), A], "get")
    solver = compile_c(code, "SaddleLU", tmp_path, blocks=True)()
    rng = np.random.default_rng(0)
    for _ in range(2):
        for parameter in [*p, *q]:
            value = rng.uniform(1, 1.5, parameter.shape[0])
            getattr(solver, f"set_{parameter.name}")(
                0.5 * value if parameter.name.startswith("q") else value
            )
        value = rng.standard_normal(2 * stages)  # shape: (80,)
        solver.set_b(value)
        x, matrix = solver.get()
        np.testing.assert_allclose(x, np.linalg.solve(matrix, value), rtol=1e-9, atol=1e-11)


def test_c_blocks_stage_lu_does_not_grow_with_the_size() -> None:
    """The C source of the stage LU and its solve is the same at two sizes, but for the numbers
    (the copies into the slots are loops, the ``L`` and ``U`` keys alternating along a line)."""
    sources = []
    for stages in (60, 180):
        code, _ = _zero_block_solve(stages, 1e-8)
        source = generate_c_blocks(code).source
        sources.append(re.sub(r"\d+", "0", source))
    assert sources[0] == sources[1]


def test_slot_statements_find_interleaved_runs() -> None:
    """Slots alternating between two regions along a line are copied by two loops; a run of\n    two is written as two statements."""
    places = [100 + k // 2 if k % 2 == 0 else 500 + k // 2 for k in range(40)]
    storage = list(range(7, 47))
    statements = _slot_statements(places, storage, True)
    assert statements == [
        "  for (i=0; i<20; i++) m[100+i] = m[7+i*2];",
        "  for (i=0; i<20; i++) m[500+i] = m[8+i*2];",
    ]
    assert _slot_statements([3, 4, 5, 9, 10], None, True) == [
        "  for (i=0; i<3; i++) m[3+i] = 0;",
        "  m[9] = 0;",
        "  m[10] = 0;",
    ]


def test_lu_of_a_folded_matrix() -> None:
    """``P W`` of ``mpcmhe_dcmotor`` at T = 10 and L = 20 is folded; the fold keeps its pattern
    (it lost entries where a line's piece started at the middle row of a reversed run, which is
    its own reflection) and the LU is exact."""
    n, literal = _DCMOTOR_SMALL
    blocks = [AffineBlock(start, steps, counts) for start, steps, counts in literal]
    permuted = permuted_blocks(blocks, row_matching(n, blocks))
    factor = stage_factor(n, permuted)
    fold = factor.fold
    assert fold is not None
    folded = {(fold.row(r), fold.row(c)) for r, c in _entries(permuted)}
    assert _entries(fold.blocks(permuted)) == folded
    error, residual, _ = _run_lu(factor, _random_values(permuted), 1e-8)
    assert error < 1e-12
    assert residual < 1e-11


def test_stage_and_scalar_lu_thresholds_are_separate() -> None:
    """The equilibrium solver's default: guard on the scalar LU, off on the stage LU."""
    from pytenscalc.symbolic.linalg import lu_thresholds

    a = tc.variable("a", (3, 3))
    options = tc.EquilibriumOptions()
    factor = tc.lu(a, options.lu_pivot_threshold, options.stage_lu_pivot_threshold)
    assert lu_thresholds(factor) == (1e-8, 0.0)
    assert lu_thresholds(tc.lu(a, 1e-6)) == (1e-6, 1e-6)  # one value for both
    assert lu_thresholds(tc.lu(a)) == (0.0, 0.0)
    assert tc.lu(a, 1e-6).same_as(tc.lu(a, 1e-6, 1e-6))
    with pytest.raises(ValueError):
        tc.lu(a, 0.0, -1.0)


def _dynamics_blocks(stages: int) -> list[AffineBlock]:
    """The Newton matrix of an MPC with 3 states and 1 input, with no multiples: the states ``x``
    and inputs ``u``, with a diagonal Hessian, then the multipliers of ``x[t] == A x[t-1] + B
    u[t]``, with zeros on their diagonal. One input fills the entries of 3 multipliers."""
    x, u, nu = 0, 3 * stages, 4 * stages
    lower = [
        AffineBlock((nu, x), ((1, 1),), (3 * stages,)),
        *(
            AffineBlock((nu + 3 + i, x + j), ((3, 3),), (stages - 1,))
            for i in range(3)
            for j in range(3)
        ),
        *(AffineBlock((nu + i, u), ((3, 1),), (stages,)) for i in range(3)),
    ]
    upper = [
        AffineBlock(
            (block.start[1], block.start[0]),
            tuple((column, row) for row, column in block.steps),
            block.counts,
        )
        for block in lower
    ]
    return [AffineBlock((0, 0), ((1, 1),), (4 * stages,)), *lower, *upper]


def test_vanishing_pivot_of_a_filled_block_of_low_rank() -> None:
    """A zero diagonal entry that is filled can still have a pivot that vanishes for every value:
    the elimination of an LDL avoids it, by postponing the row, and ``vanishing_pivot`` finds it
    in the eliminations that do not."""
    stages = 30
    n, blocks = 7 * stages, _dynamics_blocks(stages)
    values = _random_values(blocks)
    for i, j in list(values):
        values[i, j] = values[max(i, j), min(i, j)]
    plain = [
        stage_ldl.eliminate_by_stages(stage_ldl.find_stages(stage_ldl.Rows(n, blocks)), *o)
        for o in stage_ldl.OPTIONS
    ]
    for factor in plain:
        try:
            _, residual, _ = _run_lu(factor, values, stale=1e9)
        except ZeroDivisionError:  # the pivot is exactly zero
            residual = np.inf
        assert (stage_ldl.vanishing_pivot(factor) is None) == (residual < 1e-6)
    assert any(stage_ldl.vanishing_pivot(factor) is not None for factor in plain)
    factor = stage_factor(n, blocks, ldl=True)
    assert stage_ldl.vanishing_pivot(factor) is None
    error, residual, _ = _run_lu(factor, values, stale=1e9)
    assert error < 1e-12
    assert residual < 1e-9


class _Captured(Exception):
    """Raised instead of generating the code, carrying the blocks of the Newton matrix."""


def _newton_blocks(monkeypatch: pytest.MonkeyPatch, build) -> tuple[int, list[AffineBlock]]:
    """The size and the blocks of the Newton matrix whose LU ``build`` generates on ``c-blocks``."""

    def capture(n: int, blocks: list[AffineBlock]) -> None:
        raise _Captured(n, blocks)

    monkeypatch.setattr(stage_lu, "matched_stage_factor", capture)
    with pytest.raises(_Captured) as raised:
        build()
    return raised.value.args


def test_the_lu_of_an_mpc_keeps_the_symmetric_order(monkeypatch, tmp_path) -> None:
    """The row permutation would multiply the operations of the LU of an MPC's Newton matrix, so
    the order is the LDL's."""
    states, inputs, horizon = 4, 2, 30
    A = tc.variable("A", states, states)
    B = tc.variable("B", states, inputs)
    x0 = tc.variable("x0", states, 1)
    x = tc.variable("x", states, horizon)
    u = tc.variable("u", inputs, horizon)
    previous = tc.hstack([x0, x[:, :-1]])
    n, blocks = _newton_blocks(
        monkeypatch,
        lambda: tc.optimize(
            tc.sum_squares(x) + tc.sum_squares(u),
            [x, u],
            [x == A @ previous + B @ u, u >= -1, u <= 1],
            parameters=[A, B, x0],
            outputs={"x": x},
            options=tc.OptimizeOptions(
                verbose_level=0,
                factorization="lu",
                regularization="none",
                check_inertia=False,
            ),
            backend="c-blocks",
            classname="LUOfMPC",
            folder=tmp_path,
        ),
    )
    runs, _, factor = matched_stage_factor(n, blocks)
    assert permutation(n, runs).tolist() == list(range(n))
    assert stage_ldl.factor_operations(factor) == 6208


def _game_blocks(monkeypatch, folder, rows: int, columns: int) -> tuple[int, list[AffineBlock]]:
    """The size and the blocks of the Newton matrix of a zero-sum matrix game."""
    A = tc.variable("A", rows, columns)
    u = tc.variable("u", rows)
    d = tc.variable("d", columns)
    J = u @ A @ d
    return _newton_blocks(
        monkeypatch,
        lambda: tc.equilibrium(
            J,
            -J,
            [u],
            [d],
            constraints1=[tc.sum(u) == 1, u >= 0],
            constraints2=[tc.sum(d) == 1, d >= 0],
            parameters=[A],
            outputs={"u": u},
            options=tc.EquilibriumOptions(verbose_level=0),
            backend="c-blocks",
            classname="LUOfGame",
            folder=folder,
        ),
    )


def test_the_lu_of_a_small_game_is_left_to_the_scalar_lu(monkeypatch, tmp_path) -> None:
    """The diagonal of a matrix game's Newton matrix tends to zero near the solution, so the
    symmetric order, which pivots on it, does not replace the matched one, even when that one has
    no stages."""
    n, blocks = _game_blocks(monkeypatch, tmp_path, 5, 3)
    with pytest.raises(NoStages):
        matched_stage_factor(n, blocks)


@pytest.mark.parametrize("rows", [40, 50, 60, 70])
def test_the_stages_of_a_large_game_end_with_its_chains(monkeypatch, tmp_path, rows: int) -> None:
    """The rows of a chain that ends before the others, coupled only to rows of its own stage and
    of the border, are eliminated once: its last stage was repeated past the chain's end, and the
    build failed."""
    n, blocks = _game_blocks(monkeypatch, tmp_path, rows, 20)
    factor = stage_ldl.stage_factor(n, blocks, ldl=True)
    pivots = [pivot for pivot, _ in stage_ldl.factor_pivots(factor)]
    assert sorted(pivots) == list(range(n))
