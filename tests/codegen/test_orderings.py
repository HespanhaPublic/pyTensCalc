"""The grouped minimum-degree ordering of the LDL factorization
(:mod:`pytenscalc.codegen.core.orderings`, the solvers' option ``c_ldl_ordering``)."""

from __future__ import annotations

import shutil
import tracemalloc

import numpy as np
import pytest

import pytenscalc as tc
from pytenscalc.codegen.core import factorizations
from pytenscalc.codegen.core.orderings import grouped_ordering, pattern_blocks, row_groups
from pytenscalc.codegen.core.scalarization import InstructionTable, _sparsity

needs_cc = pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")


def _chains(stages: int) -> list[dict[int, int]]:
    """A block-banded pattern laid out by variable, as a solver's Newton matrix: the states
    ``a`` and ``b`` and the multiplier ``c`` of each stage, stored ``a`` first, then ``b``, then
    ``c``; ``a`` and ``b`` couple to the next stage, each stage's three rows to each other."""
    a = list(range(stages))
    b = list(range(stages, 2 * stages))
    c = list(range(2 * stages, 3 * stages))
    rows: list[dict[int, int]] = [{i: 0} for i in range(3 * stages)]

    def couple(i: int, j: int) -> None:
        rows[i][j] = 0
        rows[j][i] = 0

    for t in range(stages):
        couple(a[t], b[t])
        couple(a[t], c[t])
        couple(b[t], c[t])
        if t + 1 < stages:
            couple(a[t], a[t + 1])
            couple(b[t], c[t + 1])
    return rows


def _factor(rows: list[dict[int, int]], method: str) -> factorizations.FactorSparsity:
    """The pattern of the LDL factor with the ordering ``method``."""
    n = len(rows)
    indices = [i * n + j for i, row in enumerate(rows) for j in row if j <= i]
    matrix = _sparsity((n, n), indices, list(range(len(indices))))
    return factorizations.factorize_pattern("ldl", matrix, InstructionTable(), method)


def test_groups_are_the_variables_runs() -> None:
    """Each variable gives one long group (its first or last stage may be a group of its own),
    in order, with stride 1."""
    groups = row_groups(_chains(20))
    long = [g for g in groups if len(g) > 2]
    assert len(long) == 3 and all(len(g) >= 19 for g in long)
    assert all(np.all(np.diff(g) == 1) for g in long)
    assert {g[0] // 20 for g in long} == {0, 1, 2}  # one per variable


def test_grouped_ordering_is_a_permutation() -> None:
    rows = _chains(30)
    p = grouped_ordering(rows)
    assert sorted(p.tolist()) == list(range(len(rows)))


def test_factor_blocks_do_not_grow_with_the_size() -> None:
    """With the grouped ordering, the factor has the same number of affine blocks at 4 times the
    size, and about the fill of minimum degree; minimum degree's blocks grow."""
    counts = {}
    for stages in (25, 100):
        rows = _chains(stages)
        grouped = _factor(rows, "grouped")
        minimum = _factor(rows, "minimum_degree")
        assert grouped.nnz <= 1.2 * minimum.nnz
        counts[stages] = len(pattern_blocks(grouped.subscripts()))
    assert counts[25] == counts[100]


def test_unknown_ordering_is_an_error() -> None:
    with pytest.raises(ValueError):
        tc.OptimizeOptions(c_ldl_ordering="nested_dissection")
    with pytest.raises(ValueError):
        factorizations._symmetric_ordering([{0: 0}], "nested_dissection")


@needs_cc
@pytest.mark.parametrize("backend", ["c", "c-blocks"])
def test_solvers_agree_with_either_ordering(backend: str, tmp_path) -> None:
    """A smoothing problem with bounds (a banded Newton matrix) gives the same solution with the
    grouped ordering and on stages (on ``c``, which has no stage path, the scalar LDL with
    minimum degree) as with minimum degree."""
    T = 40
    y = tc.variable("y", T)
    x = tc.variable("x", T)
    rng = np.random.default_rng(1)
    y0 = np.cumsum(rng.standard_normal(T)) / 4
    cost = tc.sum_squares(x - y) + 10 * tc.sum_squares(x[1:] - x[:-1])
    solutions = {}
    for ordering in ("minimum_degree", "grouped", "stages"):
        options = tc.OptimizeOptions(verbose_level=0, c_ldl_ordering=ordering)
        solver_class = tc.optimize(
            objective=cost,
            variables=[x],
            constraints=[x >= -1, x <= 1],
            parameters=[y],
            outputs={"x": x},
            options=options,
            backend=backend,
            classname=f"smooth_{ordering}",
            folder=tmp_path / ordering,
        )
        solver = solver_class()
        solver.set_y(y0)
        solver.set_x(np.zeros(T))
        result = solver.solve(max_iter=100)
        assert result.success
        solutions[ordering] = solver.get_outputs()["x"]
    np.testing.assert_allclose(solutions["grouped"], solutions["minimum_degree"], atol=1e-6)
    np.testing.assert_allclose(solutions["stages"], solutions["minimum_degree"], atol=1e-6)


def _rank_one_fill() -> list[dict[int, int]]:
    """Rows 0 (``c``, a nonzero diagonal), 1 (``a``) and 2 (``b``), both with a zero diagonal and
    linked to ``c``, and 3 (``e``, a nonzero diagonal) linked to ``b``. Eliminating ``c`` fills
    the block of ``a`` and ``b`` with a rank-1 matrix: after ``a``, the pivot of ``b`` is 0 for
    every value, until ``e`` is eliminated. The values are instruction ids, one per symmetric
    pair."""
    rows: list[dict[int, int]] = [{0: 0}, {}, {}, {3: 1}]
    for k, (i, j) in enumerate([(0, 1), (0, 2), (2, 3)]):
        rows[i][j] = rows[j][i] = 2 + k
    return rows


def _pivots(matrix: np.ndarray, order: np.ndarray) -> np.ndarray:
    """The pivots of the LDL with no pivoting of ``matrix[order][:, order]``."""
    a = matrix[np.ix_(order, order)].copy()  # shape: same as matrix.shape
    pivots = []
    for k in range(len(a)):
        pivots.append(a[k, k])
        if a[k, k] != 0:
            a[k + 1 :, k + 1 :] -= np.outer(a[k + 1 :, k], a[k, k + 1 :]) / a[k, k]
    return np.array(pivots)


def test_vanishing_pivot_is_postponed() -> None:
    from pytenscalc.codegen.core.orderings import postpone_vanishing_pivots

    rows = _rank_one_fill()
    typical = factorizations._typical_values(rows)
    order = np.array([0, 1, 2, 3])
    assert abs(_pivots(typical.toarray(), order)[2]) < 1e-12
    changed, moved = postpone_vanishing_pivots(typical, order)
    assert moved == 1
    assert changed.tolist() == [0, 1, 3, 2]
    assert np.abs(_pivots(typical.toarray(), changed)).min() > 0.1
    # an order with no vanishing pivot comes back unchanged
    same, moved = postpone_vanishing_pivots(typical, changed)
    assert moved == 0 and same is changed


def test_vanishing_pivot_warns() -> None:
    from pytenscalc.codegen.core.orderings import VanishingPivotWarning

    with pytest.warns(VanishingPivotWarning, match="1 pivot"):
        order = factorizations._without_vanishing_pivots(_rank_one_fill(), np.arange(4))
    assert order.tolist() == [0, 1, 3, 2]


def test_orderings_store_no_dense_matrix() -> None:
    """The orderings of an LDL and an LU take memory proportional to the nonzeros: far less than
    one dense matrix (200 MB here; several of them took over 5 GB for a matrix of size 17000)."""
    n = 5000
    rows = [{j: 3 * i + j - i + 1 for j in range(max(i - 1, 0), min(i + 2, n))} for i in range(n)]
    for ordering in (factorizations._symmetric_ordering, factorizations._lu_ordering):
        tracemalloc.start()
        ordering(rows)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert peak < 20e6
