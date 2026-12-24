"""Row matching for the LU factorization on stages.

The equilibrium solver factors its Newton matrix ``W`` with LU. ``W``'s rows and columns come in
different orders: many of its diagonal entries are structurally zero (502 of 1,082 on
``mpcmhe_dcmotor_60_40``), so an elimination in a symmetric order computed by
:mod:`~pytenscalc.codegen.core.stage_ldl` on the pattern of ``W + W'`` meets zero pivots
(on the MPC-MHE benchmarks). A row permutation ``P`` that puts a structural
nonzero on every diagonal entry of ``P W`` fixes that; this module computes one that keeps the
blocks of ``W``, so that ``P W`` still has stages.

Method (:func:`row_matching`):

1. Lines. ``W``'s blocks become lines (:func:`~pytenscalc.codegen.core.stage_ldl.block_lines`),
   with the lines of step ``(1, 1)`` and the single entries merged by their offset ``c - r``.
2. Greedy. The lines on the diagonal first, then the others from the longest, each entry of a
   line pairs its row with its column when both are free.
3. Augmenting paths. For the first row of each run of consecutive free rows, a breadth-first
   search finds an augmenting path; the next rows of the run take the same path shifted by one
   row and one column per row, when it is valid, else a search of their own. So a run of free
   rows moves whole, and the matching stays a few runs.
4. Runs. The matching is written as runs ``(column, row, row_step, count)``: column
   ``column + k`` takes row ``row + k row_step`` of ``W``.

The matching works on entries (time linear in the nonzeros, with searches only at the ends of
runs); its result, the runs, does not grow with the size on the benchmarks (9 runs on
``mpcmhe_dcmotor_60_40`` and ``_300_200``). :func:`permuted_blocks` gives the blocks of ``P W``.

A matrix whose pattern is symmetric, as an optimization's Newton matrix, may not need the
permutation even with zeros on its diagonal: an elimination in a symmetric order with no pivot that
vanishes (:func:`~pytenscalc.codegen.core.stage_ldl.vanishing_pivot`), as the LDL's, keeps the fill
of the LDL, which the permutation can multiply. But its pivots are the diagonal entries themselves,
which may tend to zero (those of a matrix game do, near its solution) where the matched ones do not:
:func:`matched_stage_factor` takes it only when ``P W`` has stages too, and costs more.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from ...symbolic.affine import AffineBlock
from .stage_ldl import (
    Line,
    NoStages,
    Operation,
    Program,
    SlotKey,
    Slots,
    StageFactor,
    _left_looking_items,
    _LeftLooking,
    _program,
    block_lines,
    factor_operations,
    pivot_items,
    stage_factor,
)


@dataclass(frozen=True)
class MatchedRun:
    """Rows ``row + k row_step`` of ``W`` placed at rows ``column + k`` of ``P W``,
    ``0 <= k < count``, so that ``W``'s entries ``(row + k row_step, column + k)`` are on the
    diagonal of ``P W``."""

    column: int
    row: int
    row_step: int
    count: int


def matrix_lines(blocks: list[AffineBlock]) -> list[Line]:
    """The lines of a (not symmetric) matrix, with the lines of step ``(1, 1)`` and the single
    entries merged by their offset ``c - r`` into maximal lines."""
    by_offset: dict[int, set[int]] = {}  # c - r -> rows
    result = []
    for block in blocks:
        for line in block_lines(block):
            if line.count == 1 or (line.dr == 1 and line.dc == 1):
                rows = by_offset.setdefault(line.c0 - line.r0, set())
                rows.update(range(line.r0, line.r0 + line.count))
            else:
                result.append(line)
    for offset, row_set in by_offset.items():
        rows = sorted(row_set)
        start = previous = rows[0]
        for row in [*rows[1:], None]:
            if row is None or row != previous + 1:
                result.append(Line(start, start + offset, 1, 1, previous - start + 1))
                if row is not None:
                    start = row
            if row is not None:
                previous = row
    return result


def _entries(n: int, lines: list[Line]) -> list[list[int]]:
    """The columns of each row's entries."""
    columns: list[set[int]] = [set() for _ in range(n)]
    for line in lines:
        for k in range(line.count):
            columns[line.r0 + k * line.dr].add(line.c0 + k * line.dc)
    return [sorted(each) for each in columns]


def _greedy(n: int, lines: list[Line]) -> np.ndarray:
    """Rows of the columns (-1 if free) after pairing along the lines: the diagonal ones first,
    then the longest."""
    ordered = sorted(
        lines,
        key=lambda line: (
            line.r0 != line.c0 or line.dr != line.dc,
            -line.count,
            line.r0,
            line.c0,
        ),
    )
    row_free = np.ones(n, dtype=bool)
    row_of = np.full(n, -1, dtype=np.int64)  # by column
    for line in ordered:
        for k in range(line.count):
            r, c = line.r0 + k * line.dr, line.c0 + k * line.dc
            if row_free[r] and row_of[c] < 0:
                row_free[r] = False
                row_of[c] = r
    return row_of


def _free_runs(free: np.ndarray) -> list[tuple[int, int]]:
    """(start, count) of the runs of consecutive True."""
    runs = []
    start = None
    for i, value in enumerate([*free.tolist(), False]):
        if value and start is None:
            start = i
        elif not value and start is not None:
            runs.append((start, i - start))
            start = None
    return runs


def _augment(n: int, columns: list[list[int]], row_of: np.ndarray) -> None:
    """Complete the matching ``row_of`` (by column) with augmenting paths, in place, the path of
    the first free row of a run shifted for the next rows when it is valid."""
    column_of = np.full(n, -1, dtype=np.int64)  # by row
    for c, r in enumerate(row_of.tolist()):
        if r >= 0:
            column_of[r] = c
    entries = {(r, c) for r in range(n) for c in columns[r]}

    def search(start: int) -> list[tuple[int, int]]:
        came_from: dict[int, int] = {}  # column -> row it was reached from
        queue = deque([start])
        while queue:
            r = queue.popleft()
            for c in columns[r]:
                if c in came_from:
                    continue
                came_from[c] = r
                if row_of[c] < 0:
                    path = []
                    while True:
                        r = came_from[c]
                        path.append((r, c))
                        if r == start:
                            return path[::-1]
                        c = int(column_of[r])
                queue.append(int(row_of[c]))
        raise NoStages("the matrix is structurally singular")

    def valid(path: list[tuple[int, int]]) -> bool:
        if not all(0 <= r < n and 0 <= c < n for r, c in path):
            return False
        if column_of[path[0][0]] >= 0 or row_of[path[-1][1]] >= 0:
            return False
        if not all(entry in entries for entry in path):
            return False
        return all(column_of[path[i + 1][0]] == path[i][1] for i in range(len(path) - 1))

    def apply(path: list[tuple[int, int]]) -> None:
        for r, c in path:
            row_of[c] = r
            column_of[r] = c

    for start, count in _free_runs(column_of < 0):
        path = search(start)
        apply(path)
        for t in range(1, count):
            shifted = [(r + t, c + t) for r, c in path]
            apply(shifted if valid(shifted) else search(start + t))


def _runs(row_of: np.ndarray) -> list[MatchedRun]:
    """The matching as runs of consecutive columns whose rows move by a constant step."""
    result = []
    n = len(row_of)
    c = 0
    while c < n:
        start = c
        step = int(row_of[c + 1] - row_of[c]) if c + 1 < n else 1
        if step == 0:
            step = 1
        while c + 1 < n and row_of[c + 1] - row_of[c] == step:
            c += 1
        count = c - start + 1
        result.append(MatchedRun(start, int(row_of[start]), step if count > 1 else 1, count))
        c += 1
    return result


def row_matching(n: int, blocks: list[AffineBlock]) -> list[MatchedRun]:
    """A row permutation of the square matrix with the pattern of ``blocks`` that puts a
    structural nonzero on every diagonal entry, as runs (see the module's docstring).

    Args:
        n (int): the matrix's rows (and columns).
        blocks (list[AffineBlock]): its blocks of two subscripts.

    Returns:
        list[MatchedRun]: the runs, by column; together they take every row once.

    Raises:
        NoStages: if the matrix is structurally singular.
    """
    lines = matrix_lines(blocks)
    row_of = _greedy(n, lines)
    if (row_of < 0).any():
        _augment(n, _entries(n, lines), row_of)
    return _runs(row_of)


def permutation(n: int, runs: list[MatchedRun]) -> np.ndarray:
    """The row of ``W`` at each row of ``P W``: ``(P W)[i] = W[permutation[i]]``."""
    result = np.full(n, -1, dtype=np.int64)
    for run in runs:
        result[run.column : run.column + run.count] = run.row + run.row_step * np.arange(run.count)
    return result


def permuted_rows(
    runs: list[MatchedRun], row: int, step: int, count: int
) -> list[tuple[int, int, int, int]]:
    """The rows ``row + k step`` (``0 <= k < count``) of ``W``, as rows of ``P W``: pieces
    ``(k, first, piece_step, piece_count)``, the rows ``k .. k + piece_count - 1`` placed at
    ``first + j piece_step``, cut where the rows leave a run."""

    def run_of(r: int) -> tuple[MatchedRun, int]:
        for run in runs:
            offset = r - run.row
            if offset % run.row_step == 0 and 0 <= offset // run.row_step < run.count:
                return run, offset // run.row_step
        raise ValueError(f"row {r} in no run")

    result = []
    k = 0
    while k < count:
        run, position = run_of(row + k * step)
        if step == 0:
            stay, moved = count - k, 0
        elif step % run.row_step:
            stay, moved = 1, 0
        else:
            moved = step // run.row_step
            left = run.count - 1 - position if moved > 0 else position
            stay = min(count - k, left // abs(moved) + 1)
        result.append((k, run.column + position, moved if stay > 1 else 0, stay))
        k += stay
    return result


def permuted_blocks(blocks: list[AffineBlock], runs: list[MatchedRun]) -> list[AffineBlock]:
    """The blocks of ``P W`` (one line each), cutting each line of ``W`` where its rows leave a
    run."""
    result = []
    for block in blocks:
        for line in block_lines(block):
            for k, row, step, stay in permuted_rows(runs, line.r0, line.dr, line.count):
                column = line.c0 + k * line.dc
                if stay == 1:
                    result.append(AffineBlock((row, column)))
                else:
                    result.append(AffineBlock((row, column), ((step, line.dc),), (stay,)))
    return result


def symmetric_pattern(n: int, blocks: list[AffineBlock]) -> bool:
    """Whether the matrix with the pattern of ``blocks`` has an entry ``(c, r)`` for each entry
    ``(r, c)``."""
    entries = {(r, c) for r, row in enumerate(_entries(n, matrix_lines(blocks))) for c in row}
    return all((c, r) in entries for r, c in entries)


def matched_stage_factor(
    n: int, blocks: list[AffineBlock]
) -> tuple[list[MatchedRun], list[AffineBlock], StageFactor]:
    """The row permutation ``P`` of an LU on stages and the elimination of ``P W``.

    When ``P`` of :func:`row_matching` is not the identity (``W`` has structural zeros on its
    diagonal) and the pattern of ``W`` is symmetric, the identity replaces it, with the eliminations
    of an LDL, if it takes fewer operations. A matrix whose ``P W`` has no elimination by stages is
    left to the scalar LU, which chooses its pivots from typical values: in the symmetric order, the
    LU of a small matrix game divides by diagonal entries that tend to zero near its solution.

    Args:
        n (int): the matrix's rows (and columns).
        blocks (list[AffineBlock]): the blocks of ``W``.

    Returns:
        tuple[list[MatchedRun], list[AffineBlock], StageFactor]: the runs of ``P``, the blocks of
        ``P W`` and their elimination.

    Raises:
        NoStages: if the matrix is structurally singular or ``P W`` has no elimination by stages.
    """
    runs = row_matching(n, blocks)
    permuted = permuted_blocks(blocks, runs)
    factor = stage_factor(n, permuted)
    identity = [MatchedRun(0, 0, 1, n)]
    if runs != identity and symmetric_pattern(n, blocks):
        try:
            symmetric = stage_factor(n, blocks, ldl=True)
        except NoStages:
            return runs, permuted, factor
        if factor_operations(symmetric) < factor_operations(factor):
            return identity, blocks, symmetric
    return runs, permuted, factor


# ----------------------------------------------------------------------------------------------
# the numeric LU on stages
# ----------------------------------------------------------------------------------------------


def entry_key(slots: Slots, position: dict[int, int], row: int, column: int) -> SlotKey:
    """The slot key of the matrix's entry ``(row, column)`` (in the factor's rows): ``L`` below
    the diagonal in the pivot order (``position``: each row's place in it), ``U`` on and above."""
    if row != column and position[row] > position[column]:
        return slots.key("L", row, column)
    return slots.key("U", row, column)


class _LU(_LeftLooking):
    """The left-looking LU's operations, with the earlier pivots of :class:`_LeftLooking`."""

    position: dict[int, int]  # border row -> its place among the border's pivots
    threshold: float

    def __init__(self, factor: StageFactor, threshold: float) -> None:
        super().__init__(factor.stages)
        self.position = {row: q for q, (row, _) in enumerate(factor.border)}
        self.threshold = threshold

    def oriented(self, slots: Slots, b: int, c: int) -> SlotKey:
        """The key of entry ``(b, c)`` of two border rows."""
        return entry_key(slots, self.position, b, c)

    def operation(self, slots: Slots, pivot: int, column: list[int]) -> Operation:
        """The left-looking LU of one pivot ``j``, as one ``lu_column`` operation: ``U[j, j] =
        A[j, j] - sum L[j, k] U[k, j]`` over the earlier pivots ``k`` whose column holds j (with
        a positive threshold, perturbed as the scalar LU's ``guard_pivot``: at least
        ``threshold`` times the scale of its column, with its sign); ``r = 1/U[j, j]``; for
        each row i of its column, ``L[i, j] = (A[i, j] - sum L[i, k] U[k, j]) r`` and ``U[j, i]
        = A[j, i] - sum L[j, k] U[k, i]`` over the ``k`` whose column also holds i; then, for a
        pivot off the border, the entries of the border's rows updated in place, ``A[b, c] -=
        L[b, j] U[j, c]``.

        The scale of column j, the largest absolute value of its entries in the matrix, is
        gathered from the values the operations read before overwriting them, with no pass of
        its own: off the border, each operation takes the largest of ``scale[j]``, its diagonal
        entry and its column's entries ``A[i, j]`` (the ``absolutes`` of its ``diagonal`` step),
        and raises ``scale[i]`` to ``|A[j, i]|`` (the ``column_scale`` of each ``entry`` step),
        the entries above the diagonal of the later columns. The entries between border rows,
        which earlier pivots update in place, are gathered before the factorization
        (:func:`lu_program`). Only entries of the matrix count: the slots of the fill hold the
        last factorization's values on entry."""
        entry = slots.key
        rows = self.rows
        on_border = pivot in self.border
        found = self.earlier(pivot)
        if on_border:
            found = [(k, c) for k, c in found if k in self.border]
        keys: list[SlotKey] = []

        def index(key: SlotKey) -> int:
            keys.append(key)
            return len(keys) - 1

        def given(i: int) -> bool:
            """Whether entries ``(i, pivot)`` and ``(pivot, i)`` hold values on entry (as
            :meth:`_LeftLooking.operation`'s)."""
            if rows.has_entry(i, pivot):
                return True
            if on_border and i in self.border:
                self.read_pairs.add((i, pivot))
                return True
            return False

        terms = tuple((index(entry("L", pivot, k)), index(entry("U", k, pivot))) for k, _ in found)
        guarded = self.threshold > 0
        scale = index(entry("scale", pivot)) if guarded else None
        given_rows = {i: given(i) for i in column}
        diagonal = index(entry("U", pivot, pivot))
        absolutes: tuple[int, ...] = ()
        if guarded and not on_border:  # the border's entries are gathered before
            absolutes = tuple(
                [diagonal] * given(pivot)
                + [index(entry("L", i, pivot)) for i in column if given_rows[i]]
            )
        steps: list[tuple] = [
            ("diagonal", diagonal, given(pivot), terms, scale, self.threshold, absolutes),
            ("inverse", index(entry("inverse", pivot))),
        ]
        for i in column:
            shared = [k for k, c in found if i in c]
            lower_terms = tuple(
                (index(entry("L", i, k)), index(entry("U", k, pivot))) for k in shared
            )
            upper_terms = tuple(
                (index(entry("L", pivot, k)), index(entry("U", k, i))) for k in shared
            )
            column_scale = None
            if guarded and not on_border and given_rows[i]:
                column_scale = index(entry("scale", i))
            steps.append(
                (
                    "entry",
                    index(entry("L", i, pivot)),
                    index(entry("U", pivot, i)),
                    given_rows[i],
                    lower_terms,
                    upper_terms,
                    column_scale,
                )
            )
        if not on_border:
            border_rows = [i for i in column if i in self.border]
            for b in border_rows:
                for c in border_rows:
                    steps.append(
                        (
                            "border",
                            index(self.oriented(slots, b, c)),
                            index(entry("L", b, pivot)),
                            index(entry("U", pivot, c)),
                        )
                    )
        return ("lu_column", tuple(steps), *keys)


def lu_program(factor: StageFactor, threshold: float = 0.0) -> Program:
    """The numeric LU of a stage factor's matrix (not symmetric, with the factor's symmetric
    pattern), left-looking (:meth:`_LU.operation`), in place.

    On entry, the slot :func:`entry_key` of each pair of rows coupled in the factor's pattern
    holds the matrix's entry (zero where the matrix has none, as the transposed entry of an entry
    without one); the other slots are not read, except the border's, set to zero first. On exit,
    the ``L`` slots hold the unit lower factor, the ``U`` slots the upper one and ``inverse`` the
    inverses of its diagonal.

    Args:
        factor (StageFactor): the order and the pattern (rows in the factor's numbering: those of
            the folded matrix when ``factor.fold`` is set).
        threshold (float): with a positive value, each pivot smaller in absolute value than
            ``threshold`` times the largest absolute value of its column of the matrix is
            replaced by that value, with its sign (the scales computed first, as the scalar LU's
            ``lu_pivot_threshold``).

    Returns:
        Program: the program, on its slots (not yet placed).
    """
    slots = Slots(factor.stages)
    builder = _LU(factor, threshold)
    items, builder = _left_looking_items(
        factor, slots, lambda builder, slots, p, c: builder.operation(slots, p, c), builder
    )
    has_entry = factor.stages.rows.has_entry
    zeros = []
    for b, c in sorted(builder.border_pairs() | builder.read_pairs):
        if not has_entry(b, c):
            zeros += [
                ("zero", builder.oriented(slots, b, c)),
                ("zero", builder.oriented(slots, c, b)),
            ]
    scales = []
    if threshold > 0:
        # the scales start at zero; the operations raise them (_LU.operation), but for the
        # entries between border rows, updated in place before their pivots, gathered here
        scales = _program(
            slots, pivot_items(factor), lambda slots, p, c: [("zero", slots.key("scale", p))]
        )
        border_scales = []
        for c in sorted(builder.border):
            rows = [b for b in sorted(builder.border) if has_entry(b, c)]
            if rows:
                keys = [builder.oriented(slots, b, c) for b in rows]
                border_scales.append(("scale", None, slots.key("scale", c), *keys))
        scales.append(("ops", border_scales))
    return Program(slots, [("ops", zeros), *scales, *items])


def lu_solve_program(factor: StageFactor, slots: Slots, vector: str = "y") -> Program:
    """``A \\ b`` from the LU of a stage factor (in its slots): the slots of namespace
    ``vector`` hold ``b`` by row on entry and the solution on exit. Forward with the unit lower
    factor, left-looking (``z[j] -= sum L[j, k] z[k]``, the border's rows updated in place, as
    the LDL's); backward: ``x[j] = (z[j] - sum U[j, i] x[i]) / U[j, j]`` over the rows i of its
    column."""
    entry = slots.key

    def forward(builder: _LeftLooking, slots: Slots, pivot: int, column: list[int]) -> Operation:
        found = builder.earlier(pivot)
        on_border = pivot in builder.border
        if on_border:
            found = [(k, c) for k, c in found if k in builder.border]
        border_rows = [] if on_border else [i for i in column if i in builder.border]
        keys = [entry(vector, pivot)]
        for k, _ in found:
            keys += [entry("L", pivot, k), entry(vector, k)]
        for b in border_rows:
            keys += [entry(vector, b), entry("L", b, pivot)]
        return ("forward", (len(found), len(border_rows)), *keys)

    def backward(slots: Slots, pivot: int, column: list[int]) -> list[Operation]:
        keys = [entry(vector, pivot), entry("inverse", pivot)]
        for i in column:
            keys += [entry("U", pivot, i), entry(vector, i)]
        return [("lu_backward", len(column), *keys)]

    items, _ = _left_looking_items(factor, slots, forward)
    return Program(slots, items + _program(slots, pivot_items(factor), backward, reverse=True))
