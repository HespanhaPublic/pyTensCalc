"""The grouped minimum-degree ordering for the LDL factorization (part of
the patterned sparsification of ``c-blocks``, described in the developer notes).

Minimum degree breaks the factor of a block-structured matrix into blocks whose number grows with
the size. The grouped ordering keeps them regular:

- the rows are cut into groups of "like" rows: rows that touch the same affine blocks of the
  pattern of ``A + A'`` (:func:`pattern_blocks`, the split of ``benchmarks/census_patterns.py``,
  which tries several directions), cut into runs of constant stride (:func:`row_groups`);
- the groups are eliminated greedily, the candidate with the least fill per row first (exact fill,
  simulated on the elimination graph), ties to the fewest nonzeros of the factor per row, then to
  the natural order. The candidates are each remaining group whole, in natural or reversed order,
  and the remaining long groups (at least half as long as the longest) together, interleaved stage
  by stage (:func:`grouped_ordering`).

Each group's rows keep an affine order, so the factor's blocks do not depend on the sizes (on the
benchmarks: 13 to 32 blocks at every size, against hundreds with minimum degree, for 1.04 to 1.08
times its fill). The ordering works on entries: its cost grows about linearly with the size (the
first milestone of step 5).
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from typing import Any

import numpy as np

# a sparse matrix of instruction ids: one dict (column -> instruction) per row
Rows = list[dict[int, int]]
# the orderings of the LDL factorization (the option ``ldl_ordering`` of the solvers)
LDL_ORDERINGS = ("minimum_degree", "grouped", "stages")


def symmetric_pattern(rows: Rows) -> list[set[int]]:
    """Adjacency of the pattern of ``A + A'``, without the diagonal.

    Args:
        rows (Rows): the matrix.

    Returns:
        list[set[int]]: the neighbours of each row.
    """
    adjacency: list[set[int]] = [set() for _ in rows]
    for i, row in enumerate(rows):
        for j in row:
            if j != i:
                adjacency[i].add(j)
                adjacency[j].add(i)
    return adjacency


def _runs(rows: list[int]) -> list[list[int]]:
    """Sorted rows cut into runs of constant stride (greedy, left to right)."""
    runs: list[list[int]] = []
    for row in rows:
        if runs and (len(runs[-1]) == 1 or row - runs[-1][-1] == runs[-1][-1] - runs[-1][-2]):
            runs[-1].append(row)
        else:
            runs.append([row])
    return runs


def _directions(subscripts: np.ndarray) -> list[tuple[int, ...]]:
    """The steps along which runs are looked for: the unit step of each axis, the two most
    frequent longer steps along each axis (strides), and the diagonals and anti-diagonals of each
    pair of axes, the preferred ones first (the last axis first).

    Args:
        subscripts (np.ndarray): subscripts of the nonzeros; shape: (ndim, nnz).

    Returns:
        list[tuple[int, ...]]: the steps.
    """
    ndim = subscripts.shape[0]
    directions = []
    for axis in reversed(range(ndim)):
        unit = [0] * ndim
        unit[axis] = 1
        directions.append(tuple(unit))
    for axis in reversed(range(ndim)):
        others = [a for a in range(ndim) if a != axis]
        order = np.lexsort([subscripts[axis]] + [subscripts[a] for a in others])
        line = subscripts[others][:, order]
        same_line = np.all(line[:, 1:] == line[:, :-1], axis=0)
        gaps = np.diff(subscripts[axis][order])[same_line]
        values, counts = np.unique(gaps[gaps > 1], return_counts=True)
        for gap in values[np.argsort(-counts)][:2]:
            step = [0] * ndim
            step[axis] = int(gap)
            directions.append(tuple(step))
    for a in range(ndim):
        for b in range(a + 1, ndim):
            for sign in (1, -1):
                step = [0] * ndim
                step[a] = 1
                step[b] = sign
                directions.append(tuple(step))
    return directions


def _line_runs(subscripts: np.ndarray, step: tuple[int, ...]) -> list[np.ndarray]:
    """The maximal runs of nonzeros along a step (``p, p + step, p + 2 step, ...``), of at least
    2 entries.

    Args:
        subscripts (np.ndarray): subscripts of the nonzeros; shape: (ndim, nnz).
        step (tuple[int, ...]): the step.

    Returns:
        list[np.ndarray]: the positions of each run, in order along the step.
    """
    axis = next(a for a, v in enumerate(step) if v)
    t = subscripts[axis] // step[axis]  # coordinate along the step; shape: (nnz,)
    line = subscripts - np.outer(step, t)  # the same for the entries of one line
    order = np.lexsort([t, *line[::-1]])
    sorted_line = line[:, order]
    same = np.all(sorted_line[:, 1:] == sorted_line[:, :-1], axis=0)
    follows = same & (np.diff(t[order]) == 1)  # entry i + 1 continues the run of entry i
    runs = np.split(order, np.flatnonzero(~follows) + 1)
    return [run for run in runs if len(run) >= 2]


def pattern_blocks(subscripts: np.ndarray) -> list[np.ndarray]:
    """The greedy split of a pattern into affine blocks (``census_patterns.split`` of the
    benchmarks): runs along the steps of :func:`_directions`, the longest first, a run that meets
    nonzeros already taken cut into its free pieces; then runs of blocks with equal steps and
    counts whose starts advance by a constant step merged into blocks of one more coordinate,
    repeatedly.

    Args:
        subscripts (np.ndarray): subscripts of the nonzeros; shape: (ndim, nnz).

    Returns:
        list[np.ndarray]: the positions of the nonzeros of each block.
    """
    nnz = subscripts.shape[1]
    queue: list[tuple[int, int, int, tuple[int, ...], np.ndarray]] = []
    for rank, step in enumerate(_directions(subscripts)):
        for run in _line_runs(subscripts, step):
            queue.append((-len(run), rank, int(run[0]), step, run))
    heapq.heapify(queue)
    taken = np.zeros(nnz, dtype=bool)  # shape: (nnz,)
    # (positions, start, steps, counts)
    items: list[tuple[np.ndarray, tuple[int, ...], tuple[Any, ...], tuple[int, ...]]] = []
    while queue:
        _, rank, _, step, run = heapq.heappop(queue)
        free = ~taken[run]
        if free.all():
            taken[run] = True
            items.append((run, tuple(subscripts[:, run[0]].tolist()), (step,), (len(run),)))
            continue
        edges = np.flatnonzero(np.diff(np.concatenate([[0], free.astype(np.int8), [0]])))
        for lo, hi in zip(edges[0::2], edges[1::2]):
            if hi - lo >= 2:
                piece = run[lo:hi]
                heapq.heappush(queue, (-len(piece), rank, int(piece[0]), step, piece))
    for p in np.flatnonzero(~taken):
        items.append((np.array([p]), tuple(subscripts[:, p].tolist()), (), ()))
    while True:
        by_shape: dict[Any, list[Any]] = defaultdict(list)
        for item in items:
            by_shape[(item[2], item[3])].append(item)
        merged = []
        for group in by_shape.values():
            group.sort(key=lambda item: item[1])
            i = 0
            while i < len(group):
                first = group[i]
                j = i + 1
                if j < len(group):
                    step = tuple(b - a for a, b in zip(first[1], group[j][1]))
                    j += 1
                    while j < len(group) and (
                        tuple(b - a for a, b in zip(group[j - 1][1], group[j][1])) == step
                    ):
                        j += 1
                    positions = np.concatenate([item[0] for item in group[i:j]])
                    merged.append((positions, first[1], first[2] + (step,), first[3] + (j - i,)))
                else:
                    merged.append(first)
                i = j
        if len(merged) == len(items):
            return [item[0] for item in merged]
        items = merged


def row_groups(rows: Rows) -> list[list[int]]:
    """Groups of "like" rows: rows that touch the same affine blocks of the pattern of
    ``A + A'``, cut into runs of constant stride.

    Args:
        rows (Rows): the matrix.

    Returns:
        list[list[int]]: the groups, each sorted.
    """
    n = len(rows)
    adjacency = symmetric_pattern(rows)
    subscripts = np.array(
        [(i, j) for i in range(n) for j in sorted(adjacency[i] | {i})], dtype=np.int64
    ).T  # shape: (2, nnz)
    signature: list[set[int]] = [set() for _ in range(n)]
    for b, positions in enumerate(pattern_blocks(subscripts)):
        for row in np.unique(subscripts[0, positions]).tolist():
            signature[row].add(b)
    classes: dict[Any, list[int]] = defaultdict(list)
    for row in range(n):
        classes[frozenset(signature[row])].append(row)
    return [run for members in classes.values() for run in _runs(members)]


class _EliminationGraph:
    """The elimination graph of a symmetric pattern: eliminating a vertex joins its remaining
    neighbours into a clique.

    Attributes:
        adjacency (list[set[int]]): neighbours of each remaining vertex.
    """

    adjacency: list[set[int]]

    def __init__(self, adjacency: list[set[int]]) -> None:
        self.adjacency = [set(a) for a in adjacency]

    def eliminate(
        self, order: list[int], commit: bool, limit: float | None = None
    ) -> tuple[int, int, set[int]] | None:
        """Eliminate vertices in order (on a copy unless ``commit``).

        Args:
            order (list[int]): the vertices.
            commit (bool): change the graph (else simulate on a copy).
            limit (float | None): for a simulation, stop and return None as soon as the fill
                exceeds it (the fill only grows); None never stops.

        Returns:
            tuple[int, int, set[int]] | None: the fill (new edges), the nonzeros of the factor's
            columns (below the diagonal) and the vertices whose neighbours changed; None if the
            fill exceeded ``limit``.
        """
        local: dict[int, set[int]] = {}

        def neighbours(v: int) -> set[int]:
            if commit:
                return self.adjacency[v]
            if v not in local:
                local[v] = set(self.adjacency[v])
            return local[v]

        fill = 0  # counted from both ends of each new edge
        column_counts = 0
        touched: set[int] = set()
        for v in order:
            others = neighbours(v)
            column_counts += len(others)
            for u in others:
                mine = neighbours(u)
                mine.discard(v)
                before = len(mine)
                mine |= others
                mine.discard(u)
                fill += len(mine) - before
            touched |= others
            others.clear()
            if limit is not None and fill > 2 * limit:
                return None
        return fill // 2, column_counts, touched


def _interleave(groups: list[list[int]]) -> list[int]:
    """The rows of several groups, stage by stage: the first row of each group, then the second
    of each, and so on (an affine permutation of each group)."""
    keyed = sorted((k, g, row) for g, group in enumerate(groups) for k, row in enumerate(group))
    return [row for _, _, row in keyed]


Score = tuple[float, float, bool]


def grouped_ordering(rows: Rows) -> np.ndarray:
    """The grouped minimum degree (see the module's docstring).

    Once the uncoupled groups are gone, the rest of a block-banded matrix (the MPC's states and
    multipliers over time) is a set of coupled chains, and eliminating any one of them whole
    fills densely: hence the candidate of the long groups interleaved. A group's simulation is
    redone only when the last elimination touched its rows or their neighbours, and it stops as
    soon as its fill per row exceeds that of the best candidate so far (the long groups first,
    then the groups by size): the fill only grows, so that group cannot be chosen. This prunes the
    chains eliminated whole, whose fill grows with the square of their length.

    Args:
        rows (Rows): the matrix (its pattern; symmetric or not, ``A + A'`` is ordered).

    Returns:
        np.ndarray: ``p``, so that ``A[p][:, p]`` is factored; shape: (n,).
    """
    groups = row_groups(rows)
    graph = _EliminationGraph(symmetric_pattern(rows))
    group_of = np.empty(len(rows), dtype=np.int64)  # shape: (n,)
    for g, group in enumerate(groups):
        group_of[group] = g

    def best_of(members: list[list[int]], bound: float) -> tuple[Score, list[int]] | None:
        """The better direction; None if both have more fill per row than ``bound``."""
        options = []
        for reverse in (False, True):
            sequence = _interleave([m[::-1] if reverse else m for m in members])
            size = len(sequence)
            result = graph.eliminate(sequence, commit=False, limit=bound * size)
            if result is None:
                continue
            fill, counts, _ = result
            options.append(((fill / size, counts / size, reverse), sequence))
        return min(options, key=lambda option: option[0]) if options else None

    remaining = set(range(len(groups)))
    # exact scores, and lower bounds of the fill per row (valid until the group is touched)
    scores: dict[int, tuple[Score, list[int]]] = {}
    bounds: dict[int, float] = {}
    order: list[int] = []
    while remaining:
        longest = max(len(groups[g]) for g in remaining)
        long = sorted(g for g in remaining if 2 * len(groups[g]) >= longest)
        long_option = None
        bound = min((scores[g][0][0] for g in remaining if g in scores), default=np.inf)
        if len(long) > 1:
            long_option = best_of([groups[g] for g in long], bound)
            if long_option is not None:
                bound = min(bound, long_option[0][0])
        # the smallest groups first, so that the bound prunes the chains eliminated whole
        for g in sorted(remaining - scores.keys(), key=lambda g: (len(groups[g]), g)):
            if bounds.get(g, -np.inf) >= bound:
                continue  # more fill per row than the bound: cannot be chosen
            option = best_of([groups[g]], bound)
            if option is None:
                bounds[g] = bound
            else:
                scores[g] = option
                bounds.pop(g, None)
                bound = min(bound, option[0][0])
        candidates = [(scores[g][0], [g], scores[g][1]) for g in sorted(remaining) if g in scores]
        if long_option is not None:
            candidates.append((long_option[0], long, long_option[1]))
        _, chosen, sequence = min(candidates, key=lambda candidate: candidate[0])
        _, _, touched = graph.eliminate(sequence, commit=True)
        order += sequence
        remaining.difference_update(chosen)
        affected = set(touched)
        for v in touched:
            affected |= graph.adjacency[v]
        for v in affected:
            g = int(group_of[v])
            scores.pop(g, None)
            bounds.pop(g, None)
    return np.asarray(order, dtype=np.int64)
