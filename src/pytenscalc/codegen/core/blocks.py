"""Block sparsity: the structural nonzeros of each node as a few disjoint affine blocks (the
patterned sparsification of ``c-blocks``, described in the developer notes).

A :class:`BlockSparsity` is the counterpart of :class:`~pytenscalc.codegen.core.scalarization.Sparsity`:
the same nonzeros, as disjoint :class:`~pytenscalc.symbolic.affine.AffineBlock` objects instead of
a list of indices. :func:`block_sparsities` computes it for every node of a graph from its operands'
blocks, reading only the blocks' descriptors (start, steps, counts), so that its cost depends on the
number of blocks, not on their sizes. No instructions are created: those are step 3's.

**The join.** ``tprod``, ``subsref`` and ``vec2tensor`` are computed by one procedure,
:class:`_Join`: each operand block contributes its coordinates (integer ranges) and the affine forms
of its subscripts in them; shared labels (or the index sets of a ``subsref``, the subscript lists
of a ``vec2tensor``) give equalities between forms; the equalities are solved by eliminating a
coordinate of coefficient ±1, whose range becomes a bound on the others, and bounds on one
coordinate clip its range. The output subscripts are then affine forms in the coordinates left; the
coordinates that do not move them are summed. The result is a block when the output forms are
injective (independent steps).

**Unions.** ``plus``, ``min2`` and ``max2`` take the union of their operands' patterns: blocks equal
to or contained in a larger one are dropped, and a block that partly overlaps another loses the
intersection when both are products of runs along the axes (a box difference). Adjacent blocks
that make one block are merged (the rule of ``cat`` and ``plus``: keep the operands' blocks or merge
them, whichever gives fewer).

**Fallback.** Where no exact rule applies (factorizations and solves, as decided for the first
milestone; irregular index lists; joins with an equality or a bound on several coordinates;
reshapes that cut blocks irregularly), the node's pattern is computed by the scalar rules of
:mod:`~pytenscalc.codegen.core.scalarization` on its operands' listed nonzeros and split greedily into
blocks (:func:`blocks_from_indices`): a cost that grows with the sizes. Each such node is counted in
:attr:`BlockResult.fallbacks`, by kind, so that measurements can say where the cost grows
with the sizes.

**Constants.** A constant is data, scanned for its zeros: its nonzeros, split into blocks, are its
pattern when they form at most :data:`MAX_CONSTANT_BLOCKS` blocks (a mask with a zero diagonal up to
size 9, a band, blocks on the diagonal), or when they are few (at most :data:`MAX_SPARSE_DENSITY` of
its entries, in at most :data:`MAX_SPARSE_BLOCKS` blocks: the coefficients of a sparse linear
program), so that the factorizations see its zeros as structural; otherwise it is one dense block,
so that the number of blocks does not grow with the constant's size. ``scan_constants=True`` always
lists its nonzeros, as ``scalarize``, so that the test can compare the two node by node;
``scan_constants=False`` always takes one dense block.
"""

from __future__ import annotations

import bisect
import heapq
import itertools
import math
import time
import warnings
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ...symbolic.affine import AffineBlock
from ...symbolic.componentwise import function
from ...symbolic.constructors import ConstantZerosWarning, constant_array
from ...symbolic.node import Expression
from .computation import Computation, Graph
from .scalarization import _ALIAS_KINDS, _FACTORIZATION_KINDS, InstructionTable, Sparsity

if TYPE_CHECKING:
    from .stage_ldl import StageFactor
    from .stage_lu import MatchedRun

# an affine form: constant term and the coefficient of each coordinate (by coordinate id)
Form = tuple[int, dict[int, int]]


def form_bounds(form: Form, counts: Mapping[int, int]) -> tuple[int, int]:
    """The smallest and largest values of an affine form ``constant + sum_k v_k i_k`` over
    ``0 <= i_k < counts[k]``.

    Args:
        form (Form): the form.
        counts (Mapping[int, int]): the number of values of each coordinate.

    Returns:
        tuple[int, int]: the bounds.
    """
    constant, coefficients = form
    low = constant + sum(min(0, v * (counts[k] - 1)) for k, v in coefficients.items())
    high = constant + sum(max(0, v * (counts[k] - 1)) for k, v in coefficients.items())
    return low, high


def row_major_strides(shape: Sequence[int]) -> list[int]:
    """The steps of the linear index along each axis of a tensor stored row by row.

    Args:
        shape (Sequence[int]): the shape.

    Returns:
        list[int]: ``prod(shape[a + 1:])`` for each axis ``a``.
    """
    return [math.prod(shape[a + 1 :]) for a in range(len(shape))]


@dataclass(frozen=True)
class BlockSparsity:
    """The structural nonzeros of a tensor as disjoint affine blocks: each nonzero is in exactly
    one block.

    Attributes:
        shape (tuple[int, ...]): shape of the tensor.
        blocks (tuple[AffineBlock, ...]): the blocks, each with ``len(shape)`` subscripts.
    """

    shape: tuple[int, ...]
    blocks: tuple[AffineBlock, ...] = ()

    @property
    def nnz(self) -> int:
        """int: number of structural nonzeros (the blocks are disjoint)."""
        return sum(block.size for block in self.blocks)

    def indices(self) -> np.ndarray:
        """Sorted row-major linear indices of the nonzeros (for tests: the cost grows with the
        sizes).

        Returns:
            np.ndarray: shape: (number of listed entries,), repetitions included if the blocks
            overlap.
        """
        if not self.shape:
            return np.zeros(len(self.blocks), dtype=np.int64)
        parts = [
            np.ravel_multi_index(tuple(block.subscripts()), self.shape) for block in self.blocks
        ]
        return np.sort(np.concatenate(parts + [np.zeros(0, dtype=np.int64)])).astype(np.int64)


@dataclass
class BlockResult:
    """Block sparsity of every node of a graph.

    Attributes:
        graph (Graph): the vectorized graph.
        sparsities (list[BlockSparsity]): the blocks of each node of ``graph``.
        fallbacks (Counter[str]): number of nodes of each kind computed by the scalar rules.
        reasons (Counter[str]): the same, by ``"kind: reason"``.
        fallback_seconds (float): time spent in the fallback.
        orderings (dict[int, tuple[np.ndarray, np.ndarray]]): the permutations ``p`` and ``q``
            of each factorization node, computed by the fallback (for the scalar instructions of
            the factorizations, which then need not order the matrices again).
        stage_factors (dict[int, StageFactor]): the ``ldl`` and ``lu`` nodes factored on
            stages (the ordering ``"stages"``, :mod:`~pytenscalc.codegen.core.stage_ldl`): they
            have no blocks, and their consumers (``ldl_d``, ``solve`` of a vector) are dense.
        row_matchings (dict[int, list[MatchedRun]]): for each ``lu`` node factored on stages,
            the row permutation ``P`` (:func:`~pytenscalc.codegen.core.stage_lu.row_matching`):
            its stage factor is that of ``P W``.
    """

    graph: Graph
    sparsities: list[BlockSparsity] = field(default_factory=list)
    fallbacks: Counter[str] = field(default_factory=Counter)
    reasons: Counter[str] = field(default_factory=Counter)
    fallback_seconds: float = 0.0
    orderings: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    stage_factors: dict[int, StageFactor] = field(default_factory=dict)
    row_matchings: dict[int, list[MatchedRun]] = field(default_factory=dict)


class _Fallback(Exception):
    """Raised by a rule that cannot compute a node's blocks exactly from their descriptors.

    Attributes:
        coordinates (frozenset[int]): the join's coordinates in the equality or bound that could
            not be solved (empty when not from a join); cutting one of them into its values may
            make the join exact.
    """

    coordinates: frozenset[int]

    def __init__(self, message: str, coordinates: frozenset[int] = frozenset()) -> None:
        super().__init__(message)
        self.coordinates = coordinates


# ----------------------------------------------------------------------
# affine forms and the join
# ----------------------------------------------------------------------


def _substitute(form: Form, coordinate: int, replacement: Form) -> Form:
    """Replace a coordinate by an affine form in a form."""
    constant, coefficients = form
    a = coefficients.get(coordinate, 0)
    if a == 0:
        return form
    result = {k: v for k, v in coefficients.items() if k != coordinate}
    for k, v in replacement[1].items():
        result[k] = result.get(k, 0) + a * v
    return constant + a * replacement[0], {k: v for k, v in result.items() if v}


def _ceil_div(p: int, q: int) -> int:
    return -((-p) // q)


class _Join:
    """Coordinates with ranges, equalities between affine forms in them, and the block of the
    output forms over the solutions (see the module's docstring)."""

    counts: dict[int, int]
    equalities: list[Form]

    def __init__(self) -> None:
        self.counts = {}
        self.equalities = []

    def coordinates(self, counts: tuple[int, ...]) -> list[int]:
        """New coordinates with the given counts; returns their ids."""
        ids = []
        for count in counts:
            ids.append(len(self.counts))
            self.counts[len(self.counts)] = count
        return ids

    def block_coordinates(self, block: AffineBlock) -> tuple[list[int], list[Form]]:
        """New coordinates for a block: their ids, and the forms of its subscripts in them."""
        ids = self.coordinates(block.counts)
        forms = [
            (block.start[axis], {k: step[axis] for k, step in zip(ids, block.steps) if step[axis]})
            for axis in range(block.ndim)
        ]
        return ids, forms

    def block_forms(self, block: AffineBlock) -> list[Form]:
        """New coordinates for a block, and the forms of its subscripts in them."""
        return self.block_coordinates(block)[1]

    def equal(self, f: Form, g: Form) -> None:
        """Require ``f == g``."""
        coefficients = dict(f[1])
        for k, v in g[1].items():
            coefficients[k] = coefficients.get(k, 0) - v
        self.equalities.append((f[0] - g[0], {k: v for k, v in coefficients.items() if v}))

    def _conflict(self) -> bool:
        """Whether the equalities on one coordinate, each of which gives its value, have no
        solution: a cheap test, for the many joins of single entries with nothing in common."""
        values: dict[int, int] = {}
        for constant, coefficients in self.equalities:
            if len(coefficients) == 1:
                ((k, a),) = coefficients.items()
                value, remainder = divmod(-constant, a)
                if remainder or not 0 <= value < self.counts[k]:
                    return True
                if values.setdefault(k, value) != value:
                    return True
            elif not coefficients and constant:
                return True
        return False

    def may_hold(self) -> bool:
        """False when an equality certainly fails: 0 is out of the bounds of its form."""
        for equality in self.equalities:
            low, high = form_bounds(equality, self.counts)
            if low > 0 or high < 0:
                return False
        return True

    def solve(self, outputs: list[Form]) -> list[AffineBlock]:
        """The entries that the output forms take over the solutions of the equalities.

        Args:
            outputs (list[Form]): the forms of the output subscripts.

        Returns:
            list[AffineBlock]: blocks of these entries (they may overlap when the forms are not
            injective); empty if there are no solutions.

        Raises:
            _Fallback: an equality or a bound on several coordinates that cannot be eliminated,
                or output forms whose image is not a few blocks.
        """
        reduced = self.reduce(outputs)
        if reduced is None:
            return []
        forms, counts, _ = reduced
        kept = sorted({k for _, coefficients in forms for k in coefficients})
        start = tuple(f[0] for f in forms)
        coordinates = [(tuple(f[1].get(k, 0) for f in forms), counts[k]) for k in kept]
        return _image(start, coordinates)

    def reduce(
        self, outputs: list[Form], keep: frozenset[int] = frozenset(), prefer_implied: bool = False
    ) -> tuple[list[Form], dict[int, int], dict[int, tuple[int, int] | None]] | None:
        """Solve the equalities and clip the ranges.

        Args:
            outputs (list[Form]): forms to express in the coordinates left.
            keep (frozenset[int]): coordinates to eliminate last.
            prefer_implied (bool): eliminate first a coordinate whose range the others imply.

        Returns:
            tuple | None: the output forms, the counts of the coordinates left, and for each
            coordinate of ``keep`` its range ``(first, count)`` among its original values (None
            if it was eliminated); None if there are no solutions.

        Raises:
            _Fallback: an equality or a bound on several coordinates that cannot be eliminated.
        """
        counts = dict(self.counts)
        if any(count == 0 for count in counts.values()) or self._conflict():
            return None
        ranges: dict[int, tuple[int, int] | None] = {k: (0, counts[k]) for k in keep}
        forms = list(outputs)
        equalities = list(self.equalities)
        # lo <= form <= hi, and the eliminated coordinate whose range it is
        bounds: list[tuple[Form, int, int, int]] = []

        def substitute(coordinate: int, replacement: Form) -> None:
            nonlocal forms, equalities, bounds
            forms = [_substitute(f, coordinate, replacement) for f in forms]
            equalities = [_substitute(f, coordinate, replacement) for f in equalities]
            bounds = [
                (_substitute(f, coordinate, replacement), lo, hi, origin)
                for f, lo, hi, origin in bounds
            ]

        while equalities:
            constant, coefficients = equalities.pop()
            if not coefficients:
                if constant != 0:
                    return None
                continue
            divisor = math.gcd(*coefficients.values())
            if constant % divisor:
                return None
            constant //= divisor
            coefficients = {k: v // divisor for k, v in coefficients.items()}
            parts = _split_digits(constant, coefficients, counts)
            if parts is not None:
                equalities += parts
                continue
            units = [k for k, v in coefficients.items() if abs(v) == 1]
            if units and len(coefficients) > 1:

                def implied(
                    j: int, constant: int = constant, coefficients: dict = coefficients
                ) -> bool:
                    # whether 0 <= j < counts[j] holds wherever the other coordinates are
                    a = coefficients[j]
                    others = {i: -a * v for i, v in coefficients.items() if i != j}
                    low, high = form_bounds((-a * constant, others), counts)
                    return 0 <= low and high < counts[j]

                # with prefer_implied, a coordinate whose range the others imply, which leaves
                # no bound that can fail (the choice then depends less on the operands' order)
                k = max(units, key=lambda j: (prefer_implied and implied(j), j not in keep, j))
                a = coefficients[k]
                # a k + rest + constant = 0, so k = -a (constant + rest)
                replacement = (
                    -a * constant,
                    {j: -a * v for j, v in coefficients.items() if j != k},
                )
                count = counts.pop(k)
                substitute(k, replacement)
                bounds.append((replacement, 0, count - 1, k))
                if k in keep:
                    ranges[k] = None
            elif len(coefficients) == 1:
                ((k, a),) = coefficients.items()
                if constant % a:
                    return None
                value = -constant // a
                if not 0 <= value < counts[k]:
                    return None
                counts.pop(k)
                substitute(k, (value, {}))
                if k in keep:
                    ranges[k] = (ranges[k][0] + value, 1)
            else:
                raise _Fallback("equality on several coordinates", frozenset(coefficients))

        while bounds:
            single = [b for b in bounds if len(b[0][1]) <= 1]
            if not single:
                # bounds on several coordinates: drop those that always hold
                for (constant, coefficients), lo, hi, origin in bounds:
                    low, high = form_bounds((constant, coefficients), counts)
                    if not (lo <= low and high <= hi):
                        raise _Fallback(
                            "bound on several coordinates", frozenset(coefficients) | {origin}
                        )
                break
            bound = single[0]
            bounds.remove(bound)
            (constant, coefficients), lo, hi, _ = bound
            if not coefficients:
                if not lo <= constant <= hi:
                    return None
                continue
            ((k, a),) = coefficients.items()
            if a < 0:  # -hi <= -constant - a k <= -lo
                constant, a, lo, hi = -constant, -a, -hi, -lo
            low = max(_ceil_div(lo - constant, a), 0)
            high = min((hi - constant) // a, counts[k] - 1)
            if low > high:
                return None
            counts[k] = high - low + 1
            if k in keep and ranges[k] is not None:
                ranges[k] = (ranges[k][0] + low, counts[k])
            if low:
                substitute(k, (low, {k: 1}))  # k = low + k', 0 <= k' < count
        return forms, counts, ranges


def _split_digits(
    constant: int, coefficients: dict[int, int], counts: dict[int, int]
) -> list[Form] | None:
    """An equality ``constant + sum_k a_k x_k = 0`` as two simpler ones, when it equates two
    mixed-radix numbers (as the linear indices of a ``reshape``: ``4 r + c = 12 d + 4 b + a``
    with ``0 <= a, c < 4`` gives ``c = a`` and ``r = 3 d + b``).

    For a modulus ``m`` among the coefficients' absolute values, each coefficient is
    ``a_k = m q_k + r_k`` with ``|r_k| <= m / 2``, and the constant ``m q_0 + r_0``. The low part
    ``r_0 + sum_k r_k x_k`` is a multiple of ``m``; when its range lies inside ``(-m, m)``, it is
    0, and so is the high part ``q_0 + sum_k q_k x_k``.

    Returns:
        list[Form] | None: the low and the high equality, or None when no modulus splits it.
    """
    for m in sorted({abs(v) for v in coefficients.values() if abs(v) > 1}):
        low: dict[int, int] = {}
        high: dict[int, int] = {}
        for k, v in coefficients.items():
            r = v % m
            if 2 * r > m:
                r -= m
            if r:
                low[k] = r
            if v - r:
                high[k] = (v - r) // m
        if not low or not high:
            continue
        smallest, largest = form_bounds((0, low), counts)
        for r0 in (constant % m, constant % m - m):
            if -m < r0 + smallest and r0 + largest < m:
                return [(r0, low), ((constant - r0) // m, high)]
    return None


# coordinates of a non-injective image split into single values up to this count
MAX_SPLIT = 64


def _image(
    start: tuple[int, ...], coordinates: list[tuple[tuple[int, ...], int]]
) -> list[AffineBlock]:
    """Blocks of the entries ``start + sum_i k_i steps_i``, ``0 <= k_i < counts_i``, also when two
    values of ``k`` give the same entry (a sum over blocks that overlap).

    Parallel coordinates whose progressions meet or overlap (``steps_j = m steps_i`` with
    ``|m| <= counts_i``) make one run; otherwise the coordinate of fewest values is split into
    single values, up to ``MAX_SPLIT``.

    Args:
        start (tuple[int, ...]): subscripts at ``k = 0``.
        coordinates (list[tuple[tuple[int, ...], int]]): ``(steps_i, counts_i)``.

    Returns:
        list[AffineBlock]: the blocks, which may overlap.

    Raises:
        _Fallback: an image that is not a few blocks.
    """
    coordinates = [(step, count) for step, count in coordinates if count > 1 and any(step)]
    while True:
        steps = [step for step, _ in coordinates]
        if not coordinates or np.linalg.matrix_rank(np.array(steps, dtype=float)) == len(steps):
            return [AffineBlock(start, tuple(steps), tuple(c for _, c in coordinates)).normalized()]
        merged = False
        for i, j in itertools.permutations(range(len(coordinates)), 2):
            (step_i, count_i), (step_j, count_j) = coordinates[i], coordinates[j]
            m = _ratio(step_j, step_i)
            if m is None or abs(m) > count_i:
                continue
            if m < 0:  # count from the other end of coordinate j
                start = tuple(s + m * (count_j - 1) * d for s, d in zip(start, step_i))
            run = (step_i, count_i + abs(m) * (count_j - 1))
            coordinates = [c for k, c in enumerate(coordinates) if k not in (i, j)] + [run]
            merged = True
            break
        if merged:
            continue
        smallest = min(range(len(coordinates)), key=lambda k: coordinates[k][1])
        step, count = coordinates[smallest]
        if count > MAX_SPLIT:
            raise _Fallback("image that is not a few blocks")
        rest = coordinates[:smallest] + coordinates[smallest + 1 :]
        result = []
        for value in range(count):
            shifted = tuple(s + value * d for s, d in zip(start, step))
            result += _image(shifted, rest)
        return result


def _ratio(step: tuple[int, ...], base: tuple[int, ...]) -> int | None:
    """The integer ``m`` with ``step == m * base``, if there is one."""
    m = None
    for s, b in zip(step, base):
        if b == 0:
            if s != 0:
                return None
            continue
        if s % b:
            return None
        if m is None:
            m = s // b
        elif s // b != m:
            return None
    return m


# ----------------------------------------------------------------------
# blocks of whole tensors, unions, merges
# ----------------------------------------------------------------------


def dense_block(shape: tuple[int, ...]) -> list[AffineBlock]:
    """The blocks of a tensor with no structural zeros.

    Args:
        shape (tuple[int, ...]): its shape.

    Returns:
        list[AffineBlock]: one block, or none for an empty tensor.
    """
    if math.prod(shape) == 0:
        return []
    return [AffineBlock.product([AffineBlock.run(0, 1, n) for n in shape])]


def blocks_from_indices(indices: np.ndarray, shape: tuple[int, ...]) -> list[AffineBlock]:
    """Greedy split of listed nonzeros into disjoint blocks (the cost grows with their number).

    Runs along the last axis first, then runs of equal blocks whose starts advance by a constant
    step merge into blocks of one more coordinate, repeatedly.

    Args:
        indices (np.ndarray): sorted row-major linear indices; shape: (n,).
        shape (tuple[int, ...]): shape of the tensor.

    Returns:
        list[AffineBlock]: the blocks.
    """
    indices = np.asarray(indices, dtype=np.int64)
    if len(indices) == 0:
        return []
    if not shape:
        return [AffineBlock(())]
    subscripts = np.array(np.unravel_index(indices, shape), dtype=np.int64).T  # (n, ndim)
    n = len(subscripts)
    blocks: list[AffineBlock] = []
    i = 0
    while i < n:
        j = i + 1
        if j < n and np.array_equal(subscripts[j, :-1], subscripts[i, :-1]):
            step = subscripts[j, -1] - subscripts[i, -1]
            while (
                j + 1 < n
                and np.array_equal(subscripts[j + 1, :-1], subscripts[i, :-1])
                and subscripts[j + 1, -1] - subscripts[j, -1] == step
            ):
                j += 1
            step_vector = (0,) * (len(shape) - 1) + (int(step),)
            blocks.append(AffineBlock(tuple(subscripts[i]), (step_vector,), (j - i + 1,)))
            i = j + 1
        else:
            blocks.append(AffineBlock(tuple(subscripts[i])))
            i += 1
    changed = True
    while changed:
        changed = False
        merged: list[AffineBlock] = []
        i = 0
        while i < len(blocks):
            first = blocks[i]
            j = i + 1
            if j < len(blocks) and _same_box(first, blocks[j]):
                difference = tuple(b - a for a, b in zip(first.start, blocks[j].start))
                while (
                    j + 1 < len(blocks)
                    and _same_box(first, blocks[j + 1])
                    and tuple(b - a for a, b in zip(blocks[j].start, blocks[j + 1].start))
                    == difference
                ):
                    j += 1
                candidate = AffineBlock(
                    first.start, first.steps + (difference,), first.counts + (j - i + 1,)
                ).normalized()
                merged.append(candidate)
                changed = True
                i = j + 1
            else:
                merged.append(first)
                i += 1
        blocks = merged
    return blocks


MAX_CONSTANT_BLOCKS = 16  # a constant whose nonzeros form more blocks is one dense block, ...
MAX_SPARSE_DENSITY = 0.3  # ... unless they are at most this fraction of its entries, ...
MAX_SPARSE_BLOCKS = 5000  # ... in at most this many blocks (the time to build grows with them)


def _constant_blocks(node: Expression, scan_constants: bool | None) -> list[AffineBlock]:
    """The blocks of a constant (see the module's docstring).

    Args:
        node (Expression): the constant.
        scan_constants (bool | None): None, its nonzeros when they form at most
            :data:`MAX_CONSTANT_BLOCKS` blocks, or at most :data:`MAX_SPARSE_BLOCKS` and are at
            most :data:`MAX_SPARSE_DENSITY` of its entries, else one dense block; True, always its
            nonzeros; False, always one dense block.

    Returns:
        list[AffineBlock]: the blocks.
    """
    shape = node.shape
    if scan_constants is False:
        return dense_block(shape)
    values = constant_array(node).reshape(-1)  # shape: (size,)
    if scan_constants is None and values.all():
        return dense_block(shape)
    nonzeros = np.flatnonzero(values)
    blocks = blocks_from_indices(nonzeros, shape)
    sparse = len(nonzeros) <= MAX_SPARSE_DENSITY * values.size and len(blocks) <= MAX_SPARSE_BLOCKS
    if scan_constants is None and len(blocks) > MAX_CONSTANT_BLOCKS and not sparse:
        return dense_block(shape)
    return blocks


def _same_box(a: AffineBlock, b: AffineBlock) -> bool:
    return a.steps == b.steps and a.counts == b.counts


def _bounding_disjoint(a: AffineBlock, b: AffineBlock) -> bool:
    low_a, high_a = a.bounds()
    low_b, high_b = b.bounds()
    return bool(np.any(high_a < low_b) or np.any(high_b < low_a))


# the values start + k step, 0 <= k < count, or a few listed values
Run = tuple[int, int, int] | frozenset[int]
MAX_LISTED = 64  # most values listed


def axis_runs(forms: Sequence[Form], counts: Mapping[int, int]) -> list[Run | None]:
    """The values of each subscript: a run, or for a form of several coordinates its values when
    they are at most ``MAX_LISTED``, else None."""
    runs: list[Run | None] = []
    for constant, coefficients in forms:
        if not coefficients:
            runs.append((constant, 0, 1))
        elif len(coefficients) == 1:
            ((k, step),) = coefficients.items()
            count = counts[k]
            runs.append((constant, step, count) if step else (constant, 0, 1))
        elif math.prod(counts[k] for k in coefficients) <= MAX_LISTED:
            values = {constant}
            for k, step in coefficients.items():
                values = {v + i * step for v in values for i in range(counts[k])}
            runs.append(frozenset(values))
        else:
            runs.append(None)
    return runs


def block_runs(block: AffineBlock) -> list[Run | None]:
    """:func:`axis_runs` of a block's subscripts."""
    forms = [
        (start, {k: step[axis] for k, step in enumerate(block.steps) if step[axis]})
        for axis, start in enumerate(block.start)
    ]
    return axis_runs(forms, dict(enumerate(block.counts)))


def _share_value(a: Run, b: Run) -> bool:
    """Whether two runs have a value in common."""
    if isinstance(a, frozenset):
        if isinstance(b, frozenset):
            return not a.isdisjoint(b)
        start, step, count = b
        if count <= len(a):
            return any(start + k * step in a for k in range(count))
        positions = (divmod(value - start, step) for value in a)
        return any(rest == 0 and 0 <= k < count for k, rest in positions)
    if isinstance(b, frozenset):
        return _share_value(b, a)
    (start, step, count), (other, stride, length) = a, b
    if length == 1 or count > length > 1:
        (start, step, count), (other, stride, length) = b, a
    if count <= 2:  # try each value
        for value in (start, start + step)[:count]:
            k, remainder = divmod(value - other, stride) if stride else (0, value - other)
            if remainder == 0 and 0 <= k < length:
                return True
        return False
    divisor = math.gcd(step, stride)
    if (other - start) % divisor:
        return False
    # start + i step = other (mod stride), so i = i0 (mod period)
    period = abs(stride) // divisor
    i0 = (other - start) // divisor * pow(step // divisor, -1, period) % period
    k0 = (start + i0 * step - other) // stride  # its position in the other run
    move = period * step // stride  # and how much it moves with each period
    first, last = sorted(((0 - k0) / move, (length - 1 - k0) / move))
    return max(0, math.ceil(first)) <= min((count - 1 - i0) // period, math.floor(last))


def runs_miss(a: Sequence[Run | None], b: Sequence[Run | None]) -> bool:
    """Whether some subscript takes no value in common in two blocks, which then share no entry:
    a cheap test for the many pairs of blocks with interleaved subscripts."""
    for x, y in zip(a, b):
        if x is not None and y is not None and not _share_value(x, y):
            return True
    return False


def _on_line(entry: tuple[int, ...], line: AffineBlock) -> bool:
    """Whether an entry is in a block of at most one coordinate."""
    difference = tuple(x - s for x, s in zip(entry, line.start))
    if not line.counts:
        return not any(difference)
    (step,), (count,) = line.steps, line.counts
    axis = next((i for i, s in enumerate(step) if s), None)
    if axis is None:
        return not any(difference)
    k = difference[axis] // step[axis]
    return 0 <= k < count and difference == tuple(k * s for s in step)


def meeting(
    operands: Sequence[Sequence[AffineBlock]], labels: Sequence[Sequence[int]]
) -> Iterator[tuple[int, ...]]:
    """The combinations of one block of each operand that may have entries in common: those whose
    bounding boxes meet on the subscripts with the same label.

    Args:
        operands (Sequence[Sequence[AffineBlock]]): the blocks of each operand.
        labels (Sequence[Sequence[int]]): the labels of each operand's subscripts.

    Yields:
        tuple[int, ...]: the positions of the blocks in their operands, in the order of
        ``itertools.product``.
    """
    boxes = []  # the smallest and largest subscripts of each operand's blocks: (blocks, ndim)
    for blocks, names in zip(operands, labels):
        bounds = np.array([block.bounds() for block in blocks], dtype=np.int64)
        boxes.append(bounds.reshape(len(blocks), 2, len(names)))

    def extend(
        chosen: tuple[int, ...], ranges: dict[int, tuple[int, int]]
    ) -> Iterator[tuple[int, ...]]:
        position = len(chosen)
        if position == len(operands):
            yield chosen
            return
        box = boxes[position]
        meets = np.ones(len(box), dtype=bool)  # shape: (blocks,)
        for axis, label in enumerate(labels[position]):
            if label in ranges:
                low, high = ranges[label]
                meets &= (box[:, 0, axis] <= high) & (box[:, 1, axis] >= low)
        for i in np.flatnonzero(meets).tolist():
            inside = dict(ranges)
            for axis, label in enumerate(labels[position]):
                inside.setdefault(label, (int(box[i, 0, axis]), int(box[i, 1, axis])))
            yield from extend((*chosen, i), inside)

    if all(len(blocks) for blocks in operands):
        yield from extend((), {})


def _intersection(a: AffineBlock, b: AffineBlock) -> AffineBlock | None:
    """The entries of ``a`` that are in ``b``, as a block of ``a``'s coordinates (clipped)."""
    if a.size == 0 or b.size == 0 or _bounding_disjoint(a, b):
        return None
    join = _Join()
    forms_a = join.block_forms(a)
    forms_b = join.block_forms(b)
    for f, g in zip(forms_a, forms_b):
        join.equal(f, g)
    found = join.solve(forms_a)
    if len(found) > 1:  # a's forms are injective: this does not happen
        raise _Fallback("intersection in several pieces")
    return found[0] if found else None


def _axis_runs(block: AffineBlock) -> list[AffineBlock] | None:
    """The block as a product of one runs per axis, if it is one (each coordinate moves one axis,
    no two the same axis)."""
    runs: list[AffineBlock] = [AffineBlock((s,)) for s in block.start]
    used: set[int] = set()
    for step, count in zip(block.steps, block.counts):
        axes = [axis for axis, s in enumerate(step) if s]
        if len(axes) != 1 or axes[0] in used:
            return None
        axis = axes[0]
        used.add(axis)
        runs[axis] = AffineBlock.run(block.start[axis], step[axis], count)
    return runs


def _difference_exact(a: AffineBlock, b: AffineBlock) -> list[AffineBlock]:
    """The entries of ``a`` not in ``b``, as disjoint blocks.

    When the common entries are a sub-box of ``a``'s coordinates (``b``'s coordinates eliminated,
    ``a``'s only clipped), the difference is a box difference in ``a``'s coordinates: at most two
    pieces per coordinate. Otherwise, for blocks that are products of runs along the axes, a box
    difference along the axes.

    Raises:
        _Fallback: other partial overlaps.
    """
    if a.size == 0 or b.size == 0:
        return [a]
    if a.size == 1 and len(b.counts) <= 1:
        return [] if _on_line(a.start, b) else [a]
    if _bounding_disjoint(a, b) or runs_miss(block_runs(a), block_runs(b)):
        return [a]
    join = _Join()
    ids_a, forms_a = join.block_coordinates(a)
    forms_b = join.block_forms(b)
    for f, g in zip(forms_a, forms_b):
        join.equal(f, g)
    reduced = join.reduce(forms_a, keep=frozenset(ids_a))
    if reduced is None:
        return [a]
    _, counts, ranges = reduced
    if all(ranges[k] is not None for k in ids_a) and set(counts) <= set(ids_a):
        if all(ranges[k] == (0, a.counts[i]) for i, k in enumerate(ids_a)):
            return []
        pieces = []
        start = list(a.start)
        counts_inside = list(a.counts)
        for i, k in enumerate(ids_a):
            first, count = ranges[k]  # type: ignore[misc]
            for low, high in ((0, first), (first + count, a.counts[i])):
                if high > low:
                    piece_start = [s + low * d for s, d in zip(start, a.steps[i])]
                    piece_counts = counts_inside[:i] + [high - low] + list(a.counts[i + 1 :])
                    pieces.append(
                        AffineBlock(tuple(piece_start), a.steps, tuple(piece_counts)).normalized()
                    )
            start = [s + first * d for s, d in zip(start, a.steps[i])]
            counts_inside[i] = count
        return pieces
    common = _intersection(a, b)
    if common is None:
        return [a]
    if common.size == a.size:
        return []
    runs_a = _axis_runs(a)
    runs_b = _axis_runs(b)
    if runs_a is None or runs_b is None:
        raise _Fallback("partial overlap of blocks that are not boxes")
    pieces = []
    inner: list[AffineBlock] = []
    for run_a, run_b in zip(runs_a, runs_b):
        run_common = _intersection(run_a, run_b)
        if run_common is None:
            return [a]
        if run_common.size == run_a.size:
            inner.append(run_a)
            continue
        if run_common.size > 1 and run_common.steps != run_a.steps:
            raise _Fallback("runs that do not nest")
        step = run_a.steps[0][0]
        first = (run_common.start[0] - run_a.start[0]) // step
        last = first + run_common.size  # first position after the common part
        outside = [
            AffineBlock.run(run_a.start[0], step, first),
            AffineBlock.run(run_a.start[0] + last * step, step, run_a.size - last),
        ]
        axis = len(inner)
        for piece in outside:
            if piece.size:
                pieces.append(AffineBlock.product(inner + [piece] + list(runs_a[axis + 1 :])))
        inner.append(run_common)
    return pieces


def block_values_along(block: AffineBlock, i: int) -> list[AffineBlock]:
    """The block cut into its values along coordinate ``i``: one block per value, without that
    coordinate (not normalized, so that each keeps the block's other coordinates in order).

    Args:
        block (AffineBlock): the block.
        i (int): the coordinate.

    Returns:
        list[AffineBlock]: the blocks, by value.
    """
    steps = block.steps[:i] + block.steps[i + 1 :]
    counts = block.counts[:i] + block.counts[i + 1 :]
    return [
        AffineBlock(tuple(s + v * d for s, d in zip(block.start, block.steps[i])), steps, counts)
        for v in range(block.counts[i])
    ]


def _slices(block: AffineBlock) -> list[AffineBlock] | None:
    """The block cut into its slices along its coordinate of fewest values, if that coordinate
    has at most ``MAX_SPLIT`` values (a coordinate of the problem's structure, not of its sizes).
    """
    small = [i for i, n in enumerate(block.counts) if 1 < n <= MAX_SPLIT]
    if not small:
        return None
    i = min(small, key=lambda j: block.counts[j])
    return [piece.normalized() for piece in block_values_along(block, i)]


def _difference(a: AffineBlock, b: AffineBlock) -> list[AffineBlock]:
    """The entries of ``a`` not in ``b``, as disjoint blocks; where the exact rule fails, ``a``
    or ``b`` is cut into slices along a small coordinate (:func:`_slices`) and the rule applied
    to the slices.

    Raises:
        _Fallback: see :func:`_difference_exact`.
    """
    try:
        return _difference_exact(a, b)
    except _Fallback:
        slices = _slices(a)
        if slices is not None:
            return [piece for part in slices for piece in _difference(part, b)]
        slices = _slices(b)
        if slices is None:
            raise
        pieces = [a]
        for part in slices:
            pieces = [piece for p in pieces for piece in _difference(p, part)]
        return merge(pieces)


def union(groups: list[list[AffineBlock]]) -> list[AffineBlock]:
    """Disjoint blocks of the union of groups of blocks, merged where they make one block.

    The blocks of one group are disjoint (the blocks of one operand); blocks of different groups
    may overlap.

    Args:
        groups (list[list[AffineBlock]]): the groups.

    Returns:
        list[AffineBlock]: disjoint blocks with the same entries.

    Raises:
        _Fallback: see :func:`_difference`.
    """
    unique: list[tuple[AffineBlock, int]] = []
    seen: set[AffineBlock] = set()
    for group, blocks in enumerate(groups):
        for block in blocks:
            if block.size and block not in seen:
                seen.add(block)
                unique.append((block, group))
    unique.sort(key=lambda item: -item[0].size)
    ndim = unique[0][0].ndim if unique else 0
    # the blocks found, with their groups and bounds; shapes: (blocks,), (blocks, ndim)
    result: list[AffineBlock] = []
    runs: list[list[Run | None]] = []  # block_runs of each
    capacity = max(16, 2 * len(unique))
    owners = np.zeros(capacity, dtype=np.int64)
    lows = np.zeros((capacity, ndim), dtype=np.int64)
    highs = np.zeros((capacity, ndim), dtype=np.int64)
    for block, group in unique:
        pieces = [block]
        low, high = block.bounds()
        n = len(result)
        meets = owners[:n] != group
        meets &= np.all((lows[:n] <= high) & (highs[:n] >= low), axis=1)
        block_values = block_runs(block)
        for k in np.flatnonzero(meets).tolist():
            if runs_miss(block_values, runs[k]):
                continue
            pieces = [p for piece in pieces for p in _difference(piece, result[k])]
            if not pieces:
                break
        for piece in pieces:
            if len(result) == len(owners):
                owners = np.concatenate([owners, np.zeros_like(owners)])
                lows = np.concatenate([lows, np.zeros_like(lows)])
                highs = np.concatenate([highs, np.zeros_like(highs)])
            owners[len(result)] = group
            lows[len(result)], highs[len(result)] = piece.bounds()
            result.append(piece)
            runs.append(block_runs(piece))
    return merge(result)


def merge(blocks: list[AffineBlock]) -> list[AffineBlock]:
    """Merge pairs of disjoint blocks whose union is one block, until none merges.

    Args:
        blocks (list[AffineBlock]): disjoint blocks.

    Returns:
        list[AffineBlock]: the same entries in fewer or as many blocks.
    """
    # in the order of the starts (all different), which scaling the sizes keeps, so that the same
    # structure merges the same way at any size
    by_start = {block.start: block for block in blocks if all(block.counts)}
    order = sorted(by_start)
    same_box: dict[tuple, list[tuple[int, ...]]] = {}  # the starts of the blocks of each box
    for start in order:
        block = by_start[start]
        same_box.setdefault((block.steps, block.counts), []).append(start)

    def next_to(a: AffineBlock) -> set[tuple[int, ...]]:
        """The starts one step of ``a`` before it or right after its end."""
        starts = set()
        for step, count in zip(a.steps, a.counts):
            starts.add(tuple(x + count * s for x, s in zip(a.start, step)))
            starts.add(tuple(x - s for x, s in zip(a.start, step)))
        return starts

    def partner(a: AffineBlock) -> tuple[AffineBlock, AffineBlock] | None:
        """The first block that ``a`` joins, with the joined block. The starts where
        :func:`_join_two` can succeed: those of blocks of the same box (which all do), and those
        next to ``a``."""
        starts = next_to(a) | set(same_box[a.steps, a.counts][:2])
        starts.discard(a.start)
        for start in sorted(starts):
            b = by_start.get(start)
            joined = _join_two(a, b) if b is not None else None
            if joined is not None:
                return b, joined
        return None

    def remove(block: AffineBlock) -> None:
        del by_start[block.start]
        starts = same_box[block.steps, block.counts]
        del starts[bisect.bisect_left(starts, block.start)]

    # the first block with a partner is merged each time. The blocks not in ``pending`` have none,
    # and can only get one from a new block: one of the same box, or next to them
    pending = order  # a heap: sorted
    waiting: dict[tuple[int, ...], set[tuple[int, ...]]] = {}  # a start -> the starts next to it
    while pending:
        start = heapq.heappop(pending)
        a = by_start.get(start)
        if a is None:
            continue
        found = partner(a)
        if found is None:
            for other in next_to(a):
                waiting.setdefault(other, set()).add(start)
            continue
        b, joined = found
        remove(a)
        remove(b)
        by_start[joined.start] = joined
        same = same_box.setdefault((joined.steps, joined.counts), [])
        for other in (joined.start, *same, *waiting.pop(joined.start, ())):
            heapq.heappush(pending, other)
        bisect.insort(same, joined.start)
    return [by_start[start] for start in sorted(by_start)]


def _join_two(a: AffineBlock, b: AffineBlock) -> AffineBlock | None:
    """One block with the entries of ``a`` followed by those of ``b``, if there is one."""
    shift = tuple(y - x for x, y in zip(a.start, b.start))
    if a.steps == b.steps:
        differing = [i for i, (m, n) in enumerate(zip(a.counts, b.counts)) if m != n]
        for i in range(len(a.counts)):
            others_equal = all(k == i or a.counts[k] == b.counts[k] for k in range(len(a.counts)))
            if others_equal and shift == tuple(a.counts[i] * s for s in a.steps[i]):
                counts = list(a.counts)
                counts[i] += b.counts[i]
                return AffineBlock(a.start, a.steps, tuple(counts)).normalized()
        if not differing and any(shift):
            return AffineBlock(a.start, a.steps + (shift,), a.counts + (2,)).normalized()
    # b is a's slice along one of a's coordinates, right after a or right before it
    for i in range(len(a.counts)):
        if a.steps[:i] + a.steps[i + 1 :] != b.steps:
            continue
        if a.counts[:i] + a.counts[i + 1 :] != b.counts:
            continue
        counts = a.counts[:i] + (a.counts[i] + 1,) + a.counts[i + 1 :]
        if shift == tuple(a.counts[i] * s for s in a.steps[i]):
            return AffineBlock(a.start, a.steps, counts)
        if shift == tuple(-s for s in a.steps[i]):
            return AffineBlock(b.start, a.steps, counts)
    return None


# ----------------------------------------------------------------------
# rules
# ----------------------------------------------------------------------


def _transposed(block: AffineBlock, axes: tuple[int, ...]) -> AffineBlock:
    return AffineBlock(
        tuple(block.start[a] for a in axes),
        tuple(tuple(step[a] for a in axes) for step in block.steps),
        block.counts,
    )


def _shifted(block: AffineBlock, axis: int, offset: int) -> AffineBlock:
    start = list(block.start)
    start[axis] += offset
    return AffineBlock(tuple(start), block.steps, block.counts)


def _eye(shape: tuple[int, ...]) -> list[AffineBlock]:
    half = len(shape) // 2
    if math.prod(shape) == 0:
        return []
    steps = []
    for axis in reversed(range(half)):
        step = [0] * len(shape)
        step[axis] = step[half + axis] = 1
        steps.append(tuple(step))
    return [AffineBlock((0,) * len(shape), tuple(steps), shape[:half][::-1]).normalized()]


def _list_runs(points: np.ndarray) -> list[tuple[int, AffineBlock]]:
    """An explicit list of subscripts cut into consecutive runs of constant step, greedily (the
    cost grows with the list: for lists the user wrote).

    Args:
        points (np.ndarray): shape: (n, ndim).

    Returns:
        list[tuple[int, AffineBlock]]: each run's position in the list, and the run.
    """
    runs = []
    n = len(points)
    i = 0
    while i < n:
        j = i + 1
        if j < n:
            step = points[j] - points[i]
            while j + 1 < n and np.array_equal(points[j + 1] - points[j], step):
                j += 1
            runs.append(
                (i, AffineBlock(tuple(points[i]), (tuple(step),), (j - i + 1,)).normalized())
            )
            i = j + 1
        else:
            runs.append((i, AffineBlock(tuple(points[i]))))
            i += 1
    return runs


def _pieces(values: AffineBlock | tuple, ndim: int) -> list[tuple[int, AffineBlock]]:
    """The pieces of an index set or subscript list, with their positions."""
    if isinstance(values, AffineBlock):
        return [(0, values)]
    return _list_runs(np.asarray(values, dtype=np.int64).reshape(-1, ndim))


def _subsref(node: Expression, blocks: tuple[AffineBlock, ...]) -> list[AffineBlock]:
    pieces_by_axis = [_pieces(kept, 1) for kept in node.parameters]
    result = []
    for block in blocks:
        for pieces in itertools.product(*pieces_by_axis):
            join = _Join()
            forms = join.block_forms(block)
            outputs = []
            for axis, (offset, kept) in enumerate(pieces):
                ids = join.coordinates(kept.counts)
                value = (kept.start[0], {k: s[0] for k, s in zip(ids, kept.steps) if s[0]})
                join.equal(value, forms[axis])
                outputs.append((offset, {k: math.prod(kept.counts[:i]) for i, k in enumerate(ids)}))
            result += [[b] for b in join.solve(outputs)]  # pieces may overlap
    return union(result)


def _vec2tensor(node: Expression, blocks: tuple[AffineBlock, ...]) -> list[AffineBlock]:
    axis, new_dims, subscripts = node.parameters
    if subscripts and isinstance(subscripts[0], AffineBlock):
        pieces = []
        offset = 0
        for piece in subscripts:
            pieces.append((offset, piece))
            offset += piece.size
    else:
        pieces = _pieces(subscripts, len(new_dims))
    result = []
    for block in blocks:
        for offset, piece in pieces:
            join = _Join()
            forms = join.block_forms(block)
            ids = join.coordinates(piece.counts)
            position = {k: math.prod(piece.counts[:i]) for i, k in enumerate(ids)}
            join.equal((offset, position), forms[axis])
            placed = [
                (piece.start[d], {k: s[d] for k, s in zip(ids, piece.steps) if s[d]})
                for d in range(len(new_dims))
            ]
            found = join.solve(forms[:axis] + placed + forms[axis + 1 :])
            result += [[b] for b in found]  # pieces may overlap
    return union(result)


def _tprod(node: Expression, operands: list[tuple[AffineBlock, ...]]) -> list[AffineBlock]:
    result = []
    for chosen in meeting(operands, node.op_parameters):
        combination = [blocks[i] for blocks, i in zip(operands, chosen)]
        result += [[b] for b in _tprod_blocks(node, combination)]  # pieces may overlap
    if not any(label < 0 for labels in node.op_parameters for label in labels):
        # no sums: each output entry comes from one entry of each operand, so the blocks of
        # different combinations, and of one combination, are disjoint
        return merge([block for blocks in result for block in blocks])
    return union(result)


def _tprod_blocks(node: Expression, combination: list[AffineBlock]) -> list[AffineBlock]:
    """Output blocks of a ``tprod`` of one block of each operand; where the join fails, a block
    is cut into slices along a small coordinate and the join applied to each."""
    join = _Join()
    label_forms: dict[int, Form] = {}
    for block, labels in zip(combination, node.op_parameters):
        for form, label in zip(join.block_forms(block), labels):
            if label in label_forms:
                join.equal(form, label_forms[label])
            else:
                label_forms[label] = form
    try:
        return join.solve([label_forms[k + 1] for k in range(len(node.shape))])
    except _Fallback:
        for i, block in enumerate(combination):
            slices = _slices(block)
            if slices is not None:
                result = []
                for part in slices:
                    result += _tprod_blocks(node, combination[:i] + [part] + combination[i + 1 :])
                return result
        raise


def _project(blocks: tuple[AffineBlock, ...], kept_axes: list[int]) -> list[AffineBlock]:
    """The blocks of the entries that some block reaches, after dropping some axes."""
    result = []
    for block in blocks:
        join = _Join()
        forms = join.block_forms(block)
        result += [[b] for b in join.solve([forms[a] for a in kept_axes])]  # pieces may overlap
    return union(result)


def _digits(value: int, shape: tuple[int, ...], balanced: bool = False) -> list[int]:
    """Subscripts of a row-major linear index (mixed-radix digits); with ``balanced``, each
    digit in ``(-n/2, n/2]`` instead of ``[0, n)``, for steps (a step that moves back 20 columns
    and down 2 rows is (2, -20), not (1, n - 20))."""
    digits = []
    for n in reversed(shape):
        value, digit = divmod(value, n)
        if balanced and digit > n // 2:
            digit -= n
            value += 1
        digits.append(digit)
    return digits[::-1]


def _unravel(
    start: int, coordinates: list[tuple[int, int]], shape: tuple[int, ...]
) -> list[tuple[list[int], list[list[int]], list[int]]]:
    """Subscripts, in ``shape``, of the linear indices ``start + sum_i k_i l_i``,
    ``0 <= k_i < c_i``, as blocks: (start, steps per coordinate, counts) each.

    A block whose digits never carry (on each axis, the start's digit plus the largest reach of
    the steps' digits stays below the axis's length) has subscripts affine in ``k``. Otherwise the
    one coordinate that carries on the innermost such axis is cut into the positions before the
    first carry, periods without carries, and the rest; repeatedly.

    Args:
        start (int): first linear index.
        coordinates (list[tuple[int, int]]): ``(l_i, c_i)``, with ``l_i > 0``.
        shape (tuple[int, ...]): the shape.

    Raises:
        _Fallback: carries that do not split into a few periodic pieces.
    """
    if not shape:
        return [([], [[] for _ in coordinates], [c for _, c in coordinates])]
    pending = [(start, coordinates)]
    done = []
    while pending:
        start, coordinates = pending.pop()
        start_digits = _digits(start, shape)
        # a step's digits from the block's own points: any digits that keep every entry inside
        # the shape give its true subscripts
        size = math.prod(shape)
        step_digits = [
            [b - a for a, b in zip(start_digits, _digits(start + step, shape))]
            if count > 1 and start + step < size
            else _digits(step, shape, balanced=True)
            for step, count in coordinates
        ]
        bad = None
        for axis in reversed(range(len(shape))):
            reaches = [d[axis] * (c - 1) for d, (_, c) in zip(step_digits, coordinates)]
            low = start_digits[axis] + sum(min(0, r) for r in reaches)
            high = start_digits[axis] + sum(max(0, r) for r in reaches)
            if low < 0 or high >= shape[axis]:
                bad = axis
                break
        if bad is None:
            done.append((start_digits, step_digits, [c for _, c in coordinates]))
            continue
        n = shape[bad]
        carrying = [i for i, d in enumerate(step_digits) if d[bad] and coordinates[i][1] > 1]
        if len(carrying) != 1 or step_digits[carrying[0]][bad] < 0:
            raise _Fallback("reshape that cuts blocks irregularly")
        if n % step_digits[carrying[0]][bad]:
            raise _Fallback("reshape that cuts blocks irregularly")
        i = carrying[0]
        step, count = coordinates[i]
        r = step_digits[i][bad]
        offset = start_digits[bad]
        others = coordinates[:i] + coordinates[i + 1 :]
        if any(d[bad] for j, d in enumerate(step_digits) if j != i and coordinates[j][1] > 1):
            raise _Fallback("reshape that cuts blocks irregularly")
        first = min(count, _ceil_div(n - offset, r))  # positions before the first carry
        period = n // r
        rest = count - first
        pending.append((start, others + [(step, first)]))
        if rest >= period:
            pending.append(
                (start + first * step, others + [(step, period), (step * period, rest // period)])
            )
        tail = rest % period
        if tail:
            pending.append((start + (count - tail) * step, others + [(step, tail)]))
    return done


def _reshape(blocks: tuple[AffineBlock, ...], old: tuple[int, ...], new: tuple[int, ...]):
    strides = row_major_strides(old)
    result = []
    for block in blocks:
        start = sum(s * t for s, t in zip(block.start, strides))
        coordinates = []
        for step, count in zip(block.steps, block.counts):
            linear = sum(s * t for s, t in zip(step, strides))
            if linear < 0:  # same entries, counted from the other end
                start += linear * (count - 1)
                linear = -linear
            coordinates.append((linear, count))
        coordinates.sort()
        for sub_start, steps, counts in _unravel(start, coordinates, new):
            result.append(
                AffineBlock(
                    tuple(sub_start), tuple(tuple(s) for s in steps), tuple(counts)
                ).normalized()
            )
    return [b for b in result if b.size]


# ----------------------------------------------------------------------
# the graph
# ----------------------------------------------------------------------


def block_sparsities(
    code: Computation | Graph,
    scan_constants: bool | None = None,
    ldl_ordering: str = "minimum_degree",
) -> BlockResult:
    """The block sparsity of every node.

    Args:
        code (Computation | Graph): a computation, or its graph.
        scan_constants (bool | None): the pattern of a constant (see the module's docstring):
            None, its nonzeros when they are few or form few blocks, else one dense block; True, always its nonzeros, as ``scalarize``; False, always one
            dense block.
        ldl_ordering (str): the ordering of the ``ldl`` nodes (``"minimum_degree"`` or
            ``"grouped"``, see :mod:`~pytenscalc.codegen.core.factorizations`), or
            ``"stages"``: the ``ldl`` and ``lu`` nodes whose consumers are solves of vectors
            factored on stages, the others by minimum degree.

    Returns:
        BlockResult: the blocks of each node, and the nodes computed by the fallback.
    """
    graph = code.graph() if isinstance(code, Computation) else code
    result = BlockResult(graph)
    table = InstructionTable()  # instructions of the fallback only
    scalar: dict[int, Sparsity] = {}
    users: dict[int, list[int]] = defaultdict(list)
    for k in range(len(graph.nodes)):
        for i in graph.operands[k]:
            users[i].append(k)
    for k, node in enumerate(graph.nodes):
        operands = [result.sparsities[i].blocks for i in graph.operands[k]]
        if ldl_ordering == "stages":
            blocks = _stage_blocks(k, node, result, users)
            if blocks is not None:
                result.sparsities.append(BlockSparsity(node.shape, tuple(blocks)))
                continue
        try:
            if node.kind in _FACTORIZATION_KINDS:
                raise _Fallback("factorization")
            blocks = _node_blocks(node, operands, scan_constants)
        except _Fallback as reason:
            result.fallbacks[node.kind] += 1
            result.reasons[f"{node.kind}: {reason}"] += 1
            start = time.perf_counter()
            blocks = _fallback(k, node, result, scalar, table, ldl_ordering)
            result.fallback_seconds += time.perf_counter() - start
        result.sparsities.append(BlockSparsity(node.shape, tuple(blocks)))
    if scan_constants is None:
        _warn_hidden_zeros(graph, result, users)
    return result


def _warn_hidden_zeros(graph: Graph, result: BlockResult, users: dict[int, list[int]]) -> None:
    """Warn (:class:`~pytenscalc.symbolic.constructors.ConstantZerosWarning`) for each constant
    with zeros taken as one dense block (its nonzeros form many blocks and are not few)
    whose values reach a factorization: its pivoting does not see those zeros.

    Args:
        graph (Graph): the computation's graph.
        result (BlockResult): the blocks of its nodes.
        users (dict[int, list[int]]): the nodes that read each node.
    """
    for k, node in enumerate(graph.nodes):
        if node.kind != "constant" or result.sparsities[k].nnz == 0:
            continue
        values = constant_array(node)
        zeros = int(np.sum(values == 0))
        if zeros == 0 or result.sparsities[k].nnz < values.size:
            continue
        pending, seen = [k], {k}
        while pending:
            i = pending.pop()
            if graph.nodes[i].kind in _FACTORIZATION_KINDS:
                warnings.warn(
                    f"constant of shape {node.shape} has {zeros} of its {values.size} entries "
                    f"equal to 0, whose nonzeros form more than {MAX_CONSTANT_BLOCKS} blocks: "
                    "the block code generation takes it as one dense block, so the pivoting of "
                    "the factorization it reaches does not see its zeros; pass it as a "
                    "parameter, or with fewer blocks of nonzeros, if that matters",
                    ConstantZerosWarning,
                    stacklevel=4,
                )
                break
            for j in users[i]:
                if j not in seen:
                    seen.add(j)
                    pending.append(j)


def _stage_blocks(
    k: int, node: Expression, result: BlockResult, users: dict[int, list[int]]
) -> list[AffineBlock] | None:
    """The blocks of a node of the stage path, or None: an ``ldl`` whose consumers are all
    ``ldl_d`` or ``solve`` of a vector, or an ``lu`` whose consumers are all ``solve`` of a
    vector (factored on stages, no blocks; the ``lu`` on the rows permuted by
    :func:`~pytenscalc.codegen.core.stage_lu.matched_stage_factor`), or such a consumer (dense)."""
    from .stage_ldl import NoStages, stage_factor
    from .stage_lu import matched_stage_factor

    graph = result.graph
    if node.kind in ("ldl", "lu"):
        consumers = users.get(k, [])
        if not consumers or not all(
            (graph.nodes[c].kind == "ldl_d" and node.kind == "ldl")
            or (
                graph.nodes[c].kind == "solve"
                and graph.operands[c][0] == k
                and len(graph.nodes[c].shape) == 1
            )
            for c in consumers
        ):
            return None
        matrix = result.sparsities[graph.operands[k][0]]
        n, blocks = matrix.shape[0], list(matrix.blocks)
        try:
            if node.kind == "lu":
                runs, blocks, result.stage_factors[k] = matched_stage_factor(n, blocks)
                result.row_matchings[k] = runs
            else:
                result.stage_factors[k] = stage_factor(n, blocks, ldl=True)
        except NoStages as reason:
            result.reasons[f"{node.kind}: no stages ({reason})"] += 1
            return None
        return []
    operands = graph.operands[k]
    if node.kind in ("ldl_d", "solve") and operands[0] in result.stage_factors:
        if node.kind == "solve" and not result.sparsities[operands[1]].blocks:
            return []
        return dense_block(node.shape)
    return None


def _fallback(
    k: int,
    node: Expression,
    result: BlockResult,
    scalar: dict[int, Sparsity],
    table: InstructionTable,
    ldl_ordering: str = "minimum_degree",
) -> list[AffineBlock]:
    """The blocks of a node from the scalar rules on its operands' listed nonzeros; the
    factorizations and solves only for their patterns (as ``scalarize(patterns_only=True)``),
    with their permutations kept in ``result.orderings`` (``ldl`` ordered by ``ldl_ordering``)."""
    from .factorizations import FactorSparsity
    from .scalarization import _pattern_node, _scalarize_node

    args = []
    for i in result.graph.operands[k]:
        if i not in scalar:
            operand = result.sparsities[i]
            indices = operand.indices()
            scalar[i] = Sparsity(operand.shape, indices, table.add_sets(f"#{i}", len(indices)))
        args.append(scalar[i])
    sparsity = _pattern_node(node, args, table, ldl_ordering)
    if sparsity is None:
        sparsity = _scalarize_node(node, args, table, ldl_ordering)
    if isinstance(sparsity, FactorSparsity):
        result.orderings[k] = (sparsity.row_permutation, sparsity.column_permutation)
    scalar[k] = sparsity
    return blocks_from_indices(sparsity.indices, node.shape)


def _node_blocks(
    node: Expression, operands: list[tuple[AffineBlock, ...]], scan_constants: bool | None
) -> list[AffineBlock]:
    """The blocks of one node from its operands' (see the module's docstring)."""
    kind = node.kind
    shape = node.shape
    if kind in ("variable", "ones"):
        return dense_block(shape)
    if kind == "zeros":
        return []
    if kind == "eye":
        return _eye(shape)
    if kind == "constant":
        return _constant_blocks(node, scan_constants)
    if kind in _ALIAS_KINDS:
        return list(operands[0])
    if kind == "reshape":
        return merge(_reshape(operands[0], node.operands[0].shape, shape))
    if kind == "ctranspose":
        return [_transposed(b, tuple(reversed(range(len(shape))))) for b in operands[0]]
    if kind == "subsref":
        return _subsref(node, operands[0])
    if kind == "vec2tensor":
        return _vec2tensor(node, operands[0])
    if kind == "cat":
        axis = node.parameters
        result = []
        offset = 0
        for blocks, operand in zip(operands, node.operands):
            result += [_shifted(b, axis, offset) for b in blocks]
            offset += operand.shape[axis]
        return merge(result)
    if kind in ("plus", "min2", "max2"):
        return union([list(blocks) for blocks in operands])
    if kind == "tprod":
        return _tprod(node, operands)
    if kind == "where":
        condition, x = operands
        return list(x) if condition or not node.parameters else []
    if kind == "rdivide":
        numerator, denominator = operands
        if not node.operands[0].shape and node.operands[1].shape:  # scalar / tensor
            return list(denominator) if numerator else []
        return list(numerator)
    if kind == "componentwise":
        name, parameters = node.parameters
        with np.errstate(all="ignore"):
            zero_at_zero = function(name).numpy_function(np.zeros(()), *parameters) == 0
        return list(operands[0]) if zero_at_zero else dense_block(shape)
    if kind in ("sum_squares", "norminf"):
        return [AffineBlock(())] if operands[0] else []
    if kind == "largest_step":
        return [AffineBlock(())]
    if kind in ("min", "max", "any", "all"):
        axes = node.parameters
        operand_shape = node.operands[0].shape
        kept = [a for a in range(len(operand_shape)) if a not in axes]
        if kind == "all" and sum(b.size for b in operands[0]) != math.prod(operand_shape):
            raise _Fallback("all of a tensor with structural zeros")
        return _project(operands[0], kept)
    raise _Fallback(f"no rule for {kind}")
