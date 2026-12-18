"""Block instructions: the computation of each node as loop nests over its blocks (the
patterned sparsification of ``c-blocks``, described in the developer notes).

Each node's structural nonzeros are the disjoint blocks of :mod:`~pytenscalc.codegen.core.blocks`.
A block's entries are stored contiguously, in box order (the first coordinate the fastest), in a
*storage*, or are a *view* of another block's storage. Both are given by an :class:`Access`: a
storage and the affine map from the block's coordinates to positions in it.

A :class:`BlockInstruction` is one loop nest: over the box ``0 <= k_i < counts[i]``, it computes a
value from its operands, read through their accesses, and writes it to its target, or combines it
with the value there (``accumulate``). The instructions of a node fill each of its own blocks in
order:

- a first instruction that writes every entry once: the copy of an operand block that covers the
  block, or a fill with the identity of the operation (0 for sums);
- then instructions that accumulate: each operand block of a ``plus`` adds its entries with its
  sign; each combination of operand blocks of a ``tprod`` adds its products, summed coordinates
  included (a loop coordinate that does not move the target). The steps of a sum with the same
  loop (box and target) are one ``sum`` step, which writes each entry once.

Nodes that only move entries (``cat``, ``subsref``, ``reshape``, ``ctranspose``, ``vec2tensor``,
the aliases) give views where an output block is one operand block through an affine map, and
copies otherwise; ``ones`` and ``eye`` are views of one stored 1.0 (steps 0). Identical blocks
(same instructions on the same operands) are stored once: the de-duplication by block.

**The operand maps** come from the join of :mod:`~pytenscalc.codegen.core.blocks`: for each output
block and each contribution (a block of each operand), the output block's coordinates are joined
with the operands' coordinates, the equalities solved and the ranges clipped. The coordinates left
are the loop; the target position and each operand's position are affine forms in them. Where the
join is not exact, a coordinate of at most ``MAX_SPLIT`` values is cut into its values, as in
step 2. All of it reads only the blocks' descriptors: the cost grows with the number of blocks,
not with their sizes.

**Scalar nodes.** The factorizations and solves (the first milestone keeps the scalar LDL), and
nodes no rule computes exactly, are one ``scalar`` instruction: the scalar instructions of
:mod:`~pytenscalc.codegen.core.scalarize` on the entries of their operands, written to the node's
own storages. Each is counted in :attr:`BlockProgram.reasons`; the backend ``c-blocks`` warns
(:class:`ScalarNodesWarning`) about those outside the factorizations (:func:`warn_scalar_nodes`).

:func:`expand` turns a program into scalar instructions (an
:class:`~pytenscalc.codegen.core.scalarize.InstructionTable`), for the tests: run by
:func:`~pytenscalc.codegen.core.interpreter.run_instructions`, they give the values of
``scalarize`` to rounding (sums are taken in another order).

Instruction types (``x`` are the operands at the loop point, ``t`` the target's entry):

==================  ======================  ===============================================
type                parameters              value (assigned, or combined with ``t``)
==================  ======================  ===============================================
``set``             (name, offset, steps)   entry ``offset + steps . k`` of a variable
``load``            value                   the value (a fill)
``load_array``      values                  ``values[i]`` at the ``i``-th loop point
``product``         sign                    ``sign * prod(x)``; accumulated: ``t + ...``
``sum``             ((sign, factors), ...)  sum of the terms ``sign * prod`` of the next
                                            ``factors`` operands; accumulated: ``t + ...``
``div``             None                    ``x[0] / x[1]``
``componentwise``   (name, parameters)      registered function of ``x[0]``
``min``, ``max``    None                    smallest/largest of ``x`` (and ``t``)
``sqr``             None                    accumulated: ``t + x[0] ** 2``
``max_abs``         None                    accumulated: ``max(t, |x[0]|)``
``any``, ``all``    None                    accumulated: ``t or x[0] != 0`` (and)
``clp``             None                    accumulated: ``min(t, -x[0] / x[1])`` if
                                            ``x[1] < 0``
``scalar``          (node, storages)        the node by scalar instructions
==================  ======================  ===============================================
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ...symbolic.affine import AffineBlock
from ...symbolic.componentwise import function
from ...symbolic.constructors import constant_array
from ...symbolic.node import Expression
from .blocks import (
    MAX_SPLIT,
    BlockResult,
    Form,
    _Fallback,
    _Join,
    _pieces,
    block_sparsities,
)
from .csparse import CSparse, Graph
from .scalarize import (
    _ALIAS_KINDS,
    _FACTORIZATION_KINDS,
    InstructionTable,
    Sparsity,
    _scalarize_node,
    _sparsity,
)

# instruction types that combine with the target's entry when accumulating
ACCUMULATING_TYPES: frozenset[str] = frozenset(
    {"product", "sum", "min", "max", "sqr", "max_abs", "any", "all", "clp"}
)


@dataclass(frozen=True)
class Access:
    """Entries of a storage at affine positions: ``offset + sum_i strides[i] k_i``.

    Attributes:
        storage (int): the storage (-1 for the target of an instruction not yet placed).
        offset (int): position at ``k = 0``.
        strides (tuple[int, ...]): position step of each coordinate (of a block's box or of a
            loop), innermost first.
    """

    storage: int
    offset: int
    strides: tuple[int, ...]


@dataclass(frozen=True)
class BlockInstruction:
    """One loop nest (see the module's docstring).

    Attributes:
        type (str): the instruction type.
        parameters (Any): its parameters (hashable).
        counts (tuple[int, ...]): the loop's box, innermost coordinate first.
        target (Access | None): where the values go (None for ``scalar``).
        operands (tuple[Access, ...]): where the operands are read.
        accumulate (bool): combine with the target's entries instead of assigning them.
        triangle (tuple[int, int, int] | None): ``(i, j, d)``: only the loop points with
            ``k_j <= k_i + d`` (a triangle of a symmetric block; None for the whole box).
        node (int): the node the instruction computes (not part of its identity).
    """

    type: str
    parameters: Any
    counts: tuple[int, ...]
    target: Access | None
    operands: tuple[Access, ...] = ()
    accumulate: bool = False
    triangle: tuple[int, int, int] | None = None
    node: int = field(default=-1, compare=False)

    @property
    def size(self) -> int:
        """int: number of loop points."""
        if self.triangle is None:
            return math.prod(self.counts)
        i, j, d = self.triangle
        rest = math.prod(n for a, n in enumerate(self.counts) if a not in (i, j))
        ki = np.arange(self.counts[i])
        return rest * int(np.clip(ki + d + 1, 0, self.counts[j]).sum())


@dataclass(frozen=True)
class Storage:
    """Contiguous memory for the entries of one block.

    Attributes:
        node (int): the node whose block it holds (-1 for a shared constant).
        block (int): the block of that node.
        size (int): number of entries.
    """

    node: int
    block: int
    size: int


@dataclass
class BlockProgram:
    """Block instructions of a computation.

    Attributes:
        graph (Graph): the vectorized graph.
        blocks (BlockResult): the blocks of each node.
        storages (list[Storage]): the storages.
        views (list[list[Access]]): for each node, where each of its blocks is stored.
        instructions (list[BlockInstruction]): the loop nests, in order of execution.
        scalar_nodes (list[int]): nodes computed by scalar instructions.
        reasons (Counter[str]): the scalar nodes, by ``"kind: reason"``.
        shared_blocks (int): blocks stored once for several nodes (de-duplicated).
        symmetric (list[bool]): for each node, whether its value is a symmetric matrix (the
            mark of :func:`_is_symmetric`).
        mirrored_blocks (int): strictly lower blocks of symmetric nodes read from the
            transposed upper blocks (a view or copies) instead of computed.
        triangular_blocks (int): square blocks on the diagonal of symmetric nodes computed in
            their lower triangle only, then mirrored.
        equal_nodes (int): products equal to an earlier one (:func:`_tprod_key`), whose blocks
            are the earlier one's.
        transposed_nodes (int): products equal to the transpose of an earlier one, whose blocks
            are read from it transposed.
        uniform_blocks (int): blocks whose entries are all equal, stored as one value.
        in_place_copies (int): copies removed by computing their source storage in place in
            their target (:func:`_compute_in_place`).
        dead_fills (int): ``load`` steps removed because their entries were all overwritten
            before being read (:func:`_remove_dead_fills`).
        merged_componentwise (int): ``componentwise`` steps merged into another one over the
            union of their operand runs (:func:`_merge_componentwise`).
    """

    graph: Graph
    blocks: BlockResult
    storages: list[Storage] = field(default_factory=list)
    views: list[list[Access]] = field(default_factory=list)
    instructions: list[BlockInstruction] = field(default_factory=list)
    scalar_nodes: list[int] = field(default_factory=list)
    reasons: Counter[str] = field(default_factory=Counter)
    shared_blocks: int = 0
    symmetric: list[bool] = field(default_factory=list)
    mirrored_blocks: int = 0
    triangular_blocks: int = 0
    equal_nodes: int = 0
    transposed_nodes: int = 0
    uniform_blocks: int = 0
    in_place_copies: int = 0
    dead_fills: int = 0
    merged_componentwise: int = 0

    def counts(self) -> dict[str, int]:
        """Number of instructions of each type, the ``scalar`` ones excluded.

        Returns:
            dict[str, int]: the counts.
        """
        return dict(Counter(i.type for i in self.instructions if i.type != "scalar"))


@dataclass(frozen=True)
class _Piece:
    """A block and where its entries are (an operand block, or the target block of a
    placement, whose storage is -1 and whose access gives positions in its box order)."""

    block: AffineBlock
    access: Access


@dataclass
class _Contribution:
    """A block of each operand of a node, joined: the forms of the output subscripts and of
    the operands' positions in the join's coordinates.

    Attributes:
        pieces (list[_Piece]): the operand blocks.
        make (Callable[[list[_Piece]], _Contribution]): builds the contribution of other pieces
            (slices of these), for the retries.
        join (_Join): coordinates and equalities.
        outputs (list[Form]): the output subscripts, or one linear index if ``linear``.
        linear (bool): ``outputs`` is the row-major linear index (``reshape``).
        operands (list[tuple[int, Form]]): storage and position form of each operand read.
        type (str): the instruction type.
        parameters (Any): its parameters.
        piece_ids (list[list[int]]): the join's coordinates of each piece.
        run (tuple[int, int, int, int, int] | None): for a ``linear`` contribution whose piece
            is a run of linear indices stored in their order, ``(first, step, size, offset,
            stride)``: entry ``t`` of the run has linear index ``first + step t`` and position
            ``offset + stride t`` (the fast path of :func:`_place`).
    """

    pieces: list[_Piece]
    make: Callable[[list[_Piece]], _Contribution]
    join: _Join
    outputs: list[Form]
    linear: bool
    operands: list[tuple[int, Form]]
    type: str
    parameters: Any = None
    piece_ids: list[list[int]] = field(default_factory=list)
    run: tuple[int, int, int, int, int] | None = None


@dataclass
class _Placement:
    """The loop points of a contribution that fall in one output block.

    Attributes:
        counts (tuple[int, ...]): the loop's box.
        target (Access): positions in the output block (storage -1).
        operands (tuple[Access, ...]): positions in the operands' storages.
        covers (bool): every entry of the whole output block is written exactly once.
        view (Access | None): when ``covers`` and there is one operand, the operand's access in
            the output block's own coordinates.
    """

    counts: tuple[int, ...]
    target: Access
    operands: tuple[Access, ...]
    covers: bool
    view: Access | None


# ----------------------------------------------------------------------
# joins and placements
# ----------------------------------------------------------------------


def box_strides(counts: tuple[int, ...]) -> tuple[int, ...]:
    """Positions steps of the coordinates of a box stored in box order.

    Args:
        counts (tuple[int, ...]): the box.

    Returns:
        tuple[int, ...]: ``prod(counts[:i])`` for each coordinate.
    """
    return tuple(math.prod(counts[:i]) for i in range(len(counts)))


def _copy(join: _Join) -> _Join:
    result = _Join()
    result.counts = dict(join.counts)
    result.equalities = list(join.equalities)
    return result


def _piece_forms(join: _Join, piece: _Piece) -> tuple[list[int], list[Form], Form]:
    """New coordinates for a piece's block: their ids, the forms of its subscripts and of its
    position in its storage."""
    block = piece.block
    ids = join.coordinates(block.counts)
    forms = [
        (block.start[axis], {k: step[axis] for k, step in zip(ids, block.steps) if step[axis]})
        for axis in range(block.ndim)
    ]
    position = (
        piece.access.offset,
        {k: s for k, s in zip(ids, piece.access.strides) if s},
    )
    return ids, forms, position


def _linear(forms: list[Form], shape: tuple[int, ...]) -> Form:
    """The row-major linear index of subscripts given by forms."""
    strides = [math.prod(shape[a + 1 :]) for a in range(len(shape))]
    constant = sum(f[0] * s for f, s in zip(forms, strides))
    coefficients: dict[int, int] = {}
    for (_, f), s in zip(forms, strides):
        for k, v in f.items():
            coefficients[k] = coefficients.get(k, 0) + v * s
    return constant, {k: v for k, v in coefficients.items() if v}


def _form_bounds(form: Form, counts: dict[int, int]) -> tuple[int, int]:
    constant, coefficients = form
    low = constant + sum(min(0, v * (counts[k] - 1)) for k, v in coefficients.items())
    high = constant + sum(max(0, v * (counts[k] - 1)) for k, v in coefficients.items())
    return low, high


def _may_meet(contribution: _Contribution, block: AffineBlock) -> bool:
    """False when the contribution's outputs certainly miss the block (bounding boxes)."""
    if contribution.linear or not contribution.outputs:
        return True
    low, high = block.bounds()
    for form, lo, hi in zip(contribution.outputs, low, high):
        f_low, f_high = _form_bounds(form, contribution.join.counts)
        if f_high < lo or f_low > hi:
            return False
    return True


def _linear_run(piece: _Piece, shape: tuple[int, ...]) -> tuple[int, int, int, int, int] | None:
    """The piece as a run of linear indices stored in their order (see
    :attr:`_Contribution.run`), if it is one."""
    block = piece.block
    strides = [math.prod(shape[a + 1 :]) for a in range(len(shape))]
    first = sum(s * t for s, t in zip(block.start, strides))
    if not block.counts:
        return first, 1, 1, piece.access.offset, 0
    coordinates = sorted(
        (sum(s * t for s, t in zip(step, strides)), count, position)
        for step, count, position in zip(block.steps, block.counts, piece.access.strides)
    )
    step = coordinates[0][0]
    if step <= 0 or coordinates[0][2] == 0:
        return None
    stride = coordinates[0][2]
    expected = step
    for linear, count, position in coordinates:
        if linear != expected or position * step != stride * linear:
            return None
        expected = linear * count
    return first, step, block.size, piece.access.offset, stride


def _place_run(
    contribution: _Contribution, target: _Piece, shape: tuple[int, ...], whole: bool
) -> _Placement | None | bool:
    """:func:`_place` for a contribution with a ``run``, when the target block is inside the run
    or misses it; False otherwise."""
    assert contribution.run is not None
    first, step, size, offset, stride = contribution.run
    join = _Join()
    ids, forms, _ = _piece_forms(join, target)
    constant, coefficients = _linear(forms, shape)
    if (constant - first) % step or any(v % step for v in coefficients.values()):
        return False
    position = ((constant - first) // step, {k: v // step for k, v in coefficients.items()})
    low, high = _form_bounds(position, join.counts)
    if high < 0 or low >= size:
        return None
    if low < 0 or high >= size:
        return False
    loop = [k for k, n in zip(ids, target.block.counts) if n > 1]
    target_strides = dict(zip(ids, target.access.strides))
    loop.sort(key=lambda k: (abs(target_strides[k]), k))
    operand = Access(
        contribution.operands[0][0],
        offset + stride * position[0],
        tuple(stride * position[1].get(k, 0) for k in loop),
    )
    view = None
    if whole:
        view = Access(
            operand.storage, operand.offset, tuple(stride * position[1].get(k, 0) for k in ids)
        )
    return _Placement(
        tuple(join.counts[k] for k in loop),
        Access(-1, target.access.offset, tuple(target_strides[k] for k in loop)),
        (operand,),
        whole,
        view,
    )


def _place(
    contribution: _Contribution, target: _Piece, shape: tuple[int, ...], whole: bool
) -> _Placement | None:
    """The loop points of a contribution whose output is in the target block.

    Raises:
        _Fallback: an equality or a bound that the join cannot solve.
    """
    if contribution.run is not None:
        placement = _place_run(contribution, target, shape, whole)
        if placement is not False:
            return placement  # type: ignore[return-value]
    join = _copy(contribution.join)
    ids, forms, position = _piece_forms(join, target)
    if contribution.linear:
        join.equal(_linear(forms, shape), contribution.outputs[0])
    else:
        for f, g in zip(forms, contribution.outputs):
            join.equal(f, g)
    reduced = join.reduce(
        [position] + [form for _, form in contribution.operands],
        keep=frozenset(ids),
        prefer_implied=True,
    )
    if reduced is None:
        return None
    results, counts, ranges = reduced
    loop = [k for k, n in counts.items() if n > 1]
    target_form = results[0]
    loop.sort(key=lambda k: (target_form[1].get(k, 0) != 0, abs(target_form[1].get(k, 0)), k))

    def access(storage: int, form: Form) -> Access:
        return Access(storage, form[0], tuple(form[1].get(k, 0) for k in loop))

    covers = (
        whole
        and all(ranges[k] == (0, n) for k, n in zip(ids, target.block.counts))
        and all(counts[k] == 1 for k in counts if k not in ids)
    )
    view = None
    if covers and len(contribution.operands) == 1:
        form = results[1]
        view = Access(contribution.operands[0][0], form[0], tuple(form[1].get(k, 0) for k in ids))
    return _Placement(
        tuple(counts[k] for k in loop),
        access(-1, target_form),
        tuple(access(s, f) for (s, _), f in zip(contribution.operands, results[1:])),
        covers,
        view,
    )


def _slice(piece: _Piece, i: int) -> list[_Piece]:
    """The piece cut into its values along coordinate ``i`` (not normalized, so that the access
    keeps one stride per coordinate)."""
    block = piece.block
    steps = block.steps[:i] + block.steps[i + 1 :]
    counts = block.counts[:i] + block.counts[i + 1 :]
    strides = piece.access.strides[:i] + piece.access.strides[i + 1 :]
    return [
        _Piece(
            AffineBlock(
                tuple(s + v * d for s, d in zip(block.start, block.steps[i])), steps, counts
            ),
            Access(
                piece.access.storage, piece.access.offset + v * piece.access.strides[i], strides
            ),
        )
        for v in range(block.counts[i])
    ]


def _place_all(
    contribution: _Contribution,
    target: _Piece,
    shape: tuple[int, ...],
    whole: bool = True,
    depth: int = 0,
) -> list[_Placement]:
    """:func:`_place`, cutting an operand block or the target into slices where the join is
    not exact (at most three levels): along the coordinate of fewest values, at most
    ``MAX_SPLIT``, of the equality or bound that could not be solved.

    Raises:
        _Fallback: a join that slicing does not make exact.
    """
    try:
        placement = _place(contribution, target, shape, whole)
        return [] if placement is None else [placement]
    except _Fallback as failure:
        if depth >= 3:
            raise
        # (count, piece or -1 for the target, coordinate of the piece)
        candidates = []
        first_target = len(contribution.join.counts)
        for k in failure.coordinates:
            if k >= first_target:
                i = k - first_target
                candidates.append((target.block.counts[i], -1, i))
            for p, ids in enumerate(contribution.piece_ids):
                if k in ids:
                    i = ids.index(k)
                    candidates.append((contribution.pieces[p].block.counts[i], p, i))
        candidates = [c for c in candidates if 1 < c[0] <= MAX_SPLIT]
        if not candidates:
            raise
        _, p, i = min(candidates)
        if p < 0:
            return [
                placement
                for part in _slice(target, i)
                for placement in _place_all(contribution, part, shape, False, depth + 1)
            ]
        result = []
        for part in _slice(contribution.pieces[p], i):
            pieces = contribution.pieces[:p] + [part] + contribution.pieces[p + 1 :]
            result += _place_all(contribution.make(pieces), target, shape, whole, depth + 1)
        return result


# ----------------------------------------------------------------------
# the rules
# ----------------------------------------------------------------------


class _Builder:
    """Builds a :class:`BlockProgram` node by node."""

    program: BlockProgram
    recipes: dict[tuple[int, tuple[BlockInstruction, ...]], int]
    products: dict[tuple, int]

    def __init__(self, graph: Graph, blocks: BlockResult) -> None:
        self.program = BlockProgram(graph, blocks)
        self.recipes = {}
        self.products = {}

    def pieces(self, i: int) -> list[_Piece]:
        """The blocks of node ``i`` and their accesses."""
        blocks = self.program.blocks.sparsities[i].blocks
        return [_Piece(b, a) for b, a in zip(blocks, self.program.views[i])]

    def node(self, k: int, node: Expression) -> None:
        program = self.program
        operands = program.graph.operands[k]
        program.symmetric.append(_is_symmetric(node, operands, program.symmetric, program.graph))
        blocks = program.blocks.sparsities[k].blocks
        if node.kind == "tprod":
            # a product equal to an earlier one, or to its transpose
            key = _tprod_key(node.op_parameters, operands, program.symmetric, program.graph)
            j = self.products.get(key)
            if j is not None and program.blocks.sparsities[j].blocks == blocks:
                program.views.append(list(program.views[j]))
                program.equal_nodes += 1
                return
            self.products.setdefault(key, k)
            if len(node.shape) == 2:
                swap = {1: 2, 2: 1}
                labels = tuple(
                    tuple(swap.get(a, a) for a in labels) for labels in node.op_parameters
                )
                j = self.products.get(
                    _tprod_key(labels, operands, program.symmetric, program.graph)
                )
                if j is not None and j != k:
                    plans = self.transposed(node, blocks, self.pieces(j))
                    if plans is not None:
                        program.transposed_nodes += 1
                        program.views.append(
                            [
                                self.store(k, b, block, plan)
                                for b, (block, plan) in enumerate(zip(blocks, plans))
                            ]
                        )
                        return
        try:
            if node.kind in _FACTORIZATION_KINDS:
                raise _Fallback("factorization")
            plans = self.rule(k, node, [self.pieces(i) for i in operands])
        except _Fallback as reason:
            program.reasons[f"{node.kind}: {reason}"] += 1
            self.scalar(k)
            return
        if program.symmetric[k]:
            for b, block in enumerate(blocks):
                if isinstance(plans[b], list):
                    triangular = _lower_triangle(plans[b], block)  # type: ignore[arg-type]
                    if triangular is not None:
                        plans[b] = triangular
                        program.triangular_blocks += 1
        lower = [program.symmetric[k] and _strictly_lower(block) for block in blocks]
        views: list[Access | None] = [None] * len(blocks)
        for b, (block, plan) in enumerate(zip(blocks, plans)):
            if not lower[b]:
                views[b] = self.store(k, b, block, plan)
        if any(lower):
            # a symmetric node: its strictly lower blocks are the others transposed
            sources = [_Piece(block, view) for block, view in zip(blocks, views) if view]
            for b, block in enumerate(blocks):
                if lower[b]:
                    mirrored = self.transposed(node, (block,), sources)
                    if mirrored is None:
                        plan = plans[b]  # the mirror is not all in the other blocks
                    else:
                        (plan,) = mirrored
                        program.mirrored_blocks += 1
                    views[b] = self.store(k, b, block, plan)
        program.views.append([view for view in views if view is not None])

    def store(self, k: int, b: int, block: AffineBlock, plan: Access | list) -> Access:
        """The access of a block: its view, or the storage of its steps."""
        return plan if isinstance(plan, Access) else self.commit(k, b, block, plan)

    def transposed(
        self, node: Expression, blocks: tuple[AffineBlock, ...], sources: list[_Piece]
    ) -> list[Access | list] | None:
        """The plans of blocks read from the transposed source blocks (views, or copies), or None
        if a block is not all in them."""
        contributions = self.unary(sources, lambda f: f[::-1])
        try:
            plans = self.assemble(node, blocks, contributions, "view")
        except _Fallback:
            return None
        for block, plan in zip(blocks, plans):
            if isinstance(plan, list) and sum(i.size for i in plan) != block.size:
                return None
        return plans

    def commit(self, k: int, b: int, block: AffineBlock, steps: list[BlockInstruction]) -> Access:
        """Store a block computed by some steps, or find a block computed by the same ones."""
        box = box_strides(block.counts)
        if _uniform(steps, box, block.size):
            # every entry gets the same value: store it once, and read it with strides 0
            steps = [
                replace(
                    step,
                    counts=(),
                    target=Access(-1, 0, ()),
                    operands=tuple(Access(a.storage, a.offset, ()) for a in step.operands),
                )
                for step in steps
            ]
            self.program.uniform_blocks += 1
            view = self.commit(k, b, AffineBlock(()), steps)
            return Access(view.storage, 0, (0,) * len(block.counts))
        key = (block.size, tuple(steps))
        found = self.recipes.get(key)
        if found is not None:
            self.program.shared_blocks += 1
            return Access(found, 0, box)
        storage = len(self.program.storages)
        self.program.storages.append(Storage(k, b, block.size))
        self.recipes[key] = storage
        for step in steps:
            target = replace(step.target, storage=storage)
            operands = tuple(
                replace(a, storage=storage) if a.storage < 0 else a for a in step.operands
            )
            self.program.instructions.append(
                replace(step, target=target, operands=operands, node=k)
            )
        return Access(storage, 0, box)

    def constant_storage(self, value: float) -> int:
        """A storage of one entry holding a constant."""
        step = BlockInstruction("load", value, (), Access(-1, 0, ()))
        block = AffineBlock(())
        key = (1, (step,))
        if key not in self.recipes:
            return self.commit(-1, 0, block, [step]).storage
        return self.recipes[key]

    def scalar(self, k: int) -> None:
        """The node by scalar instructions, in storages of its own."""
        program = self.program
        blocks = program.blocks.sparsities[k].blocks
        storages = []
        views = []
        for b, block in enumerate(blocks):
            storages.append(len(program.storages))
            program.storages.append(Storage(k, b, block.size))
            views.append(Access(storages[-1], 0, box_strides(block.counts)))
        operands = tuple(a for i in program.graph.operands[k] for a in program.views[i])
        program.instructions.append(
            BlockInstruction("scalar", (k, tuple(storages)), (), None, operands, node=k)
        )
        program.scalar_nodes.append(k)
        program.views.append(views)

    def rule(self, k: int, node: Expression, operands: list[list[_Piece]]) -> list[Access | list]:
        """The plan of each of node ``k``'s blocks: a view, or the steps that compute it.

        Raises:
            _Fallback: a node that no rule computes exactly.
        """
        kind = node.kind
        shape = node.shape
        blocks = self.program.blocks.sparsities[k].blocks
        if kind == "variable":
            strides = [math.prod(shape[a + 1 :]) for a in range(len(shape))]
            plans: list[Access | list] = []
            for block in blocks:
                offset = sum(s * t for s, t in zip(block.start, strides))
                steps = tuple(sum(s * t for s, t in zip(step, strides)) for step in block.steps)
                target = Access(-1, 0, box_strides(block.counts))
                parameters = (node.name, offset, steps)
                plans.append([BlockInstruction("set", parameters, block.counts, target)])
            return plans
        if kind == "constant":
            values = constant_array(node)
            plans = []
            for block in blocks:
                entries = values[tuple(block.subscripts())] if shape else values.reshape(1)
                target = Access(-1, 0, box_strides(block.counts))
                parameters = tuple(float(v) for v in entries)
                plans.append([BlockInstruction("load_array", parameters, block.counts, target)])
            return plans
        if kind in ("ones", "eye"):
            one = self.constant_storage(1.0)
            return [Access(one, 0, (0,) * len(block.counts)) for block in blocks]
        if kind == "zeros":
            return []
        if kind in _ALIAS_KINDS:
            return self.assemble(node, blocks, self.unary(operands[0], lambda f: f), "view")
        if kind == "reshape":
            old = node.operands[0].shape
            contributions = self.unary(
                operands[0], lambda f: [_linear(f, old)], linear=True, shape=old
            )
            return self.assemble(node, blocks, contributions, "view")
        if kind == "ctranspose":
            return self.assemble(node, blocks, self.unary(operands[0], lambda f: f[::-1]), "view")
        if kind == "cat":
            axis = node.parameters
            contributions = []
            offset = 0
            for pieces, operand in zip(operands, node.operands):

                def shifted(forms: list[Form], offset: int = offset) -> list[Form]:
                    forms = list(forms)
                    forms[axis] = (forms[axis][0] + offset, forms[axis][1])
                    return forms

                contributions += self.unary(pieces, shifted)
                offset += operand.shape[axis]
            return self.assemble(node, blocks, contributions, "view")
        if kind == "subsref":
            return self.assemble(node, blocks, self.subsref(node, operands[0]), "view")
        if kind == "vec2tensor":
            return self.assemble(node, blocks, self.vec2tensor(node, operands[0]), "view")
        if kind == "plus":
            contributions = []
            for pieces, sign in zip(operands, node.op_parameters):
                contributions += self.unary(pieces, lambda f: f, "product", sign)
            return self.assemble(node, blocks, contributions, "sum")
        if kind == "tprod":
            return self.assemble(node, blocks, self.tprod(node, operands), "sum")
        if kind == "rdivide":
            numerator, denominator = node.operands
            if not numerator.shape and denominator.shape:
                contributions = self.elementwise(operands, "div", output=1)
            else:
                contributions = self.elementwise(operands, "div", output=0)
            return self.assemble(node, blocks, contributions, "assign")
        if kind == "componentwise":
            name, parameters = node.parameters
            with np.errstate(all="ignore"):
                at_zero = float(function(name).numpy_function(np.zeros(()), *parameters))
            contributions = self.unary(operands[0], lambda f: f, "componentwise", node.parameters)
            fill = None if at_zero == 0 else at_zero
            return self.assemble(node, blocks, contributions, "assign", fill)
        if kind in ("min2", "max2"):
            dense = [_dense(o, x.shape) for o, x in zip(operands, node.operands)]
            if all(dense):
                contributions = self.elementwise(operands, kind[:3], output=0)
                return self.assemble(node, blocks, contributions, "assign")
            if any(not x.shape for x in node.operands):
                raise _Fallback("min2 or max2 of a scalar and a tensor with structural zeros")
            # a structural zero counts as 0 (scalarize's min0, max0): in each block, the
            # operand that does not cover it over a fill with 0, then the one that covers it
            # (or the one present) combined with it
            plans = []
            for block in blocks:
                parts = []
                for pieces in operands:
                    copies = self.unary(pieces, lambda f: f)
                    placed = self.placements(copies, block, shape)
                    written = sum(_written(p) for _, p in placed)
                    parts.append((pieces, written))
                order = sorted(range(2), key=lambda i: parts[i][1] == block.size)
                (first, first_written), (second, second_written) = (parts[i] for i in order)
                if first_written and second_written < block.size:
                    raise _Fallback("min2 or max2 of tensors that both miss entries of a block")
                copies = self.unary(first, lambda f: f)
                combined = self.unary(second, lambda f: f, kind[:3], None)
                plans += self.assemble(node, (block,), copies + combined, "combine", 0.0)
            return plans
        if kind == "norm2":
            contributions = self.unary(operands[0], lambda f: [], "sqr")
            return self.assemble(node, blocks, contributions, "reduce", 0.0)
        if kind == "norminf":
            contributions = self.unary(operands[0], lambda f: [], "max_abs")
            return self.assemble(node, blocks, contributions, "reduce", 0.0)
        if kind in ("min", "max", "any", "all"):
            axes = node.parameters
            operand_shape = node.operands[0].shape
            kept = [a for a in range(len(operand_shape)) if a not in axes]
            identity = {"min": math.inf, "max": -math.inf, "any": 0.0, "all": 1.0}[kind]
            contributions = self.unary(operands[0], lambda f: [f[a] for a in kept], kind)
            if kind == "any" or _dense(operands[0], operand_shape):
                return self.assemble(node, blocks, contributions, "reduce", identity)
            # a structural zero in a slice counts as 0: a placement that adds a whole slice
            # completes the entries it writes; the others, if all of them together add fewer
            # terms than a slice holds, leave their entries' slices incomplete, and also add a
            # 0 to them
            length = math.prod(operand_shape[a] for a in axes)
            zero = Access(self.constant_storage(0.0), 0, ())
            plans = []
            for block in blocks:
                placed = self.placements(contributions, block, shape)
                partial = [p for _, p in placed if _reduced(p) < length]
                if not partial:
                    plans += self.assemble(node, (block,), contributions, "reduce", identity)
                    continue
                if sum(_reduced(p) for p in partial) >= length:
                    raise _Fallback(f"{kind} of a tensor with slices completed by several blocks")
                fill = identity if len(partial) < len(placed) else 0.0
                [steps] = self.assemble(node, (block,), contributions, "reduce", fill)
                assert isinstance(steps, list)
                for p in partial:
                    moving = [(n, t) for n, t in zip(p.counts, p.target.strides) if t]
                    counts = tuple(n for n, _ in moving)
                    target = Access(-1, p.target.offset, tuple(t for _, t in moving))
                    operand = Access(zero.storage, 0, (0,) * len(counts))
                    steps.append(BlockInstruction(kind, 1, counts, target, (operand,), True))
                plans.append(steps)
            return plans
        if kind == "clp":
            x, dx = operands
            contributions = self.elementwise([x, dx], "clp", output=None)
            covered: Counter[_Piece] = Counter()
            target = _Piece(AffineBlock(()), Access(-1, 0, ()))
            for c in contributions:
                for p in _place_all(c, target, ()):
                    covered[c.pieces[1]] += math.prod(p.counts)
            zero: list[_Piece] = []
            for piece in dx:
                if covered[piece] == piece.block.size:
                    continue
                if covered[piece]:
                    raise _Fallback("clp where x misses some entries of a block of dx")
                # x is a structural zero over the whole piece
                if not zero:
                    zero.append(_Piece(AffineBlock(()), Access(self.constant_storage(0.0), 0, ())))
                contributions += self.elementwise([zero, [piece]], "clp", output=None)
            identity = float(np.finfo(float).max)
            return self.assemble(node, blocks, contributions, "reduce", identity)
        raise _Fallback(f"no rule for {kind}")

    def placements(
        self, contributions: list[_Contribution], block: AffineBlock, shape: tuple[int, ...]
    ) -> list[tuple[_Contribution, _Placement]]:
        """The placements of contributions in one output block of a node of ``shape``."""
        target = _Piece(block, Access(-1, 0, box_strides(block.counts)))
        placed = []
        for c in contributions:
            if _may_meet(c, block):
                placed += [(c, p) for p in _place_all(c, target, shape)]
        return placed

    def unary(
        self,
        pieces: list[_Piece],
        outputs: Callable[[list[Form]], list[Form]],
        type_: str = "product",
        parameters: Any = 1,
        linear: bool = False,
        shape: tuple[int, ...] = (),
    ) -> list[_Contribution]:
        """Contributions of one operand, block by block, with output subscripts that are
        functions of the operand's (or its linear index, with ``linear``, in the operand's
        ``shape``)."""

        def make(pieces: list[_Piece]) -> _Contribution:
            join = _Join()
            ids, forms, position = _piece_forms(join, pieces[0])
            storage = pieces[0].access.storage
            run = _linear_run(pieces[0], shape) if linear else None
            return _Contribution(
                pieces,
                make,
                join,
                outputs(forms),
                linear,
                [(storage, position)],
                type_,
                parameters,
                [ids],
                run,
            )

        return [make([piece]) for piece in pieces]

    def elementwise(
        self, operands: list[list[_Piece]], type_: str, output: int | None
    ) -> list[_Contribution]:
        """Contributions of operands of one shape (or scalars), joined entry by entry; the
        outputs are the subscripts of operand ``output`` (none if None)."""

        def make(pieces: list[_Piece]) -> _Contribution:
            join = _Join()
            reference: list[Form] | None = None
            positions = []
            piece_ids = []
            for piece in pieces:
                ids, forms, position = _piece_forms(join, piece)
                piece_ids.append(ids)
                positions.append((piece.access.storage, position))
                if not forms:
                    continue
                if reference is None:
                    reference = forms
                else:
                    for f, g in zip(forms, reference):
                        join.equal(f, g)
            outputs = [] if output is None or reference is None else reference
            return _Contribution(
                pieces, make, join, outputs, False, positions, type_, None, piece_ids
            )

        return [make(list(combination)) for combination in itertools.product(*operands)]

    def tprod(self, node: Expression, operands: list[list[_Piece]]) -> list[_Contribution]:
        def make(pieces: list[_Piece]) -> _Contribution:
            join = _Join()
            label_forms: dict[int, Form] = {}
            positions = []
            piece_ids = []
            for piece, labels in zip(pieces, node.op_parameters):
                ids, forms, position = _piece_forms(join, piece)
                piece_ids.append(ids)
                positions.append((piece.access.storage, position))
                for form, label in zip(forms, labels):
                    if label in label_forms:
                        join.equal(form, label_forms[label])
                    else:
                        label_forms[label] = form
            outputs = [label_forms[k + 1] for k in range(len(node.shape))]
            return _Contribution(
                pieces, make, join, outputs, False, positions, "product", 1, piece_ids
            )

        return [make(list(combination)) for combination in itertools.product(*operands)]

    def subsref(self, node: Expression, pieces: list[_Piece]) -> list[_Contribution]:
        pieces_by_axis = [_pieces(kept, 1) for kept in node.parameters]
        result = []
        for kept_pieces in itertools.product(*pieces_by_axis):

            def make(pieces: list[_Piece], kept_pieces: tuple = kept_pieces) -> _Contribution:
                join = _Join()
                piece_ids, forms, position = _piece_forms(join, pieces[0])
                outputs = []
                for axis, (offset, kept) in enumerate(kept_pieces):
                    ids = join.coordinates(kept.counts)
                    value = (kept.start[0], {k: s[0] for k, s in zip(ids, kept.steps) if s[0]})
                    join.equal(value, forms[axis])
                    outputs.append(
                        (offset, {k: math.prod(kept.counts[:i]) for i, k in enumerate(ids)})
                    )
                storage = pieces[0].access.storage
                return _Contribution(
                    pieces,
                    make,
                    join,
                    outputs,
                    False,
                    [(storage, position)],
                    "product",
                    1,
                    [piece_ids],
                )

            result += [make([piece]) for piece in pieces]
        return result

    def vec2tensor(self, node: Expression, pieces: list[_Piece]) -> list[_Contribution]:
        axis, new_dims, subscripts = node.parameters
        if subscripts and isinstance(subscripts[0], AffineBlock):
            placed_pieces = []
            offset = 0
            for piece in subscripts:
                placed_pieces.append((offset, piece))
                offset += piece.size
        else:
            placed_pieces = _pieces(subscripts, len(new_dims))
        result = []
        for offset, placed in placed_pieces:

            def make(
                pieces: list[_Piece], offset: int = offset, placed: AffineBlock = placed
            ) -> _Contribution:
                join = _Join()
                piece_ids, forms, position = _piece_forms(join, pieces[0])
                ids = join.coordinates(placed.counts)
                where = {k: math.prod(placed.counts[:i]) for i, k in enumerate(ids)}
                join.equal((offset, where), forms[axis])
                new = [
                    (placed.start[d], {k: s[d] for k, s in zip(ids, placed.steps) if s[d]})
                    for d in range(len(new_dims))
                ]
                outputs = forms[:axis] + new + forms[axis + 1 :]
                storage = pieces[0].access.storage
                return _Contribution(
                    pieces,
                    make,
                    join,
                    outputs,
                    False,
                    [(storage, position)],
                    "product",
                    1,
                    [piece_ids],
                )

            result += [make([piece]) for piece in pieces]
        return result

    def assemble(
        self,
        node: Expression,
        blocks: tuple[AffineBlock, ...],
        contributions: list[_Contribution],
        mode: str,
        fill: float | None = None,
    ) -> list[Access | list]:
        """The plan of each output block from the contributions.

        Args:
            node (Expression): the node.
            blocks (tuple[AffineBlock, ...]): its blocks.
            contributions (list[_Contribution]): the contributions.
            mode (str): ``view`` (each entry from one operand entry: a view when one operand
                block covers the output block, else copies), ``sum`` (a copy or a fill with 0,
                then accumulations), ``assign`` (a fill with ``fill`` if given, then
                assignments), ``reduce`` (a fill with ``fill``, then accumulations),
                ``combine`` (a fill with ``fill``, the copies, then the other contributions
                accumulated).
            fill (float | None): the fill value.

        Returns:
            list[Access | list]: a view, or the steps, of each block.
        """
        plans: list[Access | list] = []
        for block in blocks:
            box = box_strides(block.counts)
            placements = self.placements(contributions, block, node.shape)
            fill_step = BlockInstruction("load", fill, block.counts, Access(-1, 0, box))

            def step(c: _Contribution, p: _Placement, accumulate: bool) -> BlockInstruction:
                return BlockInstruction(
                    c.type, c.parameters, p.counts, p.target, p.operands, accumulate
                )

            if mode == "view":
                if len(placements) == 1 and placements[0][1].view is not None:
                    plans.append(placements[0][1].view)
                else:
                    plans.append([step(c, p, False) for c, p in placements])
            elif mode == "sum":
                first = next((i for i, (_, p) in enumerate(placements) if p.covers), None)
                if first is None:
                    fill_step = replace(fill_step, parameters=0.0)
                    steps = [fill_step] + [step(c, p, True) for c, p in placements]
                else:
                    rest = placements[:first] + placements[first + 1 :]
                    steps = [step(*placements[first], False)] + [step(c, p, True) for c, p in rest]
                plans.append(_fuse(steps))
            elif mode == "combine":
                copies = [step(c, p, False) for c, p in placements if c.type == "product"]
                rest = [step(c, p, True) for c, p in placements if c.type != "product"]
                plans.append([fill_step] + copies + rest)
            elif mode == "assign":
                steps = [step(c, p, False) for c, p in placements]
                plans.append(steps if fill is None else [fill_step] + steps)
            else:
                plans.append([fill_step] + [step(c, p, True) for c, p in placements])
        return plans


def _fuse(steps: list[BlockInstruction]) -> list[BlockInstruction]:
    """Steps of a sum with the ``product`` steps of the same loop (box and target) made one
    ``sum`` step, at the place of the first of them: one pass over the target instead of one
    per step."""
    loops: dict[tuple, list[BlockInstruction]] = {}
    for s in steps:
        if s.type == "product":
            loops.setdefault((s.counts, s.target, s.triangle), []).append(s)
    result = []
    for s in steps:
        if s.type != "product":
            result.append(s)
            continue
        same = loops[(s.counts, s.target, s.triangle)]
        if s is not same[0]:
            continue
        if len(same) == 1:
            result.append(s)
            continue
        terms = tuple((t.parameters, len(t.operands)) for t in same)
        operands = tuple(a for t in same for a in t.operands)
        result.append(replace(s, type="sum", parameters=terms, operands=operands))
    return result


def _written(placement: _Placement) -> int:
    """The number of output entries a placement writes (its loops that move the target)."""
    return math.prod(n for n, s in zip(placement.counts, placement.target.strides) if s)


def _reduced(placement: _Placement) -> int:
    """The number of terms a placement adds to each output entry it writes (its loops that do
    not move the target)."""
    return math.prod(n for n, s in zip(placement.counts, placement.target.strides) if not s)


def _ravel_block(block: AffineBlock, shape: tuple[int, ...]) -> np.ndarray:
    """The linear indices of a block's entries in a tensor of ``shape``."""
    if not shape:
        return np.zeros(1, dtype=np.int64)
    return np.ravel_multi_index(tuple(block.subscripts()), shape)


def _strictly_lower(block: AffineBlock) -> bool:
    """Whether every entry of a block of a matrix has row > column."""
    if block.ndim != 2:
        return False
    low, _ = _form_bounds(
        (
            block.start[0] - block.start[1],
            {i: step[0] - step[1] for i, step in enumerate(block.steps)},
        ),
        dict(enumerate(block.counts)),
    )
    return low > 0


def _uniform(steps: list[BlockInstruction], box: tuple[int, ...], size: int) -> bool:
    """Whether steps give every entry of a block the same value: each loops over the whole block
    once (``size`` entries), and reads its operands at one position."""
    for step in steps:
        target = step.target
        if (
            step.type in ("set", "load_array")
            or step.triangle is not None
            or target is None
            or target.offset != 0
            or sorted(s for s, n in zip(target.strides, step.counts) if n > 1)
            != sorted(s for s in box if s)
            or len(step.counts) != len(box)
            or step.size != size
            or any(a.storage < 0 or any(a.strides) for a in step.operands)
        ):
            return False
    return bool(box)


def _tprod_key(
    labels: tuple[tuple[int, ...], ...], operands: list[int], symmetric: list[bool], graph: Graph
) -> tuple:
    """A key of a ``tprod`` equal for products equal by construction: a diagonal operand
    ``diag(v)`` read as ``v`` with its two labels made one, the operands in a canonical order,
    a symmetric operand's two labels in either order, the summed labels renamed (the smallest
    key over these choices)."""
    operands = list(operands)
    labels = tuple(labels)
    for position, i in enumerate(operands):
        label = labels[position]
        if len(label) != 2 or not _is_diagonal(i, graph):
            continue
        a, b = label
        if a > 0 and b > 0:
            continue
        old, new = (a, b) if a < 0 else (b, a)  # a summed label becomes the other one
        labels = tuple(tuple(new if x == old else x for x in lab) for lab in labels)
        labels = labels[:position] + ((new,),) + labels[position + 1 :]
        operands[position] = graph.operands[i][0]
    choices = []
    for i, label in zip(operands, labels):
        options = [label]
        if len(label) == 2 and symmetric[i] and label[0] != label[1]:
            options.append(label[::-1])
        choices.append(options)
    best: tuple | None = None
    for chosen in itertools.product(*choices):
        terms = sorted(zip(operands, chosen), key=lambda t: (t[0], tuple(max(a, 0) for a in t[1])))
        rename: dict[int, int] = {}
        key = []
        for i, label in terms:
            renamed = []
            for a in label:
                if a < 0:
                    a = rename.setdefault(a, -1 - len(rename))
                renamed.append(a)
            key.append((i, tuple(renamed)))
        candidate = tuple(key)
        if best is None or candidate < best:
            best = candidate
    assert best is not None
    return best


def _is_diagonal(i: int, graph: Graph) -> bool:
    """Whether node ``i`` is ``diag(v)``: a vector's entries on a square matrix's diagonal."""
    node = graph.nodes[i]
    if node.kind != "vec2tensor" or len(node.shape) != 2:
        return False
    operand = graph.nodes[graph.operands[i][0]]
    _, _, subscripts = node.parameters
    n = node.shape[0]
    return (
        operand.shape == (n,)
        and node.shape == (n, n)
        and subscripts == (AffineBlock((0, 0), ((1, 1),), (n,)),)
    )


def _lower_triangle(
    steps: list[BlockInstruction], block: AffineBlock
) -> list[BlockInstruction] | None:
    """The steps of a square block on the diagonal of a symmetric node restricted to its lower
    triangle, followed by a copy of it to the upper triangle; None if the block or a step does
    not have that form (each step must loop over the block's row and column coordinates, over
    the whole block)."""
    if block.ndim != 2 or len(block.counts) != 2 or block.start[0] != block.start[1]:
        return None
    n = block.counts[0]
    if block.counts[1] != n or n < 2:
        return None
    box = box_strides(block.counts)
    if (
        block.steps[0][0] == 0
        and block.steps[1][1] == 0
        and block.steps[0][1] == block.steps[1][0] > 0
    ):
        row, column = box[1], box[0]  # coordinate 0 moves the column
    elif (
        block.steps[0][1] == 0
        and block.steps[1][0] == 0
        and block.steps[0][0] == block.steps[1][1] > 0
    ):
        row, column = box[0], box[1]
    else:
        return None
    result = []
    for step in steps:
        target = step.target
        if (
            target is None
            or target.offset != 0
            or step.triangle is not None
            or step.type in ("set", "load_array")  # loads list every entry
        ):
            return None
        strides = target.strides
        moving = [a for a, s in enumerate(strides) if s]
        if sorted(strides[a] for a in moving) != sorted((row, column)):
            return None
        i = strides.index(row)
        j = strides.index(column)
        result.append(replace(step, triangle=(i, j, 0)))  # column <= row
    mirror = BlockInstruction(
        "product",
        1,
        (n, n),
        Access(-1, 0, (row, column)),
        (Access(-1, 0, (column, row)),),
        triangle=(1, 0, -1),  # the target's row < its column: read the lower triangle
    )
    return result + [mirror]


def _is_symmetric(
    node: Expression, operands: list[int], symmetric: list[bool], graph: Graph
) -> bool:
    """Whether a node's value is a symmetric matrix, from rules on its kind and its operands'
    marks (values equal by construction, not by checking them):

    - ``eye``, ``zeros``, a constant with symmetric values, a diagonal (``vec2tensor`` of one
      coordinate that moves both subscripts by the same step from the diagonal);
    - ``ctranspose``, the aliases, ``componentwise``, ``subsref`` with the same subscripts on both
      axes, of a symmetric matrix; ``rdivide``, ``min2``, ``max2`` of symmetric matrices or
      scalars;
    - ``plus`` of symmetric matrices and of pairs ``X`` and ``X'`` with the same sign;
    - ``tprod`` that is its own transpose: a permutation of equal operands, with the output
      labels 1 and 2 swapped and the summed labels renamed, gives the same product, a
      symmetric operand being allowed its labels in either order (``A' A``, ``A' D A``,
      ``x x'``);
    - ``cat`` of a block matrix (a ``cat`` along axis 0 of ``cat`` along axis 1) whose diagonal
      blocks are symmetric and whose block ``(j, i)`` is block ``(i, j)`` transposed.

    Args:
        node (Expression): the node.
        operands (list[int]): its operands' positions in the graph.
        symmetric (list[bool]): the marks of the nodes before it.
        graph (Graph): the graph.

    Returns:
        bool: the mark.
    """
    shape = node.shape
    if len(shape) != 2 or shape[0] != shape[1]:
        return False
    kind = node.kind

    def mark(i: int) -> bool:
        return symmetric[i] or not graph.nodes[i].shape

    def transposes(i: int, j: int) -> bool:
        return (graph.nodes[j].kind == "ctranspose" and graph.operands[j] == [i]) or (
            graph.nodes[i].kind == "ctranspose" and graph.operands[i] == [j]
        )

    if kind in ("eye", "zeros"):
        return True
    if kind == "constant":
        values = constant_array(node)
        return bool(np.array_equal(values, values.T))
    if kind in _ALIAS_KINDS or kind in ("ctranspose", "componentwise"):
        return symmetric[operands[0]]
    if kind in ("rdivide", "min2", "max2"):
        return all(mark(i) for i in operands)
    if kind == "subsref":
        rows, columns = node.parameters
        return symmetric[operands[0]] and rows == columns
    if kind == "vec2tensor":
        _, _, subscripts = node.parameters
        return (
            len(graph.nodes[operands[0]].shape) == 1
            and len(subscripts) == 1
            and isinstance(subscripts[0], AffineBlock)
            and subscripts[0].start[0] == subscripts[0].start[1]
            and all(step[0] == step[1] for step in subscripts[0].steps)
        )
    if kind == "plus":
        pending = [(i, sign) for i, sign in zip(operands, node.op_parameters) if not symmetric[i]]
        while pending:
            i, sign = pending.pop()
            partner = next(
                (n for n, (j, s) in enumerate(pending) if s == sign and transposes(i, j)), None
            )
            if partner is None:
                return False
            pending.pop(partner)
        return True
    if kind == "tprod":
        return _tprod_symmetric(node.op_parameters, operands, symmetric)
    if kind == "cat" and node.parameters == 0:
        rows = []
        for i in operands:
            row = graph.nodes[i]
            if row.kind == "cat" and row.parameters == 1:
                rows.append(graph.operands[i])
            else:
                rows.append([i])
        heights = [graph.nodes[r[0]].shape[0] for r in rows]
        for r in rows:
            if [graph.nodes[i].shape[1] for i in r] != heights:
                return False
        for a, row in enumerate(rows):
            for b, i in enumerate(row):
                j = rows[b][a]
                if a == b and not symmetric[i]:
                    return False
                both_zero = graph.nodes[i].kind == "zeros" and graph.nodes[j].kind == "zeros"
                if a != b and not (both_zero or transposes(i, j)):
                    return False
        return True
    return False


def _tprod_symmetric(
    labels: tuple[tuple[int, ...], ...], operands: list[int], symmetric: list[bool]
) -> bool:
    """Whether a ``tprod`` with output labels 1 and 2 equals its transpose (see
    :func:`_is_symmetric`)."""
    if len(operands) > 5:
        return False
    for permutation in itertools.permutations(range(len(operands))):
        rename: dict[int, int] | None = {1: 2, 2: 1}
        for i, j in enumerate(permutation):
            if operands[i] != operands[j]:
                rename = None
                break
            options = [labels[j]]
            if len(labels[i]) == 2 and symmetric[operands[i]]:
                options.append(labels[j][::-1])
            assert rename is not None
            for target in options:
                trial = _extend_renaming(rename, labels[i], target)
                if trial is not None:
                    rename = trial
                    break
            else:
                rename = None
                break
        if rename is not None:
            return True
    return False


def _extend_renaming(
    rename: dict[int, int], source: tuple[int, ...], target: tuple[int, ...]
) -> dict[int, int] | None:
    """The renaming of labels extended so that it maps ``source`` to ``target`` (output labels
    are fixed by the initial renaming; summed labels map one to one), if it can be."""
    result = dict(rename)
    for a, b in zip(source, target):
        if a in result:
            if result[a] != b:
                return None
        elif a < 0 and b < 0 and b not in result.values():
            result[a] = b
        else:
            return None
    return result


def _dense(pieces: list[_Piece], shape: tuple[int, ...]) -> bool:
    return sum(p.block.size for p in pieces) == math.prod(shape)


class ScalarNodesWarning(UserWarning):
    """Some nodes have no block rule for their sparsity and are written as scalar instructions,
    one per entry (:func:`warn_scalar_nodes`)."""


# nodes that are scalar by design: the factorizations and the solves and functions that use them
FACTORIZATION_KINDS = ("ldl", "lu", "mldivide", "mrdivide", "inv", "det", "logdet", "traceinv")


def scalar_fallbacks(program: BlockProgram) -> dict[str, int]:
    """The nodes left to scalar instructions for lack of a block rule (the factorizations, scalar
    by design, left out), by ``"kind: reason"``.

    Args:
        program (BlockProgram): the program.

    Returns:
        dict[str, int]: the number of nodes of each kind and reason.
    """
    return {
        reason: count
        for reason, count in program.reasons.items()
        if not reason.endswith(": factorization") and not reason.startswith(FACTORIZATION_KINDS)
    }


def warn_scalar_nodes(program: BlockProgram) -> None:
    """Warn (:class:`ScalarNodesWarning`) when nodes outside the factorizations are left to
    scalar instructions: the results are right, but their code is larger and takes longer to
    build, and it grows with the problem's sizes.

    Args:
        program (BlockProgram): the program.
    """
    fallbacks = scalar_fallbacks(program)
    if not fallbacks:
        return
    listed = "; ".join(f"{reason} ({count})" for reason, count in sorted(fallbacks.items()))
    warnings.warn(
        f"c-blocks: {sum(fallbacks.values())} node(s) have no block rule and are written as "
        f"scalar instructions, one per entry (the results are right, but the code is larger and "
        f"slower to build): {listed}",
        ScalarNodesWarning,
        stacklevel=2,
    )


def block_instructions(code: CSparse | Graph, blocks: BlockResult | None = None) -> BlockProgram:
    """The block instructions of every node.

    Args:
        code (CSparse | Graph): a computation, or its graph.
        blocks (BlockResult | None): the blocks of its nodes, if already computed (by
            :func:`~pytenscalc.codegen.core.blocks.block_sparsities`).

    Returns:
        BlockProgram: the program.
    """
    graph = code.graph() if isinstance(code, CSparse) else code
    if blocks is None:
        blocks = block_sparsities(graph)
    builder = _Builder(graph, blocks)
    for k, node in enumerate(graph.nodes):
        builder.node(k, node)
    _compute_in_place(builder.program)
    _remove_dead_fills(builder.program)
    _merge_componentwise(builder.program)
    return builder.program


def _remove_dead_fills(program: BlockProgram) -> None:
    """Remove the ``load`` steps whose entries are all overwritten before being read (in place in
    ``program``).

    A node fills its storage with its value at the operands' structural zeros (``cos(0) = 1``),
    then computes the entries its operands have; when the operands have every entry, the fill is
    dead. A ``load`` goes when the next instruction that touches its storage (reads or writes it)
    writes exactly the same entries (same target access and box, no accumulation, no triangle)
    without reading the storage.

    Args:
        program (BlockProgram): the program.
    """
    instructions = program.instructions
    dead: set[int] = set()
    for index, fill in enumerate(instructions):
        if fill.type != "load" or fill.accumulate or fill.triangle is not None:
            continue
        storage = fill.target.storage
        for later in instructions[index + 1 :]:
            if later.type == "scalar":  # reads its operands through their views: keep the fill
                break
            reads = any(operand.storage == storage for operand in later.operands)
            writes = later.target is not None and later.target.storage == storage
            if not reads and not writes:
                continue
            if (
                writes
                and not reads
                and not later.accumulate
                and later.triangle is None
                and later.target == fill.target
                and later.counts == fill.counts
            ):
                dead.add(index)
            break
    program.instructions = [i for j, i in enumerate(instructions) if j not in dead]
    program.dead_fills = len(dead)


def _run(instruction: BlockInstruction, storages: list[Storage]) -> tuple[int, int, int] | None:
    """The operand run of a ``componentwise`` step that :func:`_merge_componentwise` can merge.

    The step must read one operand along a single loop coordinate with a positive stride, and
    write every entry of its own storage once, in order.

    Returns:
        tuple[int, int, int] | None: ``(first, stride, count)`` of the operand's positions, or
        None when the step does not qualify.
    """
    if (
        instruction.type != "componentwise"
        or instruction.accumulate
        or instruction.triangle is not None
        or len(instruction.operands) != 1
        or instruction.target is None
    ):
        return None
    moving = [a for a, n in enumerate(instruction.counts) if n > 1]
    if len(moving) != 1:
        return None
    axis = moving[0]
    count = instruction.counts[axis]
    target = instruction.target
    operand = instruction.operands[0]
    if (
        target.offset != 0
        or target.strides[axis] != 1
        or storages[target.storage].size != count
        or operand.strides[axis] <= 0
    ):
        return None
    return operand.offset, operand.strides[axis], count


def _merge_componentwise(program: BlockProgram) -> None:
    """Merge the ``componentwise`` steps of one function whose operand runs overlap or touch
    (in place in ``program``).

    Shifted slices of one tensor, such as ``sin(x[2, 1:])`` and ``sin(x[2, :-1])``, read runs of
    one storage that share all but one entry; computed apart, each shared entry is evaluated
    twice. Two steps of the same function and parameters, reading one storage with the same
    stride, whose runs overlap or are adjacent, become one step over the union of the runs, at
    the place of the earlier step. It writes the earlier step's storage, which grows to the
    union's size; every access to either step's storage (instructions and views) moves to its
    entries in the union, and the later step's storage keeps no memory (its size becomes 0).
    The merge requires that no instruction between the two steps writes the operand's storage,
    and that no other instruction writes either step's storage. Repeated until no pair merges.

    Args:
        program (BlockProgram): the program.
    """
    instructions = program.instructions
    storages = program.storages
    scalar_storages = {
        storage for i in instructions if i.type == "scalar" for storage in i.parameters[1]
    }
    writers = Counter(i.target.storage for i in instructions if i.target is not None)
    merged = 0
    changed = True
    while changed:
        changed = False
        candidates = [
            (index, run)
            for index, instruction in enumerate(instructions)
            if (run := _run(instruction, storages)) is not None
            and writers[instruction.target.storage] == 1
            and instruction.target.storage not in scalar_storages
        ]
        for (first, run_a), (second, run_b) in itertools.combinations(candidates, 2):
            a = instructions[first]
            b = instructions[second]
            source = a.operands[0].storage
            if (
                a.parameters != b.parameters
                or b.operands[0].storage != source
                or run_a[1] != run_b[1]
                or (run_b[0] - run_a[0]) % run_a[1] != 0
            ):
                continue
            stride = run_a[1]
            start_a, start_b = run_a[0], run_b[0]
            end_a = start_a + stride * run_a[2]  # one stride past the last position
            end_b = start_b + stride * run_b[2]
            if max(start_a, start_b) > min(end_a, end_b):  # neither overlap nor touch
                continue
            low = min(start_a, start_b)
            end = max(end_a, end_b)
            count = (end - low) // stride
            if any(
                i.target is not None
                and i.target.storage == source
                and _overlaps(i.target, i.counts, low, end - low)
                for i in instructions[first + 1 : second]
            ):
                continue
            kept = a.target.storage
            dropped = b.target.storage
            shift_a = (start_a - low) // stride
            shift_b = (start_b - low) // stride

            def rename(
                access: Access,
                kept: int = kept,
                dropped: int = dropped,
                shift_a: int = shift_a,
                shift_b: int = shift_b,
            ) -> Access:
                if access.storage == kept:
                    return Access(kept, access.offset + shift_a, access.strides)
                if access.storage == dropped:
                    return Access(kept, access.offset + shift_b, access.strides)
                return access

            axis = next(i for i, n in enumerate(a.counts) if n > 1)
            counts = tuple(count if i == axis else n for i, n in enumerate(a.counts))
            operand = a.operands[0]
            union = replace(
                a,
                counts=counts,
                target=a.target,
                operands=(Access(source, low, operand.strides),),
            )
            rest = []
            for j, i in enumerate(instructions):
                if j == second:
                    continue
                if j == first:
                    rest.append(union)
                    continue
                new_target = None if i.target is None else rename(i.target)
                new_operands = tuple(rename(x) for x in i.operands)
                if new_target != i.target or new_operands != i.operands:
                    i = replace(i, target=new_target, operands=new_operands)
                rest.append(i)
            instructions[:] = rest
            program.views = [[rename(x) for x in views] for views in program.views]
            old_kept = storages[kept]
            storages[kept] = Storage(old_kept.node, old_kept.block, count)
            old_dropped = storages[dropped]
            storages[dropped] = Storage(old_dropped.node, old_dropped.block, 0)
            writers[dropped] = 0
            merged += 1
            changed = True
            break
    program.merged_componentwise = merged


def _compute_in_place(program: BlockProgram) -> None:
    """Remove the copies of a whole storage into a contiguous run of another, computing the
    copied storage in place there (in place in ``program``).

    A ``cat`` (or another node that only moves entries) copies its operands' blocks into its own
    when one output block holds several operand blocks. When a copy reads every entry of its
    source storage once, in its box order, and writes them with the same strides (the target
    positions are the source positions shifted), and no other instruction writes that run of the
    target, the source's entries can live in the target: every access to the source becomes the
    same access to the target, shifted, the copy goes, and the source keeps no memory of its own
    (its size becomes 0). Storages of ``scalar`` nodes are left alone (their instructions write
    the node's own storages).

    Args:
        program (BlockProgram): the program.
    """
    instructions = program.instructions
    scalar_storages = {
        storage for i in instructions if i.type == "scalar" for storage in i.parameters[1]
    }
    removed: set[int] = set()
    moved = 0
    for index in range(len(instructions)):
        copy = instructions[index]
        if not _is_whole_copy(copy, program.storages):
            continue
        source = copy.operands[0].storage
        target = copy.target.storage
        if source in scalar_storages or target in scalar_storages or source == target:
            continue
        shift = copy.target.offset
        size = program.storages[source].size
        others = [
            i
            for j, i in enumerate(instructions)
            if j != index
            and j not in removed
            and i.target is not None
            and i.target.storage == target
        ]
        if any(_overlaps(i.target, i.counts, shift, size) for i in others):
            continue
        copied_elsewhere = any(
            j != index
            and j not in removed
            and i.type != "scalar"
            and _is_copy(i)
            and i.operands[0].storage == source
            for j, i in enumerate(instructions)
        )
        if copied_elsewhere:
            continue

        def rename(
            access: Access, source: int = source, target: int = target, shift: int = shift
        ) -> Access:
            if access.storage != source:
                return access
            return Access(target, access.offset + shift, access.strides)

        removed.add(index)
        for j, i in enumerate(instructions):
            if j in removed:
                continue
            new_target = None if i.target is None else rename(i.target)
            new_operands = tuple(rename(a) for a in i.operands)
            if new_target != i.target or new_operands != i.operands:
                instructions[j] = replace(i, target=new_target, operands=new_operands)
        program.views = [[rename(a) for a in views] for views in program.views]
        old = program.storages[source]
        program.storages[source] = Storage(old.node, old.block, 0)
        moved += 1
    program.instructions = [i for j, i in enumerate(instructions) if j not in removed]
    program.in_place_copies = moved


def _is_copy(instruction: BlockInstruction) -> bool:
    """Whether an instruction only copies one operand's entries."""
    return (
        instruction.type == "product"
        and len(instruction.operands) == 1
        and instruction.parameters == 1
        and not instruction.accumulate
        and instruction.triangle is None
    )


def _is_whole_copy(instruction: BlockInstruction, storages: list[Storage]) -> bool:
    """Whether a copy reads every entry of its source once, in box order, and writes them with
    the same strides (its target positions are the source positions shifted)."""
    if instruction.type == "scalar" or not _is_copy(instruction):
        return False
    operand = instruction.operands[0]
    target = instruction.target
    assert target is not None
    if operand.offset != 0 or storages[operand.storage].size != math.prod(instruction.counts):
        return False
    box = box_strides(instruction.counts)
    moving = [a for a, n in enumerate(instruction.counts) if n > 1]
    return all(operand.strides[a] == box[a] and target.strides[a] == box[a] for a in moving)


def _overlaps(access: Access, counts: tuple[int, ...], start: int, size: int) -> bool:
    """Whether the positions of an access may fall in ``start <= p < start + size`` (from the
    range of its positions)."""
    low = access.offset + sum(min(0, s * (n - 1)) for s, n in zip(access.strides, counts))
    high = access.offset + sum(max(0, s * (n - 1)) for s, n in zip(access.strides, counts))
    return low < start + size and start <= high


# ----------------------------------------------------------------------
# expansion into scalar instructions (for tests: the cost grows with the sizes)
# ----------------------------------------------------------------------


def _grid(counts: tuple[int, ...]) -> np.ndarray:
    """Coordinates of the points of a box, in box order; shape: (len(counts), prod(counts))."""
    if not counts:
        return np.zeros((0, 1), dtype=np.int64)
    return np.indices(counts[::-1]).reshape(len(counts), -1)[::-1].astype(np.int64)


def _positions(access: Access, grid: np.ndarray) -> np.ndarray:
    """Positions of an access at the points of a grid; shape: (grid.shape[1],)."""
    strides = np.array(access.strides, dtype=np.int64).reshape(1, -1)
    return (access.offset + strides @ grid).reshape(-1)


def expand(
    program: BlockProgram,
    merge: bool = True,
    counts: Counter[str] | None = None,
    storage_ids: list[np.ndarray] | None = None,
) -> tuple[InstructionTable, list[Sparsity]]:
    """Scalar instructions that compute the program's values, and each node's nonzeros.

    Args:
        program (BlockProgram): the program.
        merge (bool): store identical scalar instructions once, as ``scalarize`` does.
        counts (Counter[str] | None): if given, receives the number of scalar instructions
            added by the loop nests (``scalar`` nodes excluded), by type, and their arithmetic
            operations (:func:`operations`), as ``"operations"``.
        storage_ids (list[np.ndarray] | None): if given, receives the instruction of each entry
            of each storage (-1 for none), one array per storage.

    Returns:
        tuple[InstructionTable, list[Sparsity]]: the instructions, and the sparsity of each node
        of the graph, with the instruction of each nonzero.
    """
    table = InstructionTable(merge)
    zero = table.add("load", 0.0)
    ids = [np.full(s.size, -1, dtype=np.int64) for s in program.storages]
    if storage_ids is not None:
        storage_ids[:] = ids
    graph = program.graph
    found: dict[int, Sparsity] = {}

    def sparsity(i: int) -> Sparsity:
        if i not in found:
            shape = graph.nodes[i].shape
            indices = []
            instructions = []
            blocks = program.blocks.sparsities[i].blocks
            for block, view in zip(blocks, program.views[i]):
                subscripts = block.subscripts()
                if shape:
                    indices.append(np.ravel_multi_index(tuple(subscripts), shape))
                else:
                    indices.append(np.zeros(1, dtype=np.int64))
                instructions.append(ids[view.storage][_positions(view, _grid(block.counts))])
            empty = [np.zeros(0, dtype=np.int64)]
            found[i] = _sparsity(
                shape, np.concatenate(indices + empty), np.concatenate(instructions + empty)
            )
        return found[i]

    for instruction in program.instructions:
        if instruction.type == "scalar":
            k, storages = instruction.parameters
            args = [sparsity(i) for i in graph.operands[k]]
            result = _scalarize_node(graph.nodes[k], args, table)
            found[k] = result
            shape = graph.nodes[k].shape
            blocks = program.blocks.sparsities[k].blocks
            if (
                graph.nodes[k].kind in ("ldl", "lu", "lu_sym")
                and len(blocks)
                and not np.array_equal(
                    result.indices,
                    np.sort(np.concatenate([_ravel_block(block, shape) for block in blocks])),
                )
            ):
                # the ordering of a factorization depends on which entries are equal
                # instructions, not known to the blocks of step 2: the factor keeps its own
                # pattern, read only by the scalar nodes that use it
                continue
            for block, storage in zip(blocks, storages):
                linear = (
                    np.ravel_multi_index(tuple(block.subscripts()), shape)
                    if shape
                    else np.zeros(1, dtype=np.int64)
                )
                where = np.searchsorted(result.indices, linear)
                if not np.array_equal(result.indices[where], linear):
                    raise RuntimeError("internal error: blocks of a scalar node do not match")
                ids[storage][:] = result.instructions[where]
            continue
        before = len(table)
        _expand_one(instruction, table, ids, zero)
        if counts is not None:
            counts.update(table.types[before:])
            counts["operations"] += operations(table, before)
    return table, [sparsity(i) for i in range(len(graph.nodes))]


def operations(table: InstructionTable, start: int = 0, end: int | None = None) -> int:
    """Number of arithmetic operations of some scalar instructions (``set`` and ``load``
    excluded): a ``sumprod`` of ``t`` terms of ``f`` factors is ``t (f - 1)`` products and
    ``t - 1`` sums, a ``sum`` of ``n`` operands ``n - 1`` sums (a sign change if ``n`` is 1),
    and so on.

    Args:
        table (InstructionTable): the instructions.
        start (int): the first one counted.
        end (int | None): the end of the range counted (None for all).

    Returns:
        int: the count.
    """
    total = 0
    stop = len(table) if end is None else end
    for type_, parameters, operands in zip(
        table.types[start:stop], table.parameters[start:stop], table.operands[start:stop]
    ):
        n = len(operands)
        if type_ in ("set", "load", "opaque"):
            continue
        if type_ == "sumprod":
            factors, terms = parameters
            total += terms * (factors - 1) + terms - 1
        elif type_ in ("sum", "min", "max", "min0", "max0", "all", "any"):
            total += max(n - 1, 1)
        elif type_ in ("plus_sqr", "max_abs"):
            total += 2 * n - 1
        elif type_ in ("clp", "plus_minus_dot", "minus_dot", "plus_minus_dot_div", "minus_dot_div"):
            total += n
        else:
            total += 1
    return total


def deduplication(program: BlockProgram) -> dict[str, int]:
    """The arithmetic of the block instructions against that of ``scalarize``, and what the
    scalar de-duplication would still save on it (measured on their expansion: the cost grows
    with the sizes).

    Counts arithmetic operations (:func:`operations`) outside the factorizations and the other
    ``scalar`` nodes. The block instructions do more when they compute values that
    ``scalarize`` finds equal to others and stores once (the same products in two nodes, both
    halves of a symmetric matrix that is not marked, a value repeated along a coordinate), and
    when an entry is accumulated over several loop nests (one sum per loop nest instead of one
    sum of all the terms).

    Args:
        program (BlockProgram): the program.

    Returns:
        dict[str, int]: ``scalarize``: the operations of ``scalarize``; ``blocks``: those of the
        block instructions, expanded entry by entry; ``blocks merged``: the same with identical
        scalar instructions stored once; ``copies``: entries written by copies (loop nests that
        only move one operand's entries, no arithmetic).
    """
    graph = program.graph
    table = InstructionTable()
    sparsities: list[Sparsity] = []
    scalarize_count = 0
    for k, node in enumerate(graph.nodes):
        before = len(table)
        sparsities.append(_scalarize_node(node, [sparsities[i] for i in graph.operands[k]], table))
        if k not in program.scalar_nodes:
            scalarize_count += operations(table, before)
    result = {"scalarize": scalarize_count}
    for name, merge in (("blocks", False), ("blocks merged", True)):
        counts: Counter[str] = Counter()
        expand(program, merge, counts)
        result[name] = counts["operations"]
    result["copies"] = sum(
        i.size
        for i in program.instructions
        if i.type == "product" and len(i.operands) == 1 and i.parameters == 1
    )
    return result


def _expand_one(
    instruction: BlockInstruction, table: InstructionTable, ids: list[np.ndarray], zero: int
) -> None:
    """Scalar instructions of one loop nest."""
    type_ = instruction.type
    parameters = instruction.parameters
    grid = _grid(instruction.counts)
    if instruction.triangle is not None:
        i, j, d = instruction.triangle
        grid = grid[:, grid[j] <= grid[i] + d]
    target = instruction.target
    assert target is not None
    where = _positions(target, grid)
    stored = ids[target.storage]
    operands = np.array(
        [ids[a.storage][_positions(a, grid)] for a in instruction.operands], dtype=np.int64
    ).reshape(len(instruction.operands), grid.shape[1])  # shape: (operands, points)
    if np.any(operands < 0):
        raise RuntimeError(f"internal error: {type_} reads an entry not computed yet")
    if type_ == "set":
        name, offset, steps = parameters
        linear = _positions(Access(0, offset, steps), grid)
        stored[where] = [table.add("set", (name, int(i))) for i in linear]
        return
    if type_ == "load":
        stored[where] = table.add("load", parameters)
        return
    if type_ == "load_array":
        stored[where] = [table.add("load", v) for v in parameters]
        return
    if not instruction.accumulate:
        values = []
        for column in operands.T:
            values.append(_value(type_, parameters, [int(i) for i in column], table))
        stored[where] = values
        return
    order = np.argsort(where, kind="stable")
    keys = where[order]
    starts = np.concatenate([[0], np.flatnonzero(np.diff(keys)) + 1, [len(keys)]])
    for j in range(len(starts) - 1):
        points = order[starts[j] : starts[j + 1]]
        position = int(keys[starts[j]])
        terms = [[int(i) for i in operands[:, p]] for p in points]
        current = int(stored[position])
        if current < 0:
            raise RuntimeError("internal error: accumulation on an entry not computed yet")
        stored[position] = _accumulate(type_, parameters, current, terms, table, zero)


def _value(type_: str, parameters: Any, x: list[int], table: InstructionTable) -> int:
    """Scalar instruction of an assignment at one point."""
    if type_ == "product":
        value = x[0] if len(x) == 1 else table.add("sumprod", (len(x), 1), x)
        if parameters != 1:
            value = table.add("sum", (parameters,), (value,))
        return value
    if type_ == "sum":
        return _sum_terms(parameters, x, table)
    if type_ == "div":
        return table.add("div", None, x)
    if type_ == "componentwise":
        return table.add("componentwise", parameters, x)
    if type_ in ("min", "max"):
        return table.add(type_, None, x)
    raise NotImplementedError(f"assignment of {type_}")


def _accumulate(
    type_: str,
    parameters: Any,
    current: int,
    terms: list[list[int]],
    table: InstructionTable,
    zero: int,
) -> int:
    """Scalar instructions that combine an entry with the terms of a loop nest."""
    if type_ == "product":
        factors = len(terms[0])
        if factors == 1 and len(terms) == 1:
            value = terms[0][0]
        else:
            value = table.add("sumprod", (factors, len(terms)), [i for term in terms for i in term])
        if current == zero:
            if parameters == 1:
                return value
            return table.add("sum", (parameters,), (value,))
        return table.add("sum", (1, parameters), (current, value))
    if type_ == "sum":
        values = [_sum_terms(parameters, x, table) for x in terms]
        value = values[0] if len(values) == 1 else table.add("sum", (1,) * len(values), values)
        if current == zero:
            return value
        return table.add("sum", (1, 1), (current, value))
    xs = [term[0] for term in terms]
    if type_ == "sqr":
        value = table.add("plus_sqr", None, xs)
        return value if current == zero else table.add("sum", (1, 1), (current, value))
    if type_ in ("max_abs", "min", "max", "any", "all"):
        if type_ == "max_abs" and current == zero:
            return table.add("max_abs", None, xs)
        return table.add(type_, None, [current] + xs)
    if type_ == "clp":
        value = table.add("clp", None, [i for term in terms for i in term])
        return table.add("min", None, (current, value))
    raise NotImplementedError(f"accumulation of {type_}")


def _sum_terms(
    parameters: tuple[tuple[int, int], ...], x: list[int], table: InstructionTable
) -> int:
    """Scalar instructions of a ``sum`` at one point: its terms (sign, number of factors) on the
    operands ``x``, in order."""
    values = []
    start = 0
    for _, factors in parameters:
        term = x[start : start + factors]
        start += factors
        values.append(term[0] if factors == 1 else table.add("sumprod", (factors, 1), term))
    return table.add("sum", tuple(sign for sign, _ in parameters), values)
