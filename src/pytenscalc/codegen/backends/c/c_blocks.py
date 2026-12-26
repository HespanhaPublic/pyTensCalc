"""C code from block instructions: the backend ``c-blocks`` (the
patterned sparsification, described in the developer notes).

:func:`generate_c_blocks` translates the :class:`~pytenscalc.codegen.core.block_instructions.
BlockProgram` of a computation into C: each block instruction is one loop nest, so the code grows
with the number of blocks, not with their sizes. The state, the exported functions and their
signatures are those of the scalar backend ``c``
(:func:`~pytenscalc.codegen.backends.c.c_backend.generate_c`), which stays the reference, so
:func:`~pytenscalc.codegen.backends.c.c_backend.load_c` and the solver loop in C serve both.

- **Memory.** Each storage of the program is one interval of ``m``, in the order of the storages
  (no reuse); the factorizations' scalar instructions follow, one slot each, except those that
  are an entry of their node's own storage, which are computed in place.
- **Sets** write the variable's entries straight into the storages of its ``set`` instructions
  (one ``memcpy`` or loop nest each); they are in no group, as in ``c``.
- **Dependency groups** are formed on *units*: each loop nest, and each ``scalar`` node (a
  factorization, or a node no block rule computes) with all of its instructions. Storages that
  one ``scalar`` node writes are one class, so all the writers of a class are in one group, and
  a group computes its units in program order. As in
  :func:`~pytenscalc.codegen.core.scalar_grouping.scalar_groups`, a group is the set of units with
  the same variables they depend on and the same gets and copies that need them.
- **Functions.** Each group is split into functions that read at most
  ``max_operands_per_function`` operands; a loop nest counts its body's operands.
- **The ``scalar`` nodes** are scalarized (:func:`~pytenscalc.codegen.core.scalarization.
  _scalarize_node`) on their operands' entries, each read from its position in ``m``, and
  written with the scalar backend's code (runs of instructions in loops, long reductions).
  Their operand entries are ``set`` instructions of the table, one per position, so entries
  stored once (de-duplicated or uniform blocks) are equal for the ordering's typical values.
- **Gets** clear the output and write each block of the expression with a loop nest; **copies**
  write each source, dense, into the buffer, then each destination's storages from it.

Values match those of ``c`` to rounding: sums inside a block may be taken in another order.
"""

from __future__ import annotations

import bisect
import copy
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ....symbolic.affine import AffineBlock
from ....symbolic.componentwise import function
from ....symbolic.linalg import lu_thresholds
from ....symbolic.node import ExpressionKey
from ...core.block_instructions import (
    Access,
    BlockInstruction,
    BlockProgram,
    _grid,
    _positions,
    _ravel_block,
    block_instructions,
    box_strides,
    warn_scalar_nodes,
)
from ...core.blocks import block_sparsities, row_major_strides
from ...core.computation import Computation
from ...core.equal_entries import EqualEntries
from ...core.factorizations import FactorSparsity, factorize
from ...core.graphs import DependencyGraph, dependency_groups
from ...core.precisions import conversion
from ...core.scalarization import (
    InstructionTable,
    Sparsity,
    _scalarize_node,
    _sparsity,
)
from ...core.stage_ldl import (
    SPECIFIED,
    Fold,
    Line,
    Program,
    Slots,
    factor_pivots,
    ldl_program,
    pivot_items,
    solve_program,
)
from ...core.stage_lu import (
    MatchedRun,
    entry_key,
    lu_program,
    lu_solve_program,
    permuted_rows,
)
from .c_backend import (
    _STATE_LOCALS,
    FLUSH_SUBNORMALS,
    REDUCTION_ACCUMULATORS,
    SINGLE_BASE,
    COptions,
    _assignments,
    _loop,
    _number,
    _reduction,
    _runs,
    _statement,
    _strided,
    c_options,
    join_source,
    lifecycle_functions,
    place_singles,
    reduction_combine,
    source_preamble,
    split_reduction_loop,
    state_header,
    with_singles,
)

# the instruction kinds whose pattern may differ from the blocks of step 2 (the factor keeps the
# pattern of the scalar factorization, read only by other scalar nodes)
_FACTORS = ("ldl", "lu", "lu_sym")
COPY_PERIODS = 4  # most interleaved lines a copy into the slots of a stage factor is split into
# periodic runs of the scalar nodes (_periodic_runs): the longest period tried, the most candidate
# periods tried from one instruction, and the fewest repetitions written as a loop
MAX_PERIOD = 1024
MAX_PERIOD_CANDIDATES = 16
MIN_REPETITIONS = 3
# the longest period tried for the copies of a scalar node (_periodic_assignments)
MAX_COPY_PERIOD = 256


@dataclass
class _Periodic:
    """A periodic run: ``count`` repetitions of a body of instructions, each instruction of the
    body advancing its target and operand slots by constant steps from one repetition to the next.

    Attributes:
        body (list[int]): the instructions of the first repetition, in order.
        count (int): the number of repetitions.
        steps (list[list[int]]): for each instruction of the body, the step of its target slot and
            of each operand slot.
    """

    body: list[int]
    count: int
    steps: list[list[int]]


def _periodic_runs(
    instructions: list[int], table: InstructionTable, slot: list[int], min_length: int
) -> list[list[int] | _Periodic]:
    """The instructions of a scalar node, cut into the runs of :func:`~pytenscalc.codegen.
    backends.c.c_backend._runs` and into periodic runs (:class:`_Periodic`): a body of at least 2
    instructions repeated at least :data:`MIN_REPETITIONS` times, its instructions similar (type,
    parameters, number of operands) from one repetition to the next, and their slots advancing by
    constant steps. A factorization in the grouped ordering repeats its elimination stage by stage,
    so a stage becomes the body of a loop. A stretch that a plain run of at least ``min_length``
    instructions covers is left to it; 0 writes no loops.

    Args:
        instructions (list[int]): the instructions, in order.
        table (InstructionTable): the table.
        slot (list[int]): the slot of each instruction.
        min_length (int): see :func:`~pytenscalc.codegen.backends.c.c_backend._runs`.

    Returns:
        list[list[int] | _Periodic]: the plain runs (single instructions included) and the
        periodic runs, in order.
    """
    if min_length <= 0:
        return [[k] for k in instructions]
    types = table.types
    operands = table.operands
    parameters = table.parameters
    texts: dict[int, str] = {}
    signature_ids: dict[tuple, int] = {}
    signatures = []  # one id per position: equal ids for similar instructions
    for k in instructions:
        key = id(parameters[k])
        if key not in texts:
            texts[key] = repr(parameters[k])
        signature = (types[k], texts[key], len(operands[k]))
        signatures.append(signature_ids.setdefault(signature, len(signature_ids)))
    count = len(instructions)
    following = [count] * count  # next position with the same signature
    last: dict[int, int] = {}
    for position in reversed(range(count)):
        following[position] = last.get(signatures[position], count)
        last[signatures[position]] = position

    def slots(position: int) -> list[int]:
        k = instructions[position]
        return [slot[k], *[slot[i] for i in operands[k]]]

    def steps_between(a: int, b: int) -> list[int]:
        return [y - x for x, y in zip(slots(a), slots(b))]

    def plain_length(start: int) -> int:
        end = start + 1
        if end < count and signatures[end] == signatures[start]:
            step = steps_between(start, end)
            end += 1
            while end < count and signatures[end] == signatures[start]:
                if steps_between(end - 1, end) != step:
                    break
                end += 1
        return end - start

    def repetitions(start: int, period: int) -> tuple[int, list[list[int]]]:
        if signatures[start : start + period] != signatures[start + period : start + 2 * period]:
            return 1, []
        steps = [steps_between(start + j, start + period + j) for j in range(period)]
        repeated = 2
        while start + (repeated + 1) * period <= count:
            begin = start + repeated * period
            if signatures[begin : begin + period] != signatures[start : start + period]:
                break
            if any(steps_between(begin - period + j, begin + j) != steps[j] for j in range(period)):
                break
            repeated += 1
        return repeated, steps

    pieces: list[list[int] | _Periodic] = []
    plain: list[int] = []  # positions left to the plain runs
    start = 0
    while start < count:
        length = plain_length(start)
        if length >= min_length:
            plain.extend(range(start, start + length))
            start += length
            continue
        best: tuple[int, int, list[list[int]]] = (0, 0, [])  # covered, period, steps
        candidate = following[start]
        for _ in range(MAX_PERIOD_CANDIDATES):
            period = candidate - start
            if candidate >= count or period > MAX_PERIOD or start + 2 * period > count:
                break
            if period >= 2:
                repeated, steps = repetitions(start, period)
                if repeated >= MIN_REPETITIONS and repeated * period > best[0]:
                    best = (repeated * period, period, steps)
            candidate = following[candidate]
        if best[0] == 0:
            plain.append(start)
            start += 1
            continue
        if plain:
            pieces += _runs([instructions[p] for p in plain], table, slot, min_length)
            plain = []
        covered, period, steps = best
        body = instructions[start : start + period]
        pieces.append(_Periodic(body, covered // period, steps))
        start += covered
    if plain:
        pieces += _runs([instructions[p] for p in plain], table, slot, min_length)
    return pieces


def _periodic_assignments(pairs: list[tuple[int, int]], min_length: int) -> list[str]:
    """C statements ``m[d]=m[s];`` for the pairs ``(d, s)`` in order, as
    :func:`~pytenscalc.codegen.backends.c.c_backend._assignments` (``memcpy`` or a loop for each
    segment at constant steps), and a loop over the repetitions of a body of at least 2 pairs that
    repeats at least :data:`MIN_REPETITIONS` times, each pair of the body advancing both slots by
    constant steps (the pivots of a factorization in the grouped ordering, copied stage by stage).
    Periods up to :data:`MAX_COPY_PERIOD` are tried.

    Args:
        pairs (list[tuple[int, int]]): the destination and source slots.
        min_length (int): see :func:`~pytenscalc.codegen.backends.c.c_backend._assignments`.

    Returns:
        list[str]: the statements.
    """
    count = len(pairs)
    if min_length <= 0 or count < 2 * MIN_REPETITIONS:
        return _assignments("m", "m", pairs, min_length)
    destinations = [d for d, _ in pairs]
    sources = [s for _, s in pairs]

    def delta(a: int, b: int) -> tuple[int, int]:
        return destinations[b] - destinations[a], sources[b] - sources[a]

    def repetitions(start: int, period: int) -> int:
        steps = [delta(start + j, start + period + j) for j in range(period)]
        repeated = 2
        while start + (repeated + 1) * period <= count:
            begin = start + repeated * period
            if any(delta(begin - period + j, begin + j) != steps[j] for j in range(period)):
                break
            repeated += 1
        return repeated

    lines: list[str] = []
    plain: list[tuple[int, int]] = []
    start = 0
    while start < count:
        end = start + 1  # a plain run: constant steps
        if end < count:
            step = delta(start, end)
            while end + 1 < count and delta(end, end + 1) == step:
                end += 1
            end += 1
        if end - start >= min_length:
            plain.extend(pairs[start:end])
            start = end
            continue
        best = (0, 0)  # covered pairs, period
        largest = min(MAX_COPY_PERIOD, (count - start) // MIN_REPETITIONS)
        for period in range(2, largest + 1):
            # quick test on the first pair of the body
            first = delta(start, start + period)
            if delta(start + period, start + 2 * period) != first:
                continue
            if (
                start + 3 * period < count
                and delta(start + 2 * period, start + 3 * period) != first
            ):
                continue
            repeated = repetitions(start, period)
            if repeated >= MIN_REPETITIONS and repeated * period > best[0]:
                best = (repeated * period, period)
        if best[0] == 0:
            plain.append(pairs[start])
            start += 1
            continue
        if plain:
            lines += _assignments("m", "m", plain, min_length)
            plain = []
        covered, period = best
        body = []
        for j in range(period):
            d_step, s_step = delta(start + j, start + period + j)
            body.append(
                f"{_strided(destinations[start + j], d_step)}={_strided(sources[start + j], s_step)};"
            )
        lines.append(
            f"  for (i=0; i<{covered // period}; i++) {{\n    " + "\n    ".join(body) + "\n  }"
        )
        start += covered
    if plain:
        lines += _assignments("m", "m", plain, min_length)
    return lines


def _periodic_loop(run: _Periodic, table: InstructionTable, slot: list[int]) -> str:
    """C loop computing a periodic run (:func:`_periodic_runs`), in the same order."""
    lines = []
    for k, steps in zip(run.body, run.steps):
        slots = [slot[k], *[slot[i] for i in table.operands[k]]]
        places = [_strided(first, step) for first, step in zip(slots, steps)]
        text = _statement(places[0], table.types[k], table.parameters[k], places[1:])
        lines.append(text.replace("\n  ", "\n    "))
    body = "\n    ".join(lines)
    return f"for (i=0; i<{run.count}; i++) {{\n    {body}\n  }}"


@dataclass
class _Unit:
    """A loop nest, or a ``scalar`` node with all of its instructions.

    Attributes:
        instruction (int): the block instruction (index in the program).
        target (int): the class it writes (see :func:`generate_c_blocks`).
        reads (set[int]): the classes it reads.
        items (list[tuple[str, int]]): its C code, in pieces with the number of operands each
            (for the split into functions).
        loops (bool): whether a piece uses the loop index ``i`` of the scalar runs.
        fused (list[int]): for a loop nest fused with the next ones (:func:`_fuse_nests`), the
            block instructions it computes, its own first; else empty.
    """

    instruction: int
    target: int
    reads: set[int] = field(default_factory=set)
    items: list[tuple[str, int]] = field(default_factory=list)
    loops: bool = False
    fused: list[int] = field(default_factory=list)


@dataclass
class BlockCCode:
    """Generated C code of a computation, from its block instructions.

    Attributes:
        source (str): the ``.c`` file.
        header (str): the ``.h`` file (the state struct and the prototypes).
        program (BlockProgram): the block instructions.
        base (list[int]): position in ``m`` of each storage.
        groups (list[list[int]]): the block instructions of each group, in order.
        slot_count (int): number of doubles of ``m``.
        single_count (int): number of floats of ``f``.
        instruction_count (int): number of loop nests and scalar instructions computed.
        operand_count (int): number of operands they read (a loop nest counts its body's).
        loop_nests (int): number of loop nests written (one per block instruction of a group,
            and per block of the sets, gets and copies).
        scalar_instructions (int): number of scalar instructions (of the ``scalar`` nodes).
        nest_texts (list[str]): the C text of each loop nest of the groups (outside the
            ``scalar`` nodes), in order, for the scaling tests.
        nest_instructions (list[list[int]]): the block instructions that each loop nest of
            ``nest_texts`` computes (several for a fused nest).
    """

    source: str
    header: str
    program: BlockProgram
    base: list[int]
    groups: list[list[int]]
    slot_count: int
    instruction_count: int
    operand_count: int
    loop_nests: int
    scalar_instructions: int
    nest_texts: list[str]
    nest_instructions: list[list[int]]
    single_count: int = 0

    @property
    def group_count(self) -> int:
        """int: number of dependency groups."""
        return len(self.groups)


def _address(array: str, constant: int, strides: list[tuple[str, int]]) -> str:
    """``array[constant+k0*s0+...]`` (terms of stride 0 left out)."""
    text = str(constant)
    for name, stride in strides:
        if stride == 0:
            continue
        sign = "+" if stride > 0 else "-"
        magnitude = abs(stride)
        text += f"{sign}{name}" if magnitude == 1 else f"{sign}{name}*{magnitude}"
    if text.startswith("0+"):
        text = text[2:]
    elif text.startswith("0-"):
        text = text[1:]
    return f"{array}[{text}]"


class _Nest:
    """The loops over a box, with an optional triangle ``k_j <= k_i + d``.

    Attributes:
        counts (tuple[int, ...]): the box, innermost coordinate first.
        triangle (tuple[int, int, int] | None): the triangle, or None for the whole box.
        live (list[int]): the coordinates looped over (those of one value are left out, at 0,
            unless the triangle reads them).
        order (list[int]): the live coordinates, outermost first.
    """

    counts: tuple[int, ...]
    triangle: tuple[int, int, int] | None
    live: list[int]
    order: list[int]

    def __init__(
        self,
        counts: tuple[int, ...],
        triangle: tuple[int, int, int] | None,
        inner: frozenset[int] = frozenset(),
    ) -> None:
        """The loops over a box; the coordinates of ``inner`` go innermost (in the box's order
        otherwise), except with a triangle, whose loops keep the box's order."""
        self.counts = counts
        self.triangle = triangle
        keep = set(triangle[:2]) if triangle is not None else set()
        self.live = [c for c, n in enumerate(counts) if n != 1 or c in keep]
        order = list(reversed(self.live))
        if triangle is None:
            order = [c for c in order if c not in inner] + [c for c in order if c in inner]
        self.order = order

    @property
    def empty(self) -> bool:
        """bool: whether the box has no point."""
        return any(n == 0 for n in self.counts)

    def address(self, array: str, constant: int, strides: tuple[int, ...]) -> str:
        """The entry of ``array`` at position ``constant + strides . k``."""
        return _address(array, constant, [(f"k{c}", strides[c]) for c in self.live])

    def wrap(
        self, body: str, hoist: tuple[int, str, str] | None = None, unroll: int = 1
    ) -> list[str]:
        """The loop nest around ``body`` (C statements separated by newlines), as lines
        indented by two spaces; ``hoist`` ``(depth, before, after)`` puts the statements
        ``before`` and ``after`` around the loops from ``depth`` on (0 the outermost).

        With ``unroll`` > 1, an innermost loop of at least ``2 * unroll`` points over the whole
        coordinate (not cut by the triangle) computes ``unroll`` points per iteration, each in a
        block that sets the coordinate, and the points left over after the loop; the points
        come in the same order, so the values do not change (for compilers that do not unroll
        loops: :class:`~pytenscalc.codegen.backends.c.c_backend.COptions`)."""
        lines = []
        indent = "  "
        closing: list[str] = []
        position = {c: n for n, c in enumerate(self.order)}
        remainder: list[str] = []
        statements = body.split("\n")
        for depth, c in enumerate(self.order):
            if hoist is not None and depth == hoist[0]:
                lines.append(f"{indent}{{ {hoist[1]}")
                closing.append(f"{indent}  {hoist[2]} }}")
                indent += "  "
            count = self.counts[c]
            low = "0"
            condition = f"k{c}<{count}"
            if self.triangle is not None:
                i, j, d = self.triangle
                if c == j and position[i] < position[j]:
                    condition += f" && k{c}<=k{i}+({d})"
                elif c == i and position[j] < position[i]:
                    low = f"(k{j}-({d})>0?k{j}-({d}):0)"
            innermost = depth == len(self.order) - 1
            if innermost and unroll > 1 and count >= 2 * unroll and condition == f"k{c}<{count}":
                stop = count - count % unroll
                lines.append(f"{indent}for (ptrdiff_t k{c}u=0; k{c}u<{stop}; k{c}u+={unroll}) {{")
                closing.append(f"{indent}}}")
                for shift in range(unroll):
                    point = f"k{c}u" if shift == 0 else f"k{c}u+{shift}"
                    lines.append(f"{indent}  {{ const ptrdiff_t k{c}={point};")
                    lines += [f"{indent}    {line}" for line in statements]
                    lines.append(f"{indent}  }}")
                for point in range(stop, count):
                    remainder.append(f"{indent}{{ const ptrdiff_t k{c}={point};")
                    remainder += [f"{indent}  {line}" for line in statements]
                    remainder.append(f"{indent}}}")
                statements = []
                break
            lines.append(f"{indent}for (ptrdiff_t k{c}={low}; {condition}; k{c}++) {{")
            closing.append(f"{indent}}}")
            indent += "  "
        lines += [indent + line for line in statements]
        closing.reverse()
        # the points left over go right after the unrolled loop, inside the loops around it
        return lines + closing[:1] + remainder + closing[1:]


def _nest_statement(
    instruction: BlockInstruction, target: str, x: list[str], index: str, constant: str
) -> str:
    """C statement(s) of one point of a loop nest (see the table of
    :mod:`~pytenscalc.codegen.core.block_instructions`): ``target`` is the target's entry,
    ``x`` the operands', ``index`` the point's index in box order (for ``load_array``) and
    ``constant`` the name of its array."""
    type_ = instruction.type
    parameters = instruction.parameters
    if type_ == "load":
        return f"{target}={_number(parameters)};"
    if type_ == "load_array":
        return f"{target}={constant}[{index}];"
    if type_ == "product":
        if parameters not in (1, -1):
            raise NotImplementedError(f"product with the factor {parameters}")
        product = "*".join(x)
        if instruction.accumulate:
            return f"{target}{'+' if parameters == 1 else '-'}={product};"
        return f"{target}={product};" if parameters == 1 else f"{target}=-({product});"
    if type_ == "sum":
        terms = []
        start = 0
        for sign, factors in parameters:
            if sign not in (1, -1):
                raise NotImplementedError(f"sum with the factor {sign}")
            product = "*".join(x[start : start + factors])
            start += factors
            terms.append(("+" if sign == 1 else "-") + product)
        total = "".join(terms)
        if instruction.accumulate:
            return f"{target}+={total};" if total[0] == "+" else f"{target}+=({total});"
        return f"{target}={total[1:] if total[0] == '+' else total};"
    if not instruction.accumulate:
        if type_ == "div":
            return f"{target}={x[0]}/{x[1]};"
        if type_ == "componentwise":
            name, function_parameters = parameters
            return f"{target}=({function(name).c_template(x[0], *function_parameters)});"
        if type_ in ("min", "max", "where"):
            return _statement(target, type_, parameters, x).replace("\n  ", "\n")
        raise NotImplementedError(f"loop nest of {type_}")
    if type_ in ("min", "max"):
        c_function = "tc_nan_min" if type_ == "min" else "tc_nan_max"
        return "\n".join(f"{target}={c_function}({target},{a});" for a in x)
    if type_ == "square":
        return f"{target}+={x[0]}*{x[0]};"
    if type_ == "max_abs":
        return f"{target}=tc_nan_max({target},fabs({x[0]}));"
    if type_ in ("any", "all"):
        operator = "||" if type_ == "any" else "&&"
        return f"{target}=({target}!=0 {operator} {x[0]}!=0)?1.0:0.0;"
    if type_ == "largest_step":
        return f"if ({x[1]}<0 && -{x[0]}/{x[1]}<{target}) {target}=-{x[0]}/{x[1]};"
    raise NotImplementedError(f"accumulation of {type_}")


# ----------------------------------------------------------------------------------------------
# the stage path: LDL, LU and solves on stages (ldl_ordering="stages", core/stage_ldl.py and
# core/stage_lu.py)
# ----------------------------------------------------------------------------------------------


@dataclass
class _StageIsland:
    """An ``ldl`` or ``lu`` node factored on stages, with its consumers' programs.

    Attributes:
        slots (Slots): the slots of the factor and of the consumers' vectors (placed).
        region (int): position in ``m`` of slot 0.
        ldl (Program): the numeric LDL or LU.
        solves (dict[int, tuple[str, Program]]): for each ``solve`` consumer, the namespace of
            its vector and its program.
        unit_class (int): the class of the factorization node's unit.
        runs (list[MatchedRun] | None): for an ``lu``, the row permutation ``P`` of its matrix
            (the factor is that of ``P W``, so a solve permutes the rows of its vector).
    """

    slots: Slots
    region: int
    ldl: Program
    solves: dict[int, tuple[str, Program]]
    unit_class: int = -1
    runs: list[MatchedRun] | None = None


def _stage_place(island: _StageIsland, key: tuple, shift: int = 0) -> int:
    return island.region + island.slots.slot(key) + island.slots.step(key, shift)


def _balanced_sum(terms: list[str]) -> str:
    """The sum of ``terms`` as a balanced tree of additions, so that its chain of dependent
    operations is about log2 of their number long (a plain ``a - x - y - ...`` is evaluated left
    to right, one dependent operation per term)."""
    while len(terms) > 1:
        pairs = [f"{a} + {b}" for a, b in zip(terms[::2], terms[1::2])]
        terms = [f"({pair})" for pair in pairs] + terms[2 * len(pairs) :]
    return terms[0]


def _minus_sum(first: str | None, terms: list[str]) -> str:
    """``first - (sum of terms)``, the sum balanced (``first`` None for zero)."""
    if not terms:
        return first if first is not None else "0"
    total = _balanced_sum(terms)
    if len(terms) > 1:
        total = f"({total})"
    return f"{first} - {total}" if first is not None else f"-{total}"


def _fmax_tree(terms: list[str]) -> str:
    """The largest of the C expressions ``terms``, as a balanced tree of ``fmax``."""
    while len(terms) > 1:
        pairs = [f"fmax({a},{b})" for a, b in zip(terms[::2], terms[1::2])]
        terms = pairs + terms[2 * len(pairs) :]
    return terms[0]


def _stage_program_items(island: _StageIsland, program: Program) -> list[tuple[str, int]]:
    """C code of a stage program, as unit items (text, operands)."""
    formats = {
        "recip": "{0} = 1.0/{1};",
        "mul": "{0} = {1}*{2};",
        "submul": "{0} -= {1}*{2};",
        "copy": "{0} = {1};",
    }

    def column(steps: tuple, places: list[str]) -> str:
        parts = []
        for step in steps:
            if step[0] == "w":
                parts.append(f"double w{step[1]} = {places[step[2]]}*{places[step[3]]};")
            elif step[0] in ("diagonal", "entry"):
                value = _minus_sum(
                    places[step[1]] if step[2] else None,
                    [f"{places[x]}*w{m}" for x, m in step[3]],
                )
                if step[0] == "diagonal":
                    store = "" if value == places[step[1]] else f" {places[step[1]]} = v;"
                    parts.append(f"double v = {value};{store} double r = 1.0/v;")
                elif step[4] is not None:
                    parts.append(f"double u{step[4]} = {value}; {places[step[1]]} = u{step[4]}*r;")
                else:
                    parts.append(f"{places[step[1]]} = ({value})*r;")
            elif step[0] == "inverse":
                parts.append(f"{places[step[1]]} = r;")
            else:
                parts.append(f"{places[step[1]]} -= {places[step[2]]}*u{step[3]};")
        return "{ " + " ".join(parts) + " }"

    def lu_column(steps: tuple, places: list[str]) -> str:
        parts = []
        for step in steps:
            if step[0] == "diagonal":
                _, destination, given, terms, scale, threshold, absolutes = step
                value = _minus_sum(
                    places[destination] if given else None,
                    [f"{places[x]}*{places[y]}" for x, y in terms],
                )
                parts.append(f"double v = {value};")
                unchanged = value == places[destination]  # v is the entry itself
                if scale is not None:  # as the scalar LU's guard_pivot (a NaN stays NaN)
                    largest = _fmax_tree(
                        [places[scale]] + [f"fabs({places[a]})" for a in absolutes]
                    )
                    parts.append(
                        f"double g = {_number(threshold)}*{largest};"
                        " if (fabs(v)<g) v = copysign(g,v);"
                    )
                    unchanged = False
                store = "" if unchanged else f"{places[destination]} = v; "
                parts.append(f"{store}double r = 1.0/v;")
            elif step[0] == "inverse":
                parts.append(f"{places[step[1]]} = r;")
            elif step[0] == "entry":
                _, lower, upper, given, lower_terms, upper_terms, column_scale = step
                lower_value = _minus_sum(
                    places[lower] if given else None,
                    [f"{places[x]}*{places[y]}" for x, y in lower_terms],
                )
                upper_value = _minus_sum(
                    places[upper] if given else None,
                    [f"{places[x]}*{places[y]}" for x, y in upper_terms],
                )
                raise_scale = ""
                if column_scale is not None:  # before A[j, i] is overwritten
                    target = places[column_scale]
                    raise_scale = f" {target} = fmax({target},fabs({places[upper]}));"
                parts.append(
                    f"{{ double l = {lower_value}; double u = {upper_value};{raise_scale}"
                    f" {places[lower]} = l*r; {places[upper]} = u; }}"
                )
            else:  # border
                parts.append(f"{places[step[1]]} -= {places[step[2]]}*{places[step[3]]};")
        return "{ " + " ".join(parts) + " }"

    def statement(kind: str, places: list[str], steps: tuple = ()) -> str:
        if kind == "column":
            return column(steps, places)
        if kind == "lu_column":
            return lu_column(steps, places)
        if kind == "scale":
            return f"{places[0]} = {_fmax_tree([f'fabs({place})' for place in places[1:]])};"
        if kind == "lu_backward":
            value = _minus_sum(
                places[0], [f"{places[2 + 2 * x]}*{places[3 + 2 * x]}" for x in range(steps)]
            )
            if steps:
                value = f"({value})"
            return f"{places[0]} = {value}*{places[1]};"
        if kind == "forward":
            terms, border_count = steps
            value = _minus_sum(
                places[0], [f"{places[1 + 2 * x]}*{places[2 + 2 * x]}" for x in range(terms)]
            )
            if not border_count:
                return f"{places[0]} = {value};" if terms else ""  # nothing to subtract
            updates = "".join(
                f" {places[1 + 2 * terms + 2 * x]} -= {places[2 + 2 * terms + 2 * x]}*z;"
                for x in range(border_count)
            )
            store = f" {places[0]} = z;" if terms else ""
            return f"{{ double z = {value};{store}{updates} }}"
        if kind == "backward":
            value = _minus_sum(
                f"{places[0]}*{places[1]}",
                [f"{places[2 + 2 * x]}*{places[3 + 2 * x]}" for x in range(steps)],
            )
            return f"{places[0]} = {value};"
        if kind == "zero":
            return f"{places[0]} = 0;"
        if kind != "update":
            return formats[kind].format(*places)
        updates = "".join(
            f" {target} -= {source}*t;" for target, source in zip(places[2::2], places[3::2])
        )
        return f"{{ double t = {places[0]}*{places[1]};{updates} {places[0]} = t; }}"

    items: list[tuple[str, int]] = []
    for item in program.items:
        if item[0] == "ops":
            for kind, *keys in item[1]:
                steps = keys.pop(0) if kind in SPECIFIED else ()
                places = [f"m[{_stage_place(island, key)}]" for key in keys]
                text = statement(kind, places, steps)
                if text:
                    items.append(("  " + text, len(keys)))
            continue
        _, count, body, shift, reverse = item
        lines = []
        for kind, *keys in body:
            steps = keys.pop(0) if kind in SPECIFIED else ()
            places = []
            for key in keys:
                step = island.slots.step(key, shift)
                if reverse:
                    places.append(_strided(_stage_place(island, key, count * shift), -step))
                else:
                    places.append(_strided(_stage_place(island, key, shift), step))
            text = statement(kind, places, steps)
            if text:
                lines.append(text)
        if not lines:
            continue
        text = "for (i=0; i<{}; i++) {{\n    {}\n  }}".format(count, "\n    ".join(lines))
        items.append(("  " + text, sum(len(op) - 1 for op in body)))
    return items


def _block_lines(block: AffineBlock, access: Access, base: int) -> list[tuple]:
    """A block's entries as lines along its longest coordinate: ``(start, step, count,
    position, position_step)``, the subscripts ``start + k step`` stored at ``position + k
    position_step``."""
    counts = list(block.counts)
    if not counts:
        return [(block.start, tuple(0 for _ in block.start), 1, base + access.offset, 0)]
    longest = int(np.argmax(counts))
    others = [i for i in range(len(counts)) if i != longest]
    lines = []
    for combination in np.ndindex(*[counts[i] for i in others]):
        start = list(block.start)
        position = base + access.offset
        for i, k in zip(others, combination):
            start = [s + k * d for s, d in zip(start, block.steps[i])]
            position += k * access.strides[i]
        lines.append(
            (tuple(start), block.steps[longest], counts[longest], position, access.strides[longest])
        )
    return lines


def _folded_lines(fold: Fold | None, lines: list[tuple]) -> list[tuple]:
    """Storage lines (:func:`_block_lines`) with their subscripts in the folded matrix's rows
    (:class:`~pytenscalc.codegen.core.stage_ldl.Fold`), cut where the fold reverses them."""
    if fold is None:
        return lines
    result = []
    for start, step, count, position, position_step in lines:
        two = len(start) > 1
        r0, c0 = (start[0], start[-1]) if two else (start[0], start[0])
        dr, dc = (step[0], step[-1]) if two else (step[0], step[0])
        if count == 1:
            dr = dc = 0
        for k, line in fold.lines(Line(r0, c0, dr, dc, count), limit=None):
            result.append(
                (
                    (line.r0, line.c0) if two else (line.r0,),
                    (line.dr, line.dc) if two else (line.dr,),
                    line.count,
                    position + k * position_step,
                    position_step,
                )
            )
    return result


def _permuted_lines(runs: list[MatchedRun] | None, lines: list[tuple]) -> list[tuple]:
    """Storage lines (:func:`_block_lines`) with their first subscript (the row) in the rows of
    ``P W`` (:func:`~pytenscalc.codegen.core.stage_lu.permuted_rows`), cut where the rows leave a
    run of the matching; unchanged without runs."""
    if runs is None:
        return lines
    result = []
    for start, step, count, position, position_step in lines:
        row_step = step[0] if count > 1 else 0
        for k, row, moved, stay in permuted_rows(runs, start[0], row_step, count):
            rest = tuple(s + k * d for s, d in zip(start[1:], step[1:]))
            result.append(
                (
                    (row, *rest),
                    (moved, *step[1:]),
                    stay,
                    position + k * position_step,
                    position_step,
                )
            )
    return result


def _slot_statements(places: list[int], storage: list[int] | None, into_slots: bool) -> list[str]:
    """Statements copying entries between the slots ``places`` and the storage ``storage`` (into
    the slots if ``into_slots``, else out of them), or zeroing the slots when ``storage`` is None:
    one loop per run of entries whose places move by constant steps, else one statement per entry.

    The runs are found on the places, as a run of slots can end anywhere: the LU's keys
    (:func:`~pytenscalc.codegen.core.stage_lu.entry_key`) along a line can change between ``L``
    and ``U`` and back, often every other entry (the pivots of a chain alternate between its
    rows), so the entries are also tried as up to ``COPY_PERIODS`` interleaved lines, and the
    split with the fewest statements kept."""

    def statement(slot_place: str, storage_place: str | None) -> str:
        if storage_place is None:
            return f"{slot_place} = 0;"
        return (
            f"{slot_place} = {storage_place};" if into_slots else f"{storage_place} = {slot_place};"
        )

    def run_end(places: list[int], storage: list[int] | None, k: int) -> int:
        """The end of the longest run from entry k."""
        count = len(places)
        end = k + 1
        if end < count:
            slot_step = places[end] - places[k]
            storage_step = storage[end] - storage[k] if storage is not None else 0
            while (
                end < count
                and places[end] - places[end - 1] == slot_step
                and (storage is None or storage[end] - storage[end - 1] == storage_step)
            ):
                end += 1
        return end

    def runs(places: list[int], storage: list[int] | None) -> list[str]:
        result = []
        count = len(places)
        k = 0
        while k < count:
            end = run_end(places, storage, k)  # the run is k .. end - 1
            if end - k < 3:
                end = k + 1  # a loop of two is longer than two statements
            if end - k > 1:
                slot_step = places[k + 1] - places[k]
                storage_step = storage[k + 1] - storage[k] if storage is not None else 0
            if end - k == 1:
                result.append(
                    "  "
                    + statement(f"m[{places[k]}]", None if storage is None else f"m[{storage[k]}]")
                )
            else:
                text = statement(
                    _strided(places[k], slot_step),
                    None if storage is None else _strided(storage[k], storage_step),
                )
                result.append(f"  for (i=0; i<{end - k}; i++) {text}")
            k = end
        return result

    best = runs(places, storage)
    for period in range(2, min(COPY_PERIODS, len(places)) + 1):
        if len(best) <= period:
            break
        split = [
            text
            for r in range(period)
            for text in runs(places[r::period], None if storage is None else storage[r::period])
        ]
        if len(split) < len(best):
            best = split
    return best


def _stage_copies(
    island: _StageIsland,
    lines: list[tuple],
    key_of: Callable[[tuple[int, ...]], tuple],
    into_slots: bool,
) -> list[tuple[str, int]]:
    """Copies between storage lines and slots (``key_of`` gives the slot's key of a subscript),
    into the slots if ``into_slots``, else out of them (:func:`_slot_statements`)."""
    items: list[tuple[str, int]] = []
    for start, step, count, position, position_step in lines:
        places = [
            _stage_place(island, key_of(tuple(s + j * d for s, d in zip(start, step))))
            for j in range(count)
        ]
        storage = [position + j * position_step for j in range(count)]
        items += [(text, 2) for text in _slot_statements(places, storage, into_slots)]
    return items


def _stage_transposed_zeros(
    island: _StageIsland, lines: list[tuple], key_of: Callable[[tuple[int, ...]], tuple]
) -> list[tuple[str, int]]:
    """Zeros in the slots of the transposed entries that the matrix of the storage lines
    ``lines`` (two subscripts) lacks: the LU program reads both orientations of each pair of
    rows coupled in its pattern."""
    entries = {
        (start[0] + j * step[0], start[1] + j * step[1])
        for start, step, count, _, _ in lines
        for j in range(count)
    }
    items: list[tuple[str, int]] = []
    for start, step, count, _, _ in lines:
        places = []
        for j in range(count):
            r, c = start[0] + j * step[0], start[1] + j * step[1]
            if (c, r) not in entries:
                places.append(_stage_place(island, key_of((c, r))))
        items += [(text, 1) for text in _slot_statements(places, None, True)]
    return items


def _stage_unit(
    index: int,
    k: int,
    unit_class: int,
    program: BlockProgram,
    base: list[int],
    islands: dict[int, _StageIsland],
    total: int,
    consumers: dict[int, list[int]],
) -> tuple[_Unit, int] | None:
    """The unit of a node of the stage path (an ``ldl`` or ``lu`` factored on stages, or its
    ``ldl_d`` or ``solve``), with the new end of ``m``; None for any other node."""
    graph = program.graph
    node = graph.nodes[k]
    factors = program.blocks.stage_factors
    if node.kind == "lu" and k in factors:
        return _stage_lu_unit(index, k, unit_class, program, base, islands, total, consumers)
    if node.kind == "ldl" and k in factors:
        factor = factors[k]
        ldl = ldl_program(factor)
        solves = {}
        for c in consumers.get(k, []):
            if graph.nodes[c].kind == "solve":
                solves[c] = (f"y{c}", solve_program(factor, ldl.slots, f"y{c}"))
        ldl.slots.place()
        island = _StageIsland(ldl.slots, total, ldl, solves, unit_class)
        islands[k] = island
        unit = _Unit(index, unit_class)
        unit.loops = True
        matrix = graph.operands[k][0]
        lines = _folded_lines(
            factor.fold,
            [
                line
                for block, view in zip(
                    program.blocks.sparsities[matrix].blocks, program.views[matrix]
                )
                for line in _block_lines(block, view, base[view.storage])
            ],
        )
        # the lower triangle only: both triangles fill the same slots
        lines = [
            line
            for line in lines
            if max(
                line[0][0] - line[0][-1],
                line[0][0] - line[0][-1] + (line[2] - 1) * (line[1][0] - line[1][-1]),
            )
            >= 0
        ]
        unit.items += _stage_copies(island, lines, lambda sub: ldl.slots.key("F", *sub), True)
        unit.items += _stage_program_items(island, ldl)
        unit.reads |= {view.storage for view in program.views[matrix]}
        return unit, total + ldl.slots.size
    if node.kind not in ("ldl_d", "solve") or graph.operands[k][0] not in islands:
        return None
    island = islands[graph.operands[k][0]]
    slots = island.slots
    unit = _Unit(index, unit_class, {island.unit_class})
    unit.loops = True
    outputs = [
        line
        for block, view in zip(program.blocks.sparsities[k].blocks, program.views[k])
        for line in _block_lines(block, view, base[view.storage])
    ]
    fold = program.blocks.stage_factors[graph.operands[k][0]].fold
    if node.kind == "solve":
        namespace, solve = island.solves[k]
        b = graph.operands[k][1]
        covered = sum(block.size for block in program.blocks.sparsities[b].blocks)
        partial = covered < node.shape[0]
        if partial and namespace in slots.base:
            # rows without an entry of b start at zero
            size = slots.widths[namespace] * slots.stages.count
            first = island.region + slots.base[namespace]
            unit.items.append((f"  memset(m+{first},0,{size}*sizeof(double));", 1))
        for key in slots.layout if partial else ():
            if key[0] == "fixed" and key[1] == namespace:
                unit.items.append((f"  m[{island.region + slots.layout[key]}] = 0;", 1))
        inputs = [
            line
            for block, view in zip(program.blocks.sparsities[b].blocks, program.views[b])
            for line in _block_lines(block, view, base[view.storage])
        ]
        # P b for an LU: (P b)[column + k] = b[row + k row_step]
        unit.items += _stage_copies(
            island,
            _folded_lines(fold, _permuted_lines(island.runs, inputs)),
            lambda sub: slots.key(namespace, sub[0]),
            True,
        )
        unit.reads |= {view.storage for view in program.views[b]}
        unit.items += _stage_program_items(island, solve)
        unit.items += _stage_copies(
            island, _folded_lines(fold, outputs), lambda sub: slots.key(namespace, sub[0]), False
        )
        return unit, total
    # ldl_d: D in pivot order
    factor = program.blocks.stage_factors[graph.operands[k][0]]

    def position(q: int) -> int:
        for start, step, count, first, position_step in outputs:
            offset = q - start[0]
            if step[0] == 0:
                if offset == 0:
                    return first
                continue
            j, remainder = divmod(offset, step[0])
            if remainder == 0 and 0 <= j < count:
                return first + j * position_step
        raise RuntimeError(f"internal error: entry {q} of ldl_d not stored")

    q = 0
    for item in pivot_items(factor):
        if item[0] == "pivots":
            for p, _ in item[1]:
                place = _stage_place(island, slots.key("F", p, p))
                unit.items.append((f"  m[{position(q)}] = m[{place}];", 2))
                q += 1
            continue
        _, count, template, shift = item
        size = len(template)
        for j, (p, _) in enumerate(template):
            key = slots.key("F", p, p)
            first = position(q + j)
            step = position(q + j + size) - first if count > 1 else 0
            text = (
                f"{_strided(first, step)} = "
                f"{_strided(_stage_place(island, key, shift), slots.step(key, shift))};"
            )
            unit.items.append((f"  for (i=0; i<{count}; i++) {text}", 2))
        q += count * size
    return unit, total


def _stage_lu_unit(
    index: int,
    k: int,
    unit_class: int,
    program: BlockProgram,
    base: list[int],
    islands: dict[int, _StageIsland],
    total: int,
    consumers: dict[int, list[int]],
) -> tuple[_Unit, int]:
    """The unit of an ``lu`` factored on stages (:mod:`~pytenscalc.codegen.core.stage_lu`):
    the entries of ``P W`` copied into its slots (:func:`stage_lu.entry_key`), zeros in the slots
    of their transposed entries that ``P W`` lacks, then the LU program; with the new end of
    ``m``."""
    graph = program.graph
    factor = program.blocks.stage_factors[k]
    runs = program.blocks.row_matchings[k]
    threshold = lu_thresholds(graph.nodes[k])[1]
    lu = lu_program(factor, threshold)
    solves = {}
    for c in consumers.get(k, []):
        solves[c] = (f"y{c}", lu_solve_program(factor, lu.slots, f"y{c}"))
    fold = factor.fold
    folded = fold.row if fold is not None else (lambda row: row)
    position = {folded(p): q for q, (p, _) in enumerate(factor_pivots(factor))}
    lu.slots.place()
    island = _StageIsland(lu.slots, total, lu, solves, unit_class, runs)
    islands[k] = island
    unit = _Unit(index, unit_class)
    unit.loops = True
    matrix = graph.operands[k][0]
    lines = [
        line
        for block, view in zip(program.blocks.sparsities[matrix].blocks, program.views[matrix])
        for line in _block_lines(block, view, base[view.storage])
    ]
    lines = _folded_lines(fold, _permuted_lines(runs, lines))

    def key_of(sub: tuple[int, ...]) -> tuple:
        return entry_key(lu.slots, position, *sub)

    # the program reads both orientations of each pair coupled in the factor's pattern
    unit.items += _stage_transposed_zeros(island, lines, key_of)
    unit.items += _stage_copies(island, lines, key_of, True)
    unit.items += _stage_program_items(island, lu)
    unit.reads |= {view.storage for view in program.views[matrix]}
    return unit, total + lu.slots.size


def _accumulator_starts(instructions: list[BlockInstruction]) -> tuple[dict[int, float], set[int]]:
    """The fills that only start the accumulators of the reduction after them.

    A reduction (an accumulating nest with a summed coordinate) keeps each target entry in a
    local accumulator, read from the target before its sum and written after it. When the
    instruction before it on the target's storage is a ``load`` of a value into exactly the
    entries it reduces into, each once, the accumulator can start at that value instead, and the
    ``load`` is not written.

    Args:
        instructions (list[BlockInstruction]): the program's instructions.

    Returns:
        tuple[dict[int, float], set[int]]: the start of the accumulators of each such reduction,
        by index, and the indices of the fills left out.
    """
    starts: dict[int, float] = {}
    dropped: set[int] = set()
    for index, fill in enumerate(instructions):
        if (
            fill.type != "load"
            or fill.accumulate
            or fill.triangle is not None
            or fill.target is None
            or any(n == 0 for n in fill.counts)
        ):
            continue
        storage = fill.target.storage
        for later_index in range(index + 1, len(instructions)):
            later = instructions[later_index]
            if later.type == "scalar":  # reads its operands through their views
                break
            reads = any(operand.storage == storage for operand in later.operands)
            writes = later.target is not None and later.target.storage == storage
            if not reads and not writes:
                continue
            if writes and not reads and _starts_from(fill, later):
                starts[later_index] = float(fill.parameters)
                dropped.add(index)
            break
    return starts, dropped


def _starts_from(fill: BlockInstruction, reduction: BlockInstruction) -> bool:
    """Whether ``reduction`` reduces, with an accumulator per entry, into exactly the entries
    that ``fill`` writes, each entry once (:func:`_accumulator_starts`)."""
    target = reduction.target
    assert fill.target is not None and target is not None
    if (
        not reduction.accumulate
        or reduction.triangle is not None
        or target.offset != fill.target.offset
        or not any(s == 0 and n > 1 for s, n in zip(target.strides, reduction.counts))
    ):
        return False

    def moving(counts: tuple[int, ...], strides: tuple[int, ...]) -> list[tuple[int, int]]:
        return sorted((s, n) for s, n in zip(strides, counts) if s != 0 and n > 1)

    written = moving(reduction.counts, target.strides)
    return written == moving(fill.counts, fill.target.strides) and _injective(
        tuple(n for _, n in written), tuple(s for s, _ in written)
    )


def _nest_code(
    instruction: BlockInstruction,
    base: list[int],
    constant: str,
    start: float | None = None,
    unroll: int = 1,
) -> list[str]:
    """The C lines of a loop nest of a group (none for an empty box); ``start`` is the value at
    which the accumulators of a reduction start, instead of the target's value
    (:func:`_accumulator_starts`); ``unroll`` see :meth:`_Nest.wrap`."""
    target = instruction.target
    assert target is not None
    # the coordinates that do not move the target (sums, reductions) go innermost, and are
    # accumulated in a local variable, which the compiler keeps in a register (the target, an
    # entry of m, could be any operand for it)
    reduced = frozenset(c for c, stride in enumerate(target.strides) if stride == 0)
    nest = _Nest(
        instruction.counts, instruction.triangle, reduced if instruction.accumulate else frozenset()
    )
    if nest.empty:
        return []
    place = nest.address("m", base[target.storage] + target.offset, target.strides)
    x = [nest.address("m", base[a.storage] + a.offset, a.strides) for a in instruction.operands]
    box = box_strides(nest.counts)
    index = _address("", 0, [(f"k{c}", box[c]) for c in nest.live])[1:-1]
    hoist = None
    if instruction.accumulate:
        depth = len(nest.order)
        while depth > 0 and target.strides[nest.order[depth - 1]] == 0:
            depth -= 1
        if depth < len(nest.order):
            first = place if start is None else _number(start)
            hoist = (depth, f"double a={first};", f"{place}=a;")
            place = "a"
    assert start is None or hoist is not None, "an accumulator start without an accumulator"
    combine = reduction_combine(instruction.type) if instruction.accumulate else None
    if hoist is None or combine is None or nest.triangle is not None:
        return nest.wrap(_nest_statement(instruction, place, x, index, constant), hoist, unroll)
    # a minimum, maximum or largest_step: the innermost loop, which the accumulator does not move, with
    # independent accumulators over interleaved points (c_backend.split_reduction_loop)
    inner = nest.order[-1]
    if instruction.counts[inner] < 2 * REDUCTION_ACCUMULATORS:
        return nest.wrap(_nest_statement(instruction, place, x, index, constant), hoist, unroll)

    def statement(name: str, shift: int) -> str:
        shifted = [
            nest.address("m", base[a.storage] + a.offset + shift * a.strides[inner], a.strides)
            for a in instruction.operands
        ]
        return _nest_statement(instruction, name, shifted, index, constant)

    body = split_reduction_loop(instruction.counts[inner], statement, combine, f"k{inner}")
    outer = copy.copy(nest)
    outer.order = nest.order[:-1]
    if hoist[0] == len(outer.order):
        body = [f"{{ {hoist[1]}", *[f"  {line}" for line in body], f"  {hoist[2]} }}"]
        hoist = None
    return outer.wrap("\n".join(body), hoist)


# instruction types whose loop nests may be fused with their neighbours (_fuse_nests)
_FUSIBLE_TYPES = frozenset(
    {"load", "product", "sum", "div", "componentwise", "min", "max", "where"}
)


def _injective(counts: tuple[int, ...], strides: tuple[int, ...]) -> bool:
    """Whether distinct points of the box reach distinct positions (checked as mixed-radix: each
    coordinate's stride, by size, beyond the span of the smaller ones)."""
    span = 0
    for stride, n in sorted((abs(s), n) for s, n in zip(strides, counts) if n > 1):
        if stride <= span:
            return False
        span += stride * (n - 1)
    return True


def _fusible(instruction: BlockInstruction) -> bool:
    """Whether a loop nest may join a fused nest: one statement per point, no triangle, and a
    target written once per point (no summed coordinate, distinct points at distinct
    entries)."""
    target = instruction.target
    return (
        instruction.type in _FUSIBLE_TYPES
        and instruction.triangle is None
        and target is not None
        and all(s != 0 for s, n in zip(target.strides, instruction.counts) if n > 1)
        and _injective(instruction.counts, target.strides)
    )


def _joins(run: list[BlockInstruction], instruction: BlockInstruction) -> bool:
    """Whether a loop nest can be fused after the nests of ``run`` (computed in that order) with
    the same values: the same box; it reads the last one's target at the same index; it reads
    the storage of a target of the run only at that target's entries, at the same index; and it
    writes no storage that the run reads or writes."""
    last = run[-1]
    if instruction.counts != last.counts or not _fusible(instruction):
        return False
    assert last.target is not None and instruction.target is not None
    if last.target not in instruction.operands:
        return False
    for member in run:
        target = member.target
        assert target is not None
        if instruction.target.storage == target.storage or any(
            instruction.target.storage == a.storage for a in member.operands
        ):
            return False
        if any(a.storage == target.storage and a != target for a in instruction.operands):
            return False
    return True


def _fused_code(run: list[BlockInstruction], base: list[int], unroll: int = 1) -> list[str]:
    """The C lines of one loop nest that computes the nests of ``run`` point by point, each
    statement in the run's order (see :func:`_joins`); ``unroll`` see :meth:`_Nest.wrap`."""
    nest = _Nest(run[0].counts, None)
    statements = []
    for instruction in run:
        target = instruction.target
        assert target is not None
        place = nest.address("m", base[target.storage] + target.offset, target.strides)
        x = [nest.address("m", base[a.storage] + a.offset, a.strides) for a in instruction.operands]
        statements.append(_nest_statement(instruction, place, x, "", ""))
    return nest.wrap("\n".join(statements), unroll=unroll)


def _fuse_nests(
    groups: list[list[int]],
    units: list[_Unit],
    program: BlockProgram,
    base: list[int],
    unroll: int,
    single: list[bool],
) -> int:
    """Fuse runs of adjacent loop nests of each group whose each nest reads what the previous
    one writes at the same index (:func:`_joins`): the first unit of a run gets the fused nest
    and the others none. The values stay the same bit for bit, since each statement is computed
    with the same operands. Returns the number of nests removed; ``unroll`` see
    :meth:`_Nest.wrap`; ``single`` tells the storages in single precision, whose nests are not
    fused with the others."""
    removed = 0

    def is_nest(unit: _Unit) -> bool:
        return program.instructions[unit.instruction].type != "scalar" and len(unit.items) == 1

    for group in groups:
        runs: list[list[int]] = []
        for u in group:
            unit = units[u]
            instruction = program.instructions[unit.instruction]
            if (
                runs
                and runs[-1]
                and is_nest(unit)
                and _joins(
                    [program.instructions[units[v].instruction] for v in runs[-1]], instruction
                )
                and single[units[runs[-1][-1]].target] == single[unit.target]
            ):
                runs[-1].append(u)
            elif is_nest(unit) and _fusible(instruction):
                runs.append([u])
            else:
                runs.append([])
        for run in runs:
            if len(run) < 2:
                continue
            first = units[run[0]]
            lines = _fused_code(
                [program.instructions[units[u].instruction] for u in run], base, unroll
            )
            # the operands of each nest, plus one for the fused nest (as for any nest)
            size = sum(units[u].items[0][1] for u in run) - (len(run) - 1)
            first.items = [("\n".join(lines), size)]
            first.fused = [units[u].instruction for u in run]
            for u in run[1:]:
                first.reads |= units[u].reads
                units[u].items = []
            removed += len(run) - 1
    return removed


def _copy_code(
    destination: str,
    destination_access: tuple[int, tuple[int, ...]],
    source: str,
    source_access: tuple[int, tuple[int, ...]],
    counts: tuple[int, ...],
) -> list[str]:
    """Lines that copy a box between two arrays at affine positions (``memcpy`` when both are
    contiguous in box order)."""
    nest = _Nest(counts, None)
    if nest.empty:
        return []
    box = box_strides(counts)
    size = math.prod(counts)
    (d0, d_strides), (s0, s_strides) = destination_access, source_access
    contiguous = all(
        n == 1 or (a == b == c) for n, a, b, c in zip(counts, d_strides, s_strides, box)
    )
    if size > 1 and contiguous:
        return [f"  memcpy({destination}+{d0},{source}+{s0},{size}*sizeof(double));"]
    left = nest.address(destination, d0, d_strides)
    right = nest.address(source, s0, s_strides)
    return nest.wrap(f"{left}={right};")


def _union_find(count: int) -> tuple[list[int], Callable[[int], int]]:
    """Parents and the ``find`` of a union-find structure over ``count`` elements."""
    parent = list(range(count))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    return parent, find


class _UnitGraph(DependencyGraph):
    """The units of a block program as a :class:`~pytenscalc.codegen.core.graphs.DependencyGraph`:
    each unit writes a storage class and reads others; several units write one class, and a unit
    may read a class written by a later one, so the masks need the fixed point."""

    in_order = False
    unit_class: list[int]
    unit_reads: list[list[int]]
    class_count: int
    inputs: list[tuple[int, int]]
    outputs: list[list[int]]

    def __init__(
        self,
        unit_class: list[int],
        unit_reads: list[list[int]],
        class_count: int,
        inputs: list[tuple[int, int]],
        outputs: list[list[int]],
    ) -> None:
        """Args:
        unit_class (list[int]): the storage class each unit writes.
        unit_reads (list[list[int]]): the storage classes each unit reads.
        class_count (int): the number of storage classes.
        inputs (list[tuple[int, int]]): the classes each set writes, with the number of its
            variable.
        outputs (list[list[int]]): the classes each output (get or copy) reads.
        """
        self.unit_class = unit_class
        self.unit_reads = unit_reads
        self.class_count = class_count
        self.inputs = inputs
        self.outputs = outputs

    @property
    def node_count(self) -> int:
        return len(self.unit_class)

    @property
    def location_count(self) -> int:
        return self.class_count

    def location(self, node: int) -> int:
        return self.unit_class[node]

    def reads(self, node: int) -> list[int]:
        return self.unit_reads[node]

    def input_seeds(self) -> list[tuple[int, int]]:
        return self.inputs

    def output_seeds(self) -> list[list[int]]:
        return self.outputs


def _single_storages(program: BlockProgram, precision: str) -> tuple[list[bool], set[int]]:
    """Which storages, and which nodes computed by scalar instructions, are in single precision,
    by the rules of :mod:`~pytenscalc.codegen.core.precisions` (a storage that several
    instructions write is double when one of them computes in double).

    Args:
        program (BlockProgram): the instructions.
        precision (str): the default precision.

    Returns:
        tuple[list[bool], set[int]]: a boolean for each storage, and the nodes.
    """
    count = len(program.storages)
    nodes: set[int] = set()
    # storages written from single values and from double ones (neither: a constant)
    from_single, from_double = [False] * count, [False] * count
    graph = program.graph
    kinds = [
        conversion(i.type, i.parameters) if i.type != "scalar" else None
        for i in program.instructions
    ]
    default = precision == "single"
    if not default and "single" not in kinds:
        return from_single, nodes
    node_flags: dict[int, tuple[bool, bool]] = {}  # of the scalar nodes
    # the (targets, operands) of each instruction
    accesses: list[tuple[list[int], list[int]]] = []
    for instruction, kind in zip(program.instructions, kinds):
        if instruction.type == "scalar":
            k, targets = instruction.parameters
            operands = [
                view.storage
                for i in graph.operands[k]
                if i not in node_flags
                for view in program.views[i]
            ]
            flags = [node_flags[i] for i in graph.operands[k] if i in node_flags]
            targets = list(targets)
        else:
            assert instruction.target is not None
            targets = [instruction.target.storage]
            operands = [a.storage for a in instruction.operands]
            flags = []
        accesses.append((targets, operands))
        if instruction.type == "set":
            is_single, is_double = default, not default
        elif kind == "double":
            is_single, is_double = False, True
        elif kind == "single":
            is_single, is_double = True, False
        else:
            is_single = any(from_single[s] for s in operands) or any(f[0] for f in flags)
            is_double = any(from_double[s] for s in operands) or any(f[1] for f in flags)
        if instruction.type == "scalar":
            node_flags[k] = (is_single, is_double)
            if is_single and not is_double:
                nodes.add(k)
        for s in targets:
            from_single[s] |= is_single
            from_double[s] |= is_double
    single = [a and not b for a, b in zip(from_single, from_double)]
    readers: list[set[bool]] = [set() for _ in range(count)]
    for (targets, operands), instruction in zip(reversed(accesses), reversed(program.instructions)):
        for s in targets:
            if not from_single[s] and not from_double[s]:  # a constant
                single[s] = readers[s] == {True} or (default and not readers[s])
        result = (
            instruction.parameters[0] in nodes
            if instruction.type == "scalar"
            else single[targets[0]]
        )
        for s in operands:
            readers[s].add(result)
    return single, nodes


def generate_c_blocks(
    code: Computation,
    prefix: str = "tc",
    extra_source: str = "",
    extra_header: str = "",
    options: COptions | None = None,
    **overrides: Any,
) -> BlockCCode:
    """C source and header of a computation, from its block instructions (the backend
    ``c-blocks``; see the module's docstring).

    Args:
        code (Computation): the declarations.
        prefix (str): prefix of the names of the struct and of the functions (a C identifier).
        extra_source (str): C code appended to the source (it may call the functions).
        extra_header (str): declarations appended to the header.
        options (COptions | None): the options
            (:class:`~pytenscalc.codegen.backends.c.c_backend.COptions`; this generator reads
            ``max_operands_per_function``, ``min_instructions_for_loop``, for the scalar
            instructions of the factorizations, ``ldl_ordering``, ``fuse_nests`` and
            ``unroll_loops``, where None writes no unrolled loops); with
            ``ldl_ordering="stages"``, an ``ldl`` whose consumers are only ``ldl_d`` and
            ``solve`` of one vector, and an ``lu`` whose consumers are only ``solve`` of one
            vector, are written as the stage programs (:mod:`~pytenscalc.codegen.core.stage_ldl`,
            :mod:`~pytenscalc.codegen.core.stage_lu`), the others with minimum degree; fused
            nests (:func:`_fuse_nests`) compute the same values bit for bit.
        **overrides (Any): fields of ``COptions`` that change ``options``.

    Returns:
        BlockCCode: the source, the header and the program.
    """
    if not prefix.isidentifier() or not prefix.isascii():
        raise ValueError(f"the prefix must be a C identifier (not {prefix!r})")
    options = c_options(options, overrides)
    max_operands_per_function = options.max_operands_per_function
    min_instructions_for_loop = options.min_instructions_for_loop
    unroll = options.unroll_loops or 1
    graph = code.graph()
    program = block_instructions(graph, block_sparsities(graph, ldl_ordering=options.ldl_ordering))
    warn_scalar_nodes(program)
    storages = program.storages
    storage_count = len(storages)
    # storages that loop nests read: a factor written into storages no loop nest reads (only the
    # scalar nodes, which take its instructions) needs neither copies nor memory there
    read_by_nests = {
        access.storage
        for instruction in program.instructions
        if instruction.type != "scalar"
        for access in instruction.operands
    }
    unread_factors = {
        storage
        for instruction in program.instructions
        if instruction.type == "scalar"
        and graph.nodes[instruction.parameters[0]].kind in _FACTORS
        and not read_by_nests.intersection(instruction.parameters[1])
        for storage in instruction.parameters[1]
    }
    single, single_nodes = _single_storages(program, code.precision)
    # positions in m; those of the values in single precision, from SINGLE_BASE on, move to f
    # when the code is written (place_singles)
    base: list[int] = []
    total = 0
    single_total = SINGLE_BASE
    for s, storage in enumerate(storages):
        base.append(single_total if single[s] else total)
        if s not in unread_factors:
            if single[s]:
                single_total += storage.size
            else:
                total += storage.size
    by_base = sorted(range(storage_count), key=lambda s: (base[s], s))
    sorted_base = [base[s] for s in by_base]

    # ------------------------------------------------------------------
    # the scalar nodes: their instructions and the positions of their values
    # ------------------------------------------------------------------
    table = InstructionTable()
    position: list[int] = []  # position in m of each instruction of the table
    owner: list[int] = []  # the scalar unit that computes it (-1 for an operand entry)
    entry_of: dict[tuple, int] = {}  # an operand entry's instruction, by class and node
    found: dict[int, Sparsity] = {}  # the sparsity of each scalar node, in table ids
    scalar_unit_of: dict[int, int] = {}  # node -> index of its scalar unit among the scalar units

    equal = EqualEntries(program)
    islands: dict[int, _StageIsland] = {}  # ldl nodes factored on stages
    consumers: dict[int, list[int]] = {}
    for c in range(len(graph.nodes)):
        for i in graph.operands[c]:
            consumers.setdefault(i, []).append(c)

    def entry(p: int) -> int:
        # one set per class of equal entries in each scalar node, read at the first position
        # met (a class shared with an earlier node could add a read of another storage)
        storage = storage_of(p)
        key = (equal.key(storage, p - base[storage]), len(scalar_units))
        if key not in entry_of:
            entry_of[key] = table.add("set", ("m", p))
            position.append(p)
            owner.append(-1)
        return entry_of[key]

    def storage_of(p: int) -> int:
        return by_base[bisect.bisect_right(sorted_base, p) - 1]

    units: list[_Unit] = []
    scalar_units: list[int] = []  # unit index of each scalar node, in order
    # classes: storages, then one per scalar unit
    scalar_instructions = [i for i in program.instructions if i.type == "scalar"]
    parent, find = _union_find(storage_count + len(scalar_instructions))
    set_instructions: dict[str, list[BlockInstruction]] = {}
    nest_count = 0
    constants: list[str] = []
    starts, dropped_fills = _accumulator_starts(program.instructions)
    for index, instruction in enumerate(program.instructions):
        if instruction.type == "set":
            set_instructions.setdefault(instruction.parameters[0], []).append(instruction)
            continue
        if instruction.type != "scalar":
            target = instruction.target
            assert target is not None
            name = f"tc_constant{len(constants)}"
            if instruction.type == "load_array":
                values = ",".join(_number(v) for v in instruction.parameters)
                constants.append(f"static const double {name}[]={{{values}}};")
            if index in dropped_fills:
                lines = []
            else:
                lines = _nest_code(instruction, base, name, starts.get(index), unroll)
            unit = _Unit(index, target.storage, {a.storage for a in instruction.operands})
            if lines:
                unit.items.append(("\n".join(lines), len(instruction.operands) + 1))
                nest_count += 1
            units.append(unit)
            continue

        # a scalar node
        k, node_storages = instruction.parameters
        node = graph.nodes[k]
        unit_class = storage_count + len(scalar_units)
        scalar_unit_of[k] = len(scalar_units)
        scalar_units.append(len(units))
        node_total = single_total if k in single_nodes else total
        stage_unit = _stage_unit(
            index, k, unit_class, program, base, islands, node_total, consumers
        )
        if stage_unit is not None:
            unit, node_total = stage_unit
            if k in single_nodes:
                single_total = node_total
            else:
                total = node_total
            for s in node_storages:
                parent[find(s)] = find(unit_class)
            units.append(unit)
            continue
        args = []
        for i in graph.operands[k]:
            if i in found:
                args.append(found[i])
                continue
            shape = graph.nodes[i].shape
            indices = []
            ids = []
            for block, view in zip(program.blocks.sparsities[i].blocks, program.views[i]):
                indices.append(_ravel_block(block, shape))
                where = base[view.storage] + _positions(view, _grid(block.counts))
                ids.append([entry(int(p)) for p in where])
            empty = [np.zeros(0, dtype=np.int64)]
            args.append(
                _sparsity(
                    shape,
                    np.concatenate(indices + empty),
                    np.concatenate([np.asarray(a, dtype=np.int64) for a in ids] + empty),
                )
            )
        before = len(table)
        if node.kind == "ldl" and k in program.blocks.orderings:
            # in the order the blocks' fallback found, which depends only on the pattern (the
            # ordering is most of the time); LU orders again, since its pivots come from random
            # values that differ where equal entries share an instruction
            result = factorize(
                node.kind, args[0], table, node.parameters or 0.0, program.blocks.orderings[k]
            )
        else:
            result = _scalarize_node(node, args, table)
        found[k] = result
        new = len(table) - before
        position.extend([-1] * new)
        owner.extend([len(scalar_units) - 1] * new)
        copies: list[tuple[int, int]] = []  # (position, instruction) still to copy
        shape = node.shape
        blocks = program.blocks.sparsities[k].blocks
        matches = not (
            node.kind in _FACTORS
            and len(blocks)
            and not np.array_equal(
                result.indices,
                np.sort(np.concatenate([_ravel_block(block, shape) for block in blocks])),
            )
        )
        if unread_factors.intersection(node_storages):
            matches = False
        if matches:
            for block, storage in zip(blocks, node_storages):
                linear = _ravel_block(block, shape)
                where = np.searchsorted(result.indices, linear)
                if not np.array_equal(result.indices[where], linear):
                    raise RuntimeError("internal error: blocks of a scalar node do not match")
                for offset, instruction_id in enumerate(result.instructions[where].tolist()):
                    p = base[storage] + offset
                    if instruction_id >= before and position[instruction_id] < 0:
                        position[instruction_id] = p
                    else:
                        copies.append((p, instruction_id))
        for instruction_id in range(before, len(table)):
            if position[instruction_id] < 0:
                position[instruction_id] = node_total
                node_total += 1
        if k in single_nodes:
            single_total = node_total
        else:
            total = node_total
        unit = _Unit(index, unit_class)
        for s in node_storages:
            parent[find(s)] = find(unit_class)
        computed = list(range(before, len(table)))
        reads = set()
        for instruction_id in computed:
            for operand in table.operands[instruction_id]:
                if operand < before:
                    reads.add(operand)
        reads.update(i for _, i in copies)
        for operand in reads:
            if owner[operand] < 0:
                unit.reads.add(storage_of(position[operand]))
            elif owner[operand] != len(scalar_units) - 1:
                unit.reads.add(storage_count + owner[operand])
        runs = _periodic_runs(computed, table, position, min_instructions_for_loop)
        position_array = np.asarray(position, dtype=np.int64)  # shape: (instructions,)
        for run in runs:
            if isinstance(run, _Periodic):
                operand_count = sum(len(table.operands[k]) + 1 for k in run.body)
                unit.items.append(("  " + _periodic_loop(run, table, position), operand_count))
                unit.loops = True
                continue
            first = run[0]
            if len(run) > 1:
                unit.items.append(
                    ("  " + _loop(run, table, position_array), len(table.operands[first]) + 1)
                )
                unit.loops = True
                continue
            operand_slots = [position[i] for i in table.operands[first]]
            block_text = _reduction(
                position[first],
                table.types[first],
                table.parameters[first],
                operand_slots,
                min_instructions_for_loop,
            )
            if block_text is None:
                block_text = _statement(
                    f"m[{position[first]}]",
                    table.types[first],
                    table.parameters[first],
                    [f"m[{i}]" for i in operand_slots],
                )
            unit.items.append(("  " + block_text, len(operand_slots) + 1))
        pairs = [(p, position[i]) for p, i in copies]
        for line in _periodic_assignments(pairs, min_instructions_for_loop):
            if line.lstrip().startswith("for (i=0;"):
                unit.loops = True
            unit.items.append((line, 2 * max(1, line.count("="))))
        units.append(unit)

    # ------------------------------------------------------------------
    # dependency groups over the units
    # ------------------------------------------------------------------
    class_count = storage_count + len(scalar_units)
    variables = code.input_variables()
    set_names = [v.name for v in variables]
    bit_of = {name: b for b, name in enumerate(set_names)}
    input_seeds = [
        (find(instruction.target.storage), bit_of[name])
        for name, instructions in set_instructions.items()
        if name in bit_of
        for instruction in instructions
        if instruction.target is not None
    ]
    unit_class = [find(unit.target) for unit in units]
    unit_reads = [sorted({find(c) for c in unit.reads}) for unit in units]

    def node_classes(expression) -> set[int]:
        k = graph.index[ExpressionKey(expression)]
        if k in scalar_unit_of:
            return {find(storage_count + scalar_unit_of[k])}
        return {find(view.storage) for view in program.views[k]}

    outputs = [(d.name, d.expressions) for d in code.gets]
    outputs += [(d.name, d.sources) for d in code.copies]
    output_seeds = [
        sorted({c for expression in expressions for c in node_classes(expression)})
        for _, expressions in outputs
    ]
    dependencies = dependency_groups(
        _UnitGraph(unit_class, unit_reads, class_count, input_seeds, output_seeds)
    )
    groups = dependencies.groups
    if options.fuse_nests:
        nest_count -= _fuse_nests(groups, units, program, base, unroll, single)
    group_inputs = dependencies.group_inputs
    output_groups = {name: g for (name, _), g in zip(outputs, dependencies.output_groups)}

    # ------------------------------------------------------------------
    # the C code
    # ------------------------------------------------------------------
    state = f"{prefix}_state"
    group_count = len(groups)
    single_count = single_total - SINGLE_BASE
    functions: list[str] = []
    operand_count = 0
    for g, group in enumerate(groups):
        parts: list[list[tuple[str, int]]] = [[]]
        loops: list[bool] = [False]
        count = 0
        for u in group:
            unit = units[u]
            for text, size in unit.items:
                operand_count += size - 1
                if parts[-1] and count + size > max_operands_per_function:
                    parts.append([])
                    loops.append(False)
                    count = 0
                parts[-1].append((text, size))
                loops[-1] = loops[-1] or (unit.loops and text.lstrip().startswith("for (i="))
                count += size
        for p, part in enumerate(parts):
            lines = [f"TC_NOINLINE static void group{g}_{p}(double *m)", "{"]
            if loops[p]:
                lines.append("  ptrdiff_t i;")
            lines += [place_singles(text) for text, _ in part]
            lines.append("}")
            functions.append("\n".join(lines))
        calls = "".join(f"  group{g}_{p}(m);\n" for p in range(len(parts)))
        functions.append(f"static void group{g}(double *m)\n{{\n{calls}}}")

    def compute(name: str) -> list[str]:
        return [f"  if (!valid[{g}]) {{ group{g}(m); valid[{g}]=1; }}" for g in output_groups[name]]

    def invalidate(names: set[str]) -> list[str]:
        bits = 0
        for name in names:
            bits |= 1 << bit_of[name] if name in bit_of else 0
        return [f"  valid[{g}]=0;" for g, mask in enumerate(group_inputs) if mask & bits]

    def outputs_of(expression) -> list[tuple[AffineBlock, Access]]:
        k = graph.index[ExpressionKey(expression)]
        result = found.get(k)
        if isinstance(result, FactorSparsity) or graph.nodes[k].kind in _FACTORS:
            raise TypeError(f"the C backend cannot return a factorization ({expression.kind})")
        return list(zip(program.blocks.sparsities[k].blocks, program.views[k]))

    def linear(block, shape: tuple[int, ...]) -> tuple[int, tuple[int, ...]]:
        """Row-major index of a block's entries: ``offset + steps . k``."""
        row = row_major_strides(shape)
        offset = sum(s * r for s, r in zip(block.start, row))
        steps = tuple(sum(s * r for s, r in zip(step, row)) for step in block.steps)
        return offset, steps

    io_nests = 0
    prototypes: list[str] = []
    definitions: list[str] = []

    def export(signature: str, body: list[str]) -> None:
        prototypes.append(f"TC_EXPORT {signature};")
        definitions.append(f"TC_EXPORT {signature}\n{{\n" + "\n".join(body) + "\n}")

    for signature, body in lifecycle_functions(prefix, total, group_count, single_count):
        export(signature, body)

    for declaration in code.sets:
        name = declaration.variable.name
        body = [_STATE_LOCALS]
        for instruction in set_instructions.get(name, []):
            _, offset, steps = instruction.parameters
            target = instruction.target
            assert target is not None
            body += _copy_code(
                "m",
                (base[target.storage] + target.offset, target.strides),
                "value",
                (offset, steps),
                instruction.counts,
            )
            io_nests += 1
        body = [place_singles(line) for line in body]
        body.append("  (void)value;")
        body += invalidate({name})
        export(f"void {prefix}_{declaration.name}({state} *s, const double *value)", body)

    for declaration in code.gets:
        arguments = "".join(f", double *out{j}" for j in range(len(declaration.expressions)))
        body = [_STATE_LOCALS] + compute(declaration.name)
        for j, expression in enumerate(declaration.expressions):
            size = math.prod(expression.shape)
            outputs = outputs_of(expression)
            if sum(block.size for block, _ in outputs) < size:  # structural zeros to write
                body.append(f"  memset(out{j},0,{size}*sizeof(double));")
            for block, view in outputs:
                body += _copy_code(
                    f"out{j}",
                    linear(block, expression.shape),
                    "m",
                    (base[view.storage] + view.offset, view.strides),
                    block.counts,
                )
                io_nests += 1
        body = [place_singles(line) for line in body]
        export(f"void {prefix}_{declaration.name}({state} *s{arguments})", body)

    buffer_size = 1
    for declaration in code.copies:
        body = [_STATE_LOCALS, "  double *t=s->copy;"] + compute(declaration.name)
        starts = []
        position_in_buffer = 0
        for source in declaration.sources:
            size = math.prod(source.shape)
            starts.append(position_in_buffer)
            outputs = outputs_of(source)
            if sum(block.size for block, _ in outputs) < size:  # structural zeros to copy
                body.append(f"  memset(t+{position_in_buffer},0,{size}*sizeof(double));")
            for block, view in outputs:
                offset, steps = linear(block, source.shape)
                body += _copy_code(
                    "t",
                    (position_in_buffer + offset, steps),
                    "m",
                    (base[view.storage] + view.offset, view.strides),
                    block.counts,
                )
                io_nests += 1
            position_in_buffer += size
        buffer_size = max(buffer_size, position_in_buffer)
        for destination, start in zip(declaration.destinations, starts):
            for instruction in set_instructions.get(destination.name, []):
                _, offset, steps = instruction.parameters
                target = instruction.target
                assert target is not None
                body += _copy_code(
                    "m",
                    (base[target.storage] + target.offset, target.strides),
                    "t",
                    (start + offset, steps),
                    instruction.counts,
                )
                io_nests += 1
        body += invalidate({d.name for d in declaration.destinations})
        body = [place_singles(line) for line in body]
        export(f"void {prefix}_{declaration.name}({state} *s)", body)

    header = state_header(
        prefix,
        total,
        group_count,
        buffer_size,
        prototypes,
        extra_header,
        single_count,
    )
    lines = source_preamble(prefix)
    preamble = len(lines)
    if constants:
        lines.append("\n".join(constants))
    lines += functions
    lines += definitions
    if single_count:
        lines = [with_singles(part) for part in lines]
        lines.insert(preamble, FLUSH_SUBNORMALS)
    instruction_count = sum(len(units[u].items) for group in groups for u in group)
    return BlockCCode(
        join_source(lines, extra_source),
        header,
        program,
        base,
        [[units[u].instruction for u in group] for group in groups],
        total,
        instruction_count,
        operand_count,
        nest_count + io_nests,
        len(table) - len(entry_of),
        [
            text
            for group in groups
            for u in group
            if program.instructions[units[u].instruction].type != "scalar"
            for text, _ in units[u].items
        ],
        [
            units[u].fused or [units[u].instruction]
            for group in groups
            for u in group
            if program.instructions[units[u].instruction].type != "scalar"
            for _ in units[u].items
        ],
        single_count,
    )
