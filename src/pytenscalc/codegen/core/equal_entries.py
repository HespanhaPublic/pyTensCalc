"""Equal entries of the storages of a block program, found from the loop nests' descriptors.

The scalar nodes of a :class:`~pytenscalc.codegen.core.block_instructions.BlockProgram` (the
factorizations and the solves) read their operands entry by entry. On the backend ``c``, entries
with equal values are one scalar instruction, so the products and divisions on them are found once;
on ``c-blocks``, each position of a storage was one ``set``. This module finds which positions hold
equal values, so that ``c-blocks`` can read each value once. Three kinds matter, and only together
(measured on the benchmarks against an oracle that knew every equal entry): constants, a scalar copied on a
diagonal, values repeated at every stage of a horizon.

**Regions.** The steps of a storage that assign (do not accumulate) write disjoint parts of it,
each a box of loop coordinates: a *region*. Each region records

- the coordinates along which its values do not change (*invariant*): those along which every
  operand of its steps reads the same value (a stride 0, or a move along an invariant coordinate of
  the operand's region);
- its *source*, when it is a copy of another access (a ``product`` of sign 1 with one operand):
  its entries are then the source's entries;
- its *constant* value, when its steps compute one from ``load`` values.

An accumulating step keeps a region's coordinate invariant when the step covers every line along
it and adds values that do not change along it. A step that covers a slice of a region (some
coordinates fixed) first splits the region along those coordinates, when they have at most
``MAX_SPLIT`` values in all, so that the slice keeps its own constant. Any other step (an access
that does not map coordinate by coordinate onto one region, a triangle) clears what it touches.

**Classes.** :meth:`EqualEntries.key` gives each position a key: the constant, the key of the
source's entry, or the region's position with its invariant coordinates set to 0. Positions with
the same key hold equal values. The analysis reads only the steps' descriptors; the keys are
computed entry by entry, for the entries the scalar nodes read (whose scalar instructions cost as
much anyway).
"""

from __future__ import annotations

import functools
import itertools
import math
from dataclasses import dataclass, replace

import numpy as np

from .block_instructions import Access, BlockInstruction, BlockProgram, _grid, _positions
from .blocks import MAX_SPLIT

# a key of a class of equal entries: ("constant", value) or ("position", storage, position)
Key = tuple


@dataclass(frozen=True)
class _Region:
    """A part of a storage written by one assigning step.

    Attributes:
        offset (int): position at the region's coordinates 0.
        strides (tuple[int, ...]): position step of each coordinate (none 0).
        counts (tuple[int, ...]): number of values of each coordinate.
        invariant (frozenset[int]): coordinates along which the values do not change.
        source (Access | None): for a copy, where the entry at coordinates ``m`` is read:
            ``source.offset + source.strides . m``.
        constant (float | None): the value of every entry, when known.
        exact (bool): False when the region is not a box (a triangle): no position is then
            mapped onto its coordinates.
    """

    offset: int
    strides: tuple[int, ...]
    counts: tuple[int, ...]
    invariant: frozenset[int] = frozenset()
    source: Access | None = None
    constant: float | None = None
    exact: bool = True

    @functools.cached_property
    def last(self) -> int:
        """The largest position of the region's box, when its strides are positive."""
        return self.offset + sum(s * (n - 1) for s, n in zip(self.strides, self.counts))

    def digits(self, position: int) -> list[int] | None:
        """The coordinates of a position of the region's box, or None if it is not in it."""
        rest = position - self.offset
        result = [0] * len(self.strides)
        for j in sorted(range(len(self.strides)), key=lambda j: -self.strides[j]):
            if rest < 0:
                return None
            result[j], rest = divmod(rest, self.strides[j])
            if result[j] >= self.counts[j]:
                return None
        return result if rest == 0 else None

    @functools.cached_property
    def radix(self) -> bool:
        """Whether the box's positions are a mixed radix system (each coordinate's stride at
        least the span of the smaller ones), so that :meth:`digits` is exact."""
        order = sorted(range(len(self.strides)), key=lambda j: self.strides[j])
        span = 1
        for j in order:
            if self.strides[j] < span:
                return False
            span = self.strides[j] * self.counts[j]
        return True


@dataclass(frozen=True)
class _Map:
    """An access mapped onto a region's coordinates, coordinate by coordinate.

    Attributes:
        region (int): the region's index in its storage.
        start (tuple[int, ...]): the region's coordinates of the access's offset.
        coefficients (tuple[tuple[int, ...], ...]): for each coordinate of the access, the
            change of each region coordinate per unit step.
    """

    region: int
    start: tuple[int, ...]
    coefficients: tuple[tuple[int, ...], ...]


def _stride_digits(stride: int, region: _Region) -> tuple[int, ...] | None:
    """The change of the region's coordinates for one step of ``stride`` (no carry), or None."""
    sign = 1 if stride >= 0 else -1
    digits = region.digits(region.offset + abs(stride))
    if digits is None:
        return None
    return tuple(sign * d for d in digits)


def _map(access: Access, counts: tuple[int, ...], region: _Region, index: int) -> _Map | None:
    """Map an access over a box onto one region: every position it reads is in the region, and
    each of its coordinates moves the region's coordinates by fixed amounts."""
    if not region.exact or not region.offset <= access.offset <= region.last or not region.radix:
        return None
    start = region.digits(access.offset)
    if start is None:
        return None
    coefficients = []
    low = list(start)
    high = list(start)
    for stride, count in zip(access.strides, counts):
        if stride == 0 or count == 1:
            coefficients.append((0,) * len(start))
            continue
        digits = _stride_digits(stride, region)
        if digits is None:
            return None
        coefficients.append(digits)
        for j, d in enumerate(digits):
            if d > 0:
                high[j] += d * (count - 1)
            else:
                low[j] += d * (count - 1)
    if any(lo < 0 for lo in low) or any(hi >= n for hi, n in zip(high, region.counts)):
        return None
    return _Map(index, tuple(start), tuple(coefficients))


class EqualEntries:
    """The regions of every storage of a block program, and the keys of its entries (see the
    module's docstring).

    Attributes:
        program (BlockProgram): the program.
        regions (list[list[_Region]]): the regions of each storage (none for the storages of the
            scalar nodes, whose entries are all different).
        owners (dict[int, np.ndarray]): for the storages whose keys were asked, the region of
            each position (-1 for none); shape: (storage size,).
        keys (dict[tuple[int, int], Key]): the keys found, by storage and position.
    """

    program: BlockProgram
    regions: list[list[_Region]]
    owners: dict[int, np.ndarray]
    keys: dict[tuple[int, int], Key]

    def __init__(self, program: BlockProgram) -> None:
        self.program = program
        self.regions = [[] for _ in program.storages]
        self.owners = {}
        self.keys = {}
        for instruction in program.instructions:
            if instruction.target is not None:
                earlier = len(self.regions[instruction.target.storage])
                for piece in self._cut(instruction, MAX_SPLIT):
                    self._step(piece, earlier)

    # ------------------------------------------------------------------
    # the regions, step by step
    # ------------------------------------------------------------------

    def _find(self, access: Access, counts: tuple[int, ...]) -> _Map | None:
        """Map an access onto the one region of its storage that holds all it reads."""
        for index, region in enumerate(self.regions[access.storage]):
            found = _map(access, counts, region, index)
            if found is not None:
                return found
        return None

    def _operand_invariant(self, access: Access, counts: tuple[int, ...]) -> list[bool]:
        """For each loop coordinate, whether the operand reads the same value along it."""
        result = [stride == 0 or count == 1 for stride, count in zip(access.strides, counts)]
        if all(result):
            return result
        found = self._find(access, counts)
        if found is None:
            return result
        region = self.regions[access.storage][found.region]
        if region.constant is not None:
            return [True] * len(counts)
        return [
            all(j in region.invariant for j, d in enumerate(digits) if d)
            for digits in found.coefficients
        ]

    def _constant(self, access: Access, counts: tuple[int, ...]) -> float | None:
        """The value of every entry an operand reads, when it is a known constant."""
        if access.storage < 0:
            return None
        found = self._find(access, counts)
        if found is None:
            return None
        return self.regions[access.storage][found.region].constant

    def _value(self, instruction: BlockInstruction) -> tuple[list[bool], float | None]:
        """The loop coordinates along which a step's values do not change, and its constant
        value (None if unknown)."""
        counts = instruction.counts
        type_ = instruction.type
        parameters = instruction.parameters
        if type_ == "load":
            return [True] * len(counts), float(parameters) + 0.0
        if type_ == "load_array":
            if len(set(parameters)) == 1:
                return [True] * len(counts), float(parameters[0]) + 0.0
            return [count == 1 for count in counts], None
        if type_ == "set":
            _, _, steps = parameters
            return [s == 0 or n == 1 for s, n in zip(steps, counts)], None
        invariant = [True] * len(counts)
        for access in instruction.operands:
            invariant = [
                a and b for a, b in zip(invariant, self._operand_invariant(access, counts))
            ]
        target = instruction.target
        assert target is not None
        summed = any(s == 0 and n > 1 for s, n in zip(target.strides, counts))
        if summed or type_ not in ("product", "sum"):
            return invariant, None
        values = [self._constant(access, counts) for access in instruction.operands]
        if any(v is None for v in values):
            return invariant, None
        if type_ == "product":
            return invariant, parameters * math.prod(values) + 0.0  # type: ignore[arg-type]
        total = 0.0
        first = 0
        for sign, factors in parameters:
            total += sign * math.prod(values[first : first + factors])  # type: ignore[arg-type]
            first += factors
        return invariant, total + 0.0

    def _cut(self, instruction: BlockInstruction, budget: int) -> list[BlockInstruction]:
        """Cut a step into the values of a loop coordinate (at most ``budget`` pieces in all)
        while an operand reads entries of several regions, or an accumulating step writes in
        several, so that each piece reads in one region of each operand (the slices of
        different constants, say) and accumulates in one."""
        if instruction.triangle is not None:
            return [instruction]
        counts = instruction.counts
        accesses = list(instruction.operands)
        if instruction.accumulate and instruction.target is not None:
            accesses.append(instruction.target)  # it must write in one region too
        for access in accesses:
            if all(s == 0 or n == 1 for s, n in zip(access.strides, counts)):
                continue
            if not self.regions[access.storage] or self._find(access, counts) is not None:
                continue
            choices = [
                i for i, (s, n) in enumerate(zip(access.strides, counts)) if s and 1 < n <= budget
            ]
            if not choices:
                return [instruction]
            i = min(choices, key=lambda c: counts[c])

            def shifted(a: Access, v: int, i: int = i) -> Access:
                return replace(a, offset=a.offset + a.strides[i] * v)

            result = []
            for v in range(counts[i]):
                target = instruction.target
                assert target is not None
                piece = replace(
                    instruction,
                    counts=counts[:i] + (1,) + counts[i + 1 :],
                    target=shifted(target, v),
                    operands=tuple(shifted(a, v) for a in instruction.operands),
                )
                result += self._cut(piece, budget // counts[i])
            return result
        return [instruction]

    def _step(self, instruction: BlockInstruction, earlier: int) -> None:
        """Update the regions of a storage with one of its steps (or a piece of one); the
        storage's first ``earlier`` regions are those of the steps before."""
        target = instruction.target
        assert target is not None
        storage = target.storage
        counts = instruction.counts
        moving = [j for j, (s, n) in enumerate(zip(target.strides, counts)) if s != 0]
        if not instruction.accumulate:
            invariant, constant = self._value(instruction)
            source = None
            if (
                instruction.type == "product"
                and instruction.parameters == 1
                and len(instruction.operands) == 1
                and instruction.triangle is None
                and len(moving) == len(counts)
            ):
                source = instruction.operands[0]
            region = _Region(
                target.offset,
                tuple(target.strides[j] for j in moving),
                tuple(counts[j] for j in moving),
                frozenset(n for n, j in enumerate(moving) if invariant[j]),
                source,
                constant,
                instruction.triangle is None
                and len(moving) == len(counts)
                and all(s > 0 for s in target.strides),
            )
            regions = self.regions[storage]
            same = [
                n
                for n, r in enumerate(regions[:earlier])
                if (r.offset, r.strides, r.counts) == (region.offset, region.strides, region.counts)
            ]
            if same:
                # the step writes again a whole region (a fill, then the values): replace it
                regions[same[0]] = region
                self.owners.pop(storage, None)
                return
            if earlier:
                # a step that may write again entries of earlier regions: forget them
                self._clear(storage, target, counts, earlier)
            regions.append(region)
            self.owners.pop(storage, None)
            return
        if instruction.triangle is not None:
            self._clear(storage, target, counts)
            return
        found = self._find(target, counts)
        if found is None:
            self._clear(storage, target, counts)
            return
        found = self._split(storage, found, target, counts)
        if found is None:
            self._clear(storage, target, counts)
            return
        region = self.regions[storage][found.region]
        invariant, constant = self._value(instruction)
        # the region's coordinates the step covers whole, one loop coordinate each
        covered: dict[int, int] = {}
        hits = [0] * len(region.counts)
        for i, digits in enumerate(found.coefficients):
            for j, d in enumerate(digits):
                if d:
                    hits[j] += 1
        for i, digits in enumerate(found.coefficients):
            nonzero = [j for j, d in enumerate(digits) if d]
            if len(nonzero) != 1:
                continue
            j = nonzero[0]
            whole = counts[i] == region.counts[j] and (
                (digits[j] == 1 and found.start[j] == 0)
                or (digits[j] == -1 and found.start[j] == region.counts[j] - 1)
            )
            if whole and hits[j] == 1:
                covered[j] = i
        kept = frozenset(j for j in region.invariant if j in covered and invariant[covered[j]])
        whole_region = all(j in covered or n == 1 for j, n in enumerate(region.counts))
        new_constant = None
        if whole_region and region.constant is not None and constant is not None:
            new_constant = region.constant + constant + 0.0
        self.regions[storage][found.region] = replace(
            region,
            invariant=frozenset(range(len(region.counts))) if new_constant is not None else kept,
            source=None,
            constant=new_constant,
        )

    def _split(
        self, storage: int, found: _Map, target: Access, counts: tuple[int, ...]
    ) -> _Map | None:
        """Cut a region, along each coordinate that a step covers in part, into the ranges
        before, inside and after the step's (at most ``MAX_SPLIT`` pieces), and map the step
        onto the piece it writes.

        A coordinate is cut when no loop coordinate of the step moves it (a slice), or exactly
        one moves it by one unit per step (a range); not when several move it (a diagonal)."""
        region = self.regions[storage][found.region]
        ranges: dict[int, tuple[int, int]] = {}  # coordinate -> the step's [first, last]
        for j, n in enumerate(region.counts):
            moving = [
                (digits[j], count) for digits, count in zip(found.coefficients, counts) if digits[j]
            ]
            if not moving:
                first, last = found.start[j], found.start[j]
            elif len(moving) == 1 and abs(moving[0][0]) == 1:
                step, count = moving[0]
                other = found.start[j] + step * (count - 1)
                first, last = min(found.start[j], other), max(found.start[j], other)
            else:
                continue
            if (first, last) != (0, n - 1):
                ranges[j] = (first, last)
        if not ranges:
            return found
        cuts = {
            j: [
                (a, b)
                for a, b in ((0, first - 1), (first, last), (last + 1, region.counts[j] - 1))
                if a <= b
            ]
            for j, (first, last) in ranges.items()
        }
        if math.prod(len(c) for c in cuts.values()) > MAX_SPLIT:
            return found
        axes = list(cuts)
        pieces = []
        for choice in itertools.product(*(cuts[j] for j in axes)):
            offset = region.offset
            piece_counts = list(region.counts)
            source = region.source
            for j, (a, b) in zip(axes, choice):
                offset += region.strides[j] * a
                piece_counts[j] = b - a + 1
                if source is not None:
                    source = replace(source, offset=source.offset + source.strides[j] * a)
            pieces.append(replace(region, offset=offset, counts=tuple(piece_counts), source=source))
        regions = self.regions[storage]
        regions[found.region : found.region + 1] = pieces
        self.owners.pop(storage, None)
        return self._find(target, counts)

    def _clear(
        self, storage: int, target: Access, counts: tuple[int, ...], limit: int | None = None
    ) -> None:
        """Forget what is known of the regions a step may touch (among the first ``limit``)."""
        # from the strides: a loop can run billions of times (the product of large matrices)
        ends = [stride * (count - 1) for stride, count in zip(target.strides, counts)]
        low = target.offset + sum(min(end, 0) for end in ends)
        high = target.offset + sum(max(end, 0) for end in ends)
        regions = self.regions[storage]
        for index, region in enumerate(regions[:limit]):
            ends = [region.offset] + [
                region.offset + sum(s * (n - 1) for s, n in zip(region.strides, region.counts))
            ]
            if max(ends) >= low and min(ends) <= high:
                regions[index] = replace(
                    region, invariant=frozenset(), source=None, constant=None, exact=False
                )

    # ------------------------------------------------------------------
    # the keys of the entries
    # ------------------------------------------------------------------

    def _owner(self, storage: int) -> np.ndarray:
        """The region of each position of a storage (-1 for none)."""
        owner = self.owners.get(storage)
        if owner is None:
            owner = np.full(self.program.storages[storage].size, -1, dtype=np.int64)
            for index, region in enumerate(self.regions[storage]):
                access = Access(storage, region.offset, region.strides)
                owner[_positions(access, _grid(region.counts))] = index
            self.owners[storage] = owner
        return owner

    def key(self, storage: int, position: int) -> Key:
        """The key of an entry: entries with the same key hold equal values.

        Args:
            storage (int): the storage.
            position (int): the position in it.

        Returns:
            Key: ``("constant", value)`` or ``("position", storage, position)``.
        """
        found = self.keys.get((storage, position))
        if found is not None:
            return found
        chain = []  # entries whose key is that of the last one
        result: Key | None = None
        while result is None:
            chain.append((storage, position))
            index = int(self._owner(storage)[position]) if self.regions[storage] else -1
            region = self.regions[storage][index] if index >= 0 else None
            digits = region.digits(position) if region is not None and region.exact else None
            if region is None or digits is None:
                result = ("position", storage, position)
            elif region.constant is not None:
                result = ("constant", region.constant)
            elif region.source is not None:
                source = region.source
                storage = source.storage
                position = source.offset + sum(s * d for s, d in zip(source.strides, digits))
                result = self.keys.get((storage, position))
            else:
                canonical = region.offset + sum(
                    s * d
                    for j, (s, d) in enumerate(zip(region.strides, digits))
                    if j not in region.invariant
                )
                result = ("position", storage, canonical)
        for entry in chain:
            self.keys[entry] = result
        return result
