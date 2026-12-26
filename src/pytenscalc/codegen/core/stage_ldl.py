"""Ordering, symbolic and numeric LDL factorization and solves on stages.

The factorization of a symmetric matrix computed from its
affine blocks (:mod:`~pytenscalc.codegen.core.blocks`), never from its entries, so that its
generation does not depend on the matrix's size.

Method:

1. Lines. Each block becomes lines ``(r0 + k dr, c0 + k dc)``, ``0 <= k < count``, along its
   longest coordinate (the others enumerated); the diagonal lines are dropped (the diagonal is
   always in the factor). The matrix is symmetrized by adding each line transposed.
2. Atoms. The rows are cut into arithmetic runs (atoms) so that every line's rows are a union of
   whole atoms, and the lines into pieces between one row atom and one column atom. When the stages
   come out coupled across many of them, the atoms that hold several chains one after the other
   are cut too (:func:`narrow_stages`).
3. Stages. Long atoms (at least ``LONG`` rows) are chains whose rows follow the stages: a piece
   that moves along two chains together ties their stages (the least shift wins); the rows of short
   atoms take the last stage of their neighbours, unless they touch a long piece (a row coupled to
   every stage), which makes them the border.
4. Elimination. Whole chains are swept first while the chain of least degree has no two rows
   coupled; then stage by stage, minimum degree among the rows of the stage and of the next
   ``lookahead`` stages until the stage's rows are gone; the border last. The fill passed from one
   stage to the next, written relative to the stage, repeats after a few stages (a period of one
   or two), and the elimination then jumps to the next irregular stage. Of the eliminations with
   each option, on the matrix and on the matrix folded (:class:`Fold`: the second half of the
   stages reversed, so that the stages are eliminated from both ends toward the middle), the one
   of least estimated time is kept: the larger of its operations and the latency of its longest
   chain of dependent pivots (the LDL along the stages is a recurrence), ties within the
   estimate's error by fewest operations. The pivots of each simulated stage are then reordered
   so that independent chains alternate, which leaves the factor unchanged.
5. Numeric programs. The LDL and the solves are scalar operations on slots: a value keyed by rows
   with one on a chain sits at ``base + offset * stages + stage``, the offset set by the rows'
   chains and stage differences, so that a repeated stage is a loop whose slots move by one (each
   offset's values contiguous along the stages).
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from ...symbolic.affine import AffineBlock

LONG = 8  # rows of a chain (atoms shorter than this are short); counts of a long coordinate
SHORT_LIMIT = 512  # most lines of one block, and most pieces of one line
ATOM_LIMIT = 4096  # most atoms
WIDE = 0.9  # stages coupled across more than this fraction of them are refused, for an LDL
COSTLIER = 1.5  # and so are those whose factor takes this many times minimum degree's operations


class NoStages(Exception):
    """The matrix has no stage structure that this method handles."""


@dataclass(frozen=True)
class Atom:
    """The rows ``start + i step``, ``0 <= i < count``."""

    start: int
    step: int
    count: int

    def last(self) -> int:
        return self.start + (self.count - 1) * self.step

    def position(self, row: int) -> int | None:
        """The position of ``row`` in the atom, or None."""
        offset = row - self.start
        if offset < 0 or offset % self.step:
            return None
        i = offset // self.step
        return i if i < self.count else None


@dataclass(frozen=True)
class Line:
    """The entries ``(r0 + k dr, c0 + k dc)``, ``0 <= k < count``."""

    r0: int
    c0: int
    dr: int
    dc: int
    count: int


@dataclass(frozen=True)
class Piece:
    """Part of a line between row atom ``a`` and column atom ``b``: positions ``pa + k da`` and
    ``pb + k db``, ``0 <= k < count``."""

    a: int
    pa: int
    da: int
    b: int
    pb: int
    db: int
    count: int


# ----------------------------------------------------------------------------------------------
# 1. lines
# ----------------------------------------------------------------------------------------------


def block_lines(block: AffineBlock) -> list[Line]:
    """The lines of one block of a matrix, along its longest coordinate."""
    counts = list(block.counts)
    if not counts:
        return [Line(block.start[0], block.start[1], 0, 0, 1)]
    longest = int(np.argmax(counts))
    others = [i for i in range(len(counts)) if i != longest]
    if math.prod(counts[i] for i in others) > SHORT_LIMIT:
        raise NoStages(f"block with several long coordinates: {block}")
    dr, dc = block.steps[longest]
    lines = []
    for combination in np.ndindex(*[counts[i] for i in others]):
        r0, c0 = block.start
        for i, k in zip(others, combination):
            r0 += k * block.steps[i][0]
            c0 += k * block.steps[i][1]
        count = counts[longest]
        if count >= LONG or count == 1:
            lines.append(Line(r0, c0, dr, dc, count))
        else:  # a short coordinate: single entries, which atoms split no further
            lines.extend(Line(r0 + k * dr, c0 + k * dc, 0, 0, 1) for k in range(count))
    return lines


def matrix_lines(blocks: list[AffineBlock]) -> list[Line]:
    """The off-diagonal lines of a symmetric pattern, both triangles, normalized (``dr >= 0``)."""
    lines: set[Line] = set()
    for block in blocks:
        for line in block_lines(block):
            for r0, c0, dr, dc in (
                (line.r0, line.c0, line.dr, line.dc),
                (line.c0, line.r0, line.dc, line.dr),
            ):
                if r0 == c0 and dr == dc:
                    continue  # on the diagonal
                if dr < 0 or (dr == 0 and dc < 0):
                    last = line.count - 1
                    r0, c0, dr, dc = r0 + last * dr, c0 + last * dc, -dr, -dc
                if line.count == 1:
                    dr = dc = 0
                lines.add(Line(r0, c0, dr, dc, line.count))
    return sorted(lines, key=lambda line: (line.r0, line.c0, line.dr, line.dc, line.count))


# ----------------------------------------------------------------------------------------------
# 2. atoms and pieces
# ----------------------------------------------------------------------------------------------


def _split(atom: Atom, run: Atom) -> list[Atom]:
    """``atom`` cut so that each part is inside ``run`` or outside it."""
    # positions i of the atom whose row is in the run: a residue class in a range
    g = math.gcd(atom.step, run.step)
    if (run.start - atom.start) % g:
        return [atom]
    modulus = run.step // g
    # atom.start + i atom.step = run.start (mod run.step)
    i0 = 0
    if modulus > 1:
        inverse = pow(atom.step // g, -1, modulus)
        i0 = ((run.start - atom.start) // g * inverse) % modulus
    low = max(0, -(-(run.start - atom.start) // atom.step))
    high = min(atom.count - 1, (run.last() - atom.start) // atom.step)
    first = low + ((i0 - low) % modulus)
    if first > high:
        return [atom]
    inside_count = (high - first) // modulus + 1
    if inside_count == atom.count:
        return [atom]
    parts = []
    if first > 0:
        parts.append(Atom(atom.start, atom.step, first))
    last_inside = first + (inside_count - 1) * modulus
    if modulus == 1:
        parts.append(Atom(atom.start + first * atom.step, atom.step, inside_count))
    else:
        if modulus > 16:
            raise NoStages("atoms cut by a large stride")
        for r in range(modulus):
            begin = first + r
            if begin > last_inside + (modulus - 1) and r:
                break
            end = last_inside if r == 0 else min(last_inside + r, atom.count - 1)
            if begin > end:
                continue
            count = (end - begin) // modulus + 1
            if r and begin + (count - 1) * modulus > last_inside:
                count -= 1  # the residue's part inside [first, last_inside]
            if count > 0:
                parts.append(Atom(atom.start + begin * atom.step, atom.step * modulus, count))
    if last_inside < atom.count - 1:
        rest = last_inside + 1
        parts.append(Atom(atom.start + rest * atom.step, atom.step, atom.count - rest))
    # the residues' parts above cover (first, last_inside] without the run; check the cover
    assert sum(p.count for p in parts) == atom.count, (atom, run, parts)
    return parts


def atoms_of(n: int, lines: list[Line]) -> list[Atom]:
    """The coarsest cut of rows ``0..n-1`` into arithmetic runs that splits no line's rows."""
    atoms = [Atom(0, 1, n)]
    runs = {
        Atom(line.r0, line.dr if line.dr else 1, line.count if line.dr else 1) for line in lines
    }
    for run in sorted(runs, key=lambda run: (run.start, run.step, run.count)):
        start, last = run.start, run.last()
        atoms = [
            part
            for atom in atoms
            for part in ((atom,) if atom.start > last or atom.last() < start else _split(atom, run))
        ]
        if len(atoms) > ATOM_LIMIT:
            raise NoStages("too many atoms")
    return sorted(atoms, key=lambda atom: atom.start)


class Rows:
    """Rows as (atom, position), and the pieces of the lines by row atom."""

    atoms: list[Atom]
    pieces: list[list[Piece]]  # by row atom
    located: dict[int, tuple[int, int]]  # (atom, position) of rows already located
    diagonal: list[Atom]  # rows with a diagonal entry

    def __init__(self, n: int, blocks: list[AffineBlock], separate: bool = False) -> None:
        """With ``separate``, atoms that hold several chains one after the other are cut
        (:meth:`_separate_chains`)."""
        lines = matrix_lines(blocks)
        self.atoms = atoms_of(n, lines)
        self._cut_lines(lines)
        while separate and self._separate_chains(lines):
            self._cut_lines(lines)
        self.diagonal = []
        for block in blocks:
            for line in block_lines(block):
                if line.r0 == line.c0 and line.dr == line.dc:
                    self.diagonal.append(
                        Atom(line.r0, line.dr if line.count > 1 else 1, line.count)
                    )
                elif line.dr != line.dc:  # crosses the diagonal at most once
                    k, remainder = divmod(line.c0 - line.r0, line.dr - line.dc)
                    if remainder == 0 and 0 <= k < line.count:
                        self.diagonal.append(Atom(line.r0 + k * line.dr, 1, 1))

    def _cut_lines(self, lines: list[Line]) -> None:
        """The pieces of the lines between the atoms."""
        self.pieces = [[] for _ in self.atoms]
        self.located = {}
        for line in lines:
            for piece in self.pieces_of(line):
                self.pieces[piece.a].append(piece)

    def _separate_chains(self, lines: list[Line]) -> bool:
        """Cut each atom that one line couples with several long atoms, where the line passes
        from one to the next: the atom holds several chains one after the other (as the
        multipliers of the bounds of several variables, stored together), whose stages would
        otherwise differ by a chain's length. Returns whether an atom was cut."""
        cuts: dict[int, set[int]] = {}  # atom -> positions where a part starts
        for line in lines:
            along: dict[int, list[Piece]] = {}
            for piece in self.pieces_of(line):
                along.setdefault(piece.a, []).append(piece)
            for a, pieces in along.items():
                if len({piece.b for piece in pieces if piece.db and piece.count >= LONG}) < 2:
                    continue
                for piece in pieces:
                    if piece.da in (1, -1) or piece.count == 1:
                        ends = piece.pa, piece.pa + (piece.count - 1) * piece.da
                        cuts.setdefault(a, set()).update((min(ends), max(ends) + 1))
        atoms = []
        for a, atom in enumerate(self.atoms):
            starts = sorted({0, atom.count} | cuts.get(a, set()))
            for begin, end in itertools.pairwise(starts):
                atoms.append(Atom(atom.start + begin * atom.step, atom.step, end - begin))
        if len(atoms) > ATOM_LIMIT:
            raise NoStages("too many atoms")
        changed = len(atoms) > len(self.atoms)
        self.atoms = atoms
        return changed

    def has_entry(self, i: int, j: int) -> bool:
        """Whether the matrix has a structural nonzero at (i, j)."""
        if i == j:
            return any(run.position(i) is not None for run in self.diagonal)
        return self.locate(j) in self.neighbours(*self.locate(i))

    def locate(self, row: int) -> tuple[int, int]:
        if row in self.located:
            return self.located[row]
        for a, atom in enumerate(self.atoms):
            i = atom.position(row)
            if i is not None:
                if len(self.located) < 1 << 16:
                    self.located[row] = (a, i)
                return a, i
        raise ValueError(f"row {row} in no atom")

    def row(self, a: int, i: int) -> int:
        return self.atoms[a].start + i * self.atoms[a].step

    def _stay(self, a: int, i: int, d: int) -> tuple[int, int]:
        """Position step and number of steps for which a row moving by ``d`` stays in atom
        ``a`` from position ``i`` (at least 1)."""
        atom = self.atoms[a]
        if d == 0:
            return 0, 1 << 60
        if d % atom.step:
            return 0, 1
        step = d // atom.step
        remaining = (atom.count - 1 - i) // step if step > 0 else i // (-step)
        return step, remaining + 1

    def pieces_of(self, line: Line, limit: int | None = SHORT_LIMIT) -> list[Piece]:
        """The pieces of a line, in order along it.

        Raises:
            NoStages: if there are more than ``limit`` (``None``: no limit).
        """
        result = []
        k = 0
        while k < line.count:
            a, i = self.locate(line.r0 + k * line.dr)
            b, j = self.locate(line.c0 + k * line.dc)
            da, stay_a = self._stay(a, i, line.dr)
            db, stay_b = self._stay(b, j, line.dc)
            count = min(stay_a, stay_b, line.count - k)
            if line.dr == 0 and line.dc == 0:
                count = 1
            result.append(Piece(a, i, da, b, j, db, count))
            k += count
            if limit is not None and len(result) > limit:
                raise NoStages("a line cut into too many pieces")
        return result

    def neighbours(self, a: int, i: int) -> list[tuple[int, int]]:
        """The rows coupled with row (a, i), as (atom, position)."""
        result = []
        for piece in self.pieces[a]:
            if piece.da == 0:
                if i == piece.pa:
                    result.extend((piece.b, piece.pb + k * piece.db) for k in range(piece.count))
                continue
            k, remainder = divmod(i - piece.pa, piece.da)
            if remainder == 0 and 0 <= k < piece.count:
                result.append((piece.b, piece.pb + k * piece.db))
        return result


# ----------------------------------------------------------------------------------------------
# 3. stages
# ----------------------------------------------------------------------------------------------


@dataclass
class Stages:
    """The stage of every row: ``position + offset[a]`` on a chain, ``stage_of_short`` on a short
    atom, or the border."""

    rows: Rows
    chain_offset: dict[int, int]  # long atom -> stage of its position 0
    short_stage: dict[tuple[int, int], int]  # (short atom, position) -> stage
    border: list[tuple[int, int]]  # (atom, position) of the border rows
    count: int  # number of stages
    width: int  # largest stage difference of two coupled rows off the border
    irregular: list[int] = field(default_factory=list)  # sorted stages near which the pattern is
    # not invariant under a shift by one stage

    def stage(self, a: int, i: int) -> int | None:
        if a in self.chain_offset:
            return i + self.chain_offset[a]
        return self.short_stage.get((a, i))

    def rows_of(self, t: int) -> list[tuple[int, int]]:
        """The rows of stage t, by atom and position."""
        result = []
        for a, offset in self.chain_offset.items():
            i = t - offset
            if 0 <= i < self.rows.atoms[a].count:
                result.append((a, i))
        result.extend(key for key, s in self.short_stage.items() if s == t)
        return sorted(result)


def find_stages(rows: Rows) -> Stages:
    atoms = rows.atoms
    long = {a for a, atom in enumerate(atoms) if atom.count >= LONG}
    if not long:
        raise NoStages("no chain")
    # ties between chains: pieces moving along both by one position per step
    ties: dict[tuple[int, int], tuple[int, int]] = {}  # (a, b) -> (|shift|, shift) least
    for a in long:
        for piece in rows.pieces[a]:
            if piece.b in long and piece.count >= LONG:
                if piece.da != piece.db or abs(piece.da) != 1:
                    raise NoStages("a piece moving along two chains at different speeds")
                shift = piece.pb - piece.pa  # stage_a - stage_b = offset_a - offset_b + pa - pb
                key = (min(a, piece.b), max(a, piece.b))
                signed = shift if a < piece.b else -shift
                if key not in ties or abs(signed) < ties[key][0]:
                    ties[key] = (abs(signed), signed)
    # offsets by a spanning forest of the ties (least shifts first): offset_a - offset_b = shift
    offset: dict[int, int] = {}
    neighbours: dict[int, list[tuple[int, int]]] = {a: [] for a in long}
    for (a, b), (_, shift) in sorted(ties.items(), key=lambda item: item[1][0]):
        neighbours[a].append((b, -shift))  # offset_b = offset_a - shift
        neighbours[b].append((a, shift))
    for root in sorted(long):
        if root in offset:
            continue
        offset[root] = 0
        stack = [root]
        while stack:
            a = stack.pop()
            for b, delta in neighbours[a]:
                if b not in offset:
                    offset[b] = offset[a] + delta
                    stack.append(b)
    low = min(offset.values())
    offset = {a: o - low for a, o in offset.items()}
    stages = Stages(rows, offset, {}, [], 0, 0)
    # short atoms: the last stage of their neighbours, or the border
    short = [(a, i) for a, atom in enumerate(atoms) if a not in long for i in range(atom.count)]
    pending = list(short)
    for _ in range(4):
        left = []
        for a, i in pending:
            touches_long = any(
                piece.count >= LONG and (piece.da == 0 and piece.pa == i)
                for piece in rows.pieces[a]
            )
            if touches_long:
                stages.border.append((a, i))
                continue
            found = [stages.stage(b, j) for b, j in rows.neighbours(a, i)]
            known = [s for s in found if s is not None]
            if known and len(known) == len(found):
                stages.short_stage[(a, i)] = max(known)
            else:
                left.append((a, i))
        if len(left) == len(pending):
            break
        pending = left
    # some neighbours on the border or unknown: the last known stage, spread from row to row
    # (a row whose neighbours are all short gets its stage from theirs), else the border
    while pending:
        left = []
        for a, i in pending:
            found = [stages.stage(b, j) for b, j in rows.neighbours(a, i)]
            known = [s for s in found if s is not None]
            if known:
                stages.short_stage[(a, i)] = max(known)
            else:
                left.append((a, i))
        if len(left) == len(pending):
            break
        pending = left
    stages.border.extend(pending)
    stages.border.sort()
    border = set(stages.border)
    last = max(o + atoms[a].count - 1 for a, o in offset.items())
    stages.count = last + 1
    # width and irregular stages
    width = 0
    irregular = set()
    for a, atom in enumerate(atoms):
        if a in offset:
            irregular.update((offset[a], offset[a] + atom.count - 1))
        for piece in rows.pieces[a]:
            begin = piece.a, piece.pa
            end = piece.a, piece.pa + (piece.count - 1) * piece.da
            for (x, i), (y, j) in (
                (begin, (piece.b, piece.pb)),
                (end, (piece.b, piece.pb + (piece.count - 1) * piece.db)),
            ):
                if (x, i) in border or (y, j) in border:
                    # the coupling with a border row starts or ends at the other end's stage
                    # (the elimination must not repeat the previous stages' pattern past it)
                    irregular.update(
                        s
                        for s in (
                            None if (x, i) in border else stages.stage(x, i),
                            None if (y, j) in border else stages.stage(y, j),
                        )
                        if s is not None
                    )
                    continue
                s, u = stages.stage(x, i), stages.stage(y, j)
                assert s is not None and u is not None
                width = max(width, abs(s - u))
                irregular.update((s, u))
    for (a, i), s in stages.short_stage.items():
        irregular.add(s)
    stages.width = width
    stages.irregular = sorted(irregular)
    return stages


def narrow_stages(n: int, blocks: list[AffineBlock]) -> Stages:
    """The stages of a symmetric matrix; when they are coupled across ``LONG`` or more of them,
    the stages with the chains stored one after the other separated (:class:`Rows`), if these
    are coupled across fewer."""
    stages, reason = None, None
    try:
        stages = find_stages(Rows(n, blocks))
        if stages.width < LONG:
            return stages
    except NoStages as error:
        reason = error
    try:
        separated = find_stages(Rows(n, blocks, separate=True))
        if stages is None or separated.width < stages.width:
            return separated
    except NoStages:
        pass
    if stages is None:
        assert reason is not None
        raise reason
    return stages


# ----------------------------------------------------------------------------------------------
# 3b. the fold: the second half of the stages reversed, to eliminate from both ends
# ----------------------------------------------------------------------------------------------


@dataclass
class Fold:
    """A permutation of the rows that reverses, in place, the rows of each chain from stage
    ``middle`` on, so that an elimination stage by stage of the folded matrix eliminates the
    original one from both ends toward the middle: the folded stage k holds the original stages
    k and ``count - 1 - k``, whose pivots are independent until the middle (half the chain of
    dependent pivots, and twice the work per iteration of the loops). The permutation is its own
    inverse.

    Attributes:
        rows (Rows): the original matrix's rows.
        middle (int): the first stage reversed.
        runs (dict[int, tuple[int, int]]): for each chain with reversed rows, the first position
            reversed and the constant ``C`` of the reflection ``row -> C - row``.
    """

    rows: Rows
    middle: int
    runs: dict[int, tuple[int, int]]

    def row(self, row: int) -> int:
        """The folded row of an original row (and the original row of a folded one)."""
        a, i = self.rows.locate(row)
        run = self.runs.get(a)
        return run[1] - row if run is not None and i >= run[0] else row

    def reversed(self, row: int) -> bool:
        """Whether the fold reverses an original row's place (its chain from ``middle`` on)."""
        a, i = self.rows.locate(row)
        run = self.runs.get(a)
        return run is not None and i >= run[0]

    def lines(self, line: Line, limit: int | None = SHORT_LIMIT) -> list[tuple[int, Line]]:
        """The line's entries, folded: lines, each with the position ``k`` along ``line`` of its
        first entry. ``limit`` is that of :meth:`Rows.pieces_of`: ``None`` once the stages are
        chosen, when many pieces only make the code longer."""
        result = []
        k = 0
        for piece in self.rows.pieces_of(line, limit):
            cuts = {0, piece.count}
            for atom, position, step in (
                (piece.a, piece.pa, piece.da),
                (piece.b, piece.pb, piece.db),
            ):
                run = self.runs.get(atom)
                if run is None or step == 0:
                    continue
                # the t with position + t step >= run[0] start (step > 0) or end (step < 0) there
                if step > 0:
                    t = -(-(run[0] - position) // step)
                else:
                    t = (position - run[0]) // (-step) + 1
                if 0 < t < piece.count:
                    cuts.add(t)
            bounds = sorted(cuts)
            for begin, end in itertools.pairwise(bounds):
                r = line.r0 + (k + begin) * line.dr
                c = line.c0 + (k + begin) * line.dc
                folded_r, folded_c = self.row(r), self.row(c)
                # by position, not by folded_r == r: the middle row of a reversed run is its
                # own reflection
                dr = -line.dr if self.reversed(r) else line.dr
                dc = -line.dc if self.reversed(c) else line.dc
                if end - begin == 1:
                    dr = dc = 0
                result.append((k + begin, Line(folded_r, folded_c, dr, dc, end - begin)))
            k += piece.count
        return result

    def blocks(self, blocks: list[AffineBlock]) -> list[AffineBlock]:
        """The blocks of the folded matrix (one line each, its row step not negative: a
        reversed diagonal must stay a run that :class:`Rows` reads)."""
        result = []
        for block in blocks:
            for line in block_lines(block):
                for _, folded in self.lines(line):
                    if folded.dr < 0 or (folded.dr == 0 and folded.dc < 0):
                        last = folded.count - 1
                        folded = Line(
                            folded.r0 + last * folded.dr,
                            folded.c0 + last * folded.dc,
                            -folded.dr,
                            -folded.dc,
                            folded.count,
                        )
                    if folded.count == 1:
                        result.append(AffineBlock((folded.r0, folded.c0)))
                    else:
                        result.append(
                            AffineBlock(
                                (folded.r0, folded.c0), ((folded.dr, folded.dc),), (folded.count,)
                            )
                        )
        return result


def fold_of(stages: Stages) -> Fold | None:
    """The fold at the middle stage (None for fewer than ``2 LONG`` stages)."""
    if stages.count < 2 * LONG:
        return None
    middle = stages.count // 2
    runs = {}
    for a, offset in stages.chain_offset.items():
        atom = stages.rows.atoms[a]
        first = max(0, middle - offset)
        if first >= atom.count:
            continue
        start = atom.start + first * atom.step
        runs[a] = (first, 2 * start + (atom.count - first - 1) * atom.step)
    return Fold(stages.rows, middle, runs)


# ----------------------------------------------------------------------------------------------
# 4. elimination by stages
# ----------------------------------------------------------------------------------------------

Key = tuple[int, int]  # (atom, position)


@dataclass
class StageFactor:
    """The ordering and the factor's pattern, stage by stage.

    Attributes:
        segments (list): ``("stage", t, pivots)`` with ``pivots`` a list of (pivot row, rows of
            its column of L), or ``("repeat", t, count)``: the stages ``t+1 .. t+count`` repeat
            stage ``t`` shifted (each row moved along its chain).
        border (list): the border's pivots, last.
    """

    stages: Stages
    segments: list[tuple]
    border: list[tuple[int, list[int]]]
    simulated: int  # stages simulated
    options: tuple[int, bool] = (1, True)  # (lookahead, sweeps)
    fold: Fold | None = None  # the rows are the folded matrix's (see Fold), or the original's


def _relative(stages: Stages, key: Key, t: int) -> tuple:
    """A row written relative to stage t: (atom, stage offset), or the border's row."""
    s = stages.stage(*key)
    if s is None:
        return ("border", stages.rows.row(*key))
    return (key[0], s - t, key[1] if key[0] not in stages.chain_offset else None)


def _shifted(stages: Stages, key: Key, shift: int) -> Key:
    a, i = key
    if a in stages.chain_offset:
        return a, i + shift
    if stages.stage(a, i) is None:
        return key
    raise NoStages("a short row shifted")


def eliminate_by_stages(
    stages: Stages, lookahead: int = 1, sweeps: bool = True, postpone: bool = False
) -> StageFactor:
    """Eliminate stage by stage: at stage t, minimum degree among the rows of stages t to
    t + ``lookahead`` not yet eliminated, until stage t's are all gone; then the border.

    With ``sweeps``, first eliminate whole chains, one after the other, while the chain of least
    degree (at a stage far from the irregular ones) has no two rows coupled, as minimum degree
    does with such rows; their fill is not stored: a row's neighbours are then those it reaches
    through swept rows.

    With ``postpone``, a row whose diagonal entry is structurally zero waits until its neighbours
    in the matrix that have one are eliminated (all its neighbours, if none has one): the
    multipliers of the equality constraints of a stage then come after the variables in them, and
    their block is not singular (:func:`vanishing_pivot`)."""
    rows = stages.rows
    border = set(stages.border)
    fill: dict[Key, set[Key]] = {}  # fill edges among rows still to eliminate (both ends)
    done: set[Key] = set()  # rows of stages after the current one already eliminated
    current = -1  # every row of a stage <= current is eliminated
    swept: set[int] = set()  # chains eliminated whole
    sweeping: tuple[int, int] = (-1, -1)  # (chain, position): its rows before it are eliminated

    def alive(key: Key) -> bool:
        if key[0] in swept or (key[0] == sweeping[0] and key[1] < sweeping[1]):
            return False
        s = stages.stage(*key)
        return key in border or s is None or (s > current and key not in done)

    def reach(key: Key) -> set[Key]:
        """The rows coupled with ``key`` directly or through swept rows."""
        result: set[Key] = set()
        seen = {key}
        stack = [key]
        while stack:
            for other in rows.neighbours(*stack.pop()):
                if other in seen:
                    continue
                seen.add(other)
                if alive(other):
                    result.add(other)
                elif other[0] in swept or other[0] == sweeping[0]:
                    stack.append(other)
                    if len(seen) > SHORT_LIMIT:
                        raise NoStages("swept rows coupled along the chains")
        return result

    def adjacency(key: Key) -> set[Key]:
        found = reach(key) | {other for other in fill.get(key, set()) if alive(other)}
        found.discard(key)
        return found

    def relative(key: Key, t: int) -> tuple:
        return _relative(stages, key, t)

    with_diagonal = _rows_with_diagonal(rows) if postpone else set()
    eliminated: set[Key] = set()  # rows of the current stage already eliminated

    def waits(key: Key) -> bool:
        """Whether the row must wait for one of its neighbours (``postpone``)."""
        if not postpone or rows.row(*key) in with_diagonal:
            return False
        neighbours = rows.neighbours(*key)
        first = {other for other in neighbours if rows.row(*other) in with_diagonal}
        return any(alive(other) and other not in eliminated for other in first or neighbours)

    segments: list[tuple] = []
    if sweeps:
        gaps = [-1, *stages.irregular, stages.count]
        widest = max(range(len(gaps) - 1), key=lambda g: gaps[g + 1] - gaps[g])
        middle = (gaps[widest] + gaps[widest + 1]) // 2
        while True:
            chains = [a for a in stages.chain_offset if a not in swept]
            degrees = []
            for a in chains:
                i = middle - stages.chain_offset[a]
                if 0 <= i < rows.atoms[a].count and not waits((a, i)):
                    neighbours = adjacency((a, i))
                    independent = all(b != a for b, _ in neighbours)
                    degrees.append((len(neighbours), not independent, a))
            if not degrees:
                break
            _, coupled, a = min(degrees)
            if coupled:
                break
            # its pivots near the irregular stages; a pivot that repeats the last one shifted
            # (the same column, relative to its stage) and is far from them stands for a run
            items: list[tuple] = []
            offset = stages.chain_offset[a]
            margin = 2 * stages.width + 2
            count = rows.atoms[a].count
            last: tuple | None = None
            i = 0
            while i < count:
                sweeping = (a, i)
                neighbours = adjacency((a, i))
                if any(b == a for b, _ in neighbours):
                    raise NoStages("a swept chain with coupled rows")
                items.append(("pivot", rows.row(a, i), sorted(rows.row(*o) for o in neighbours)))
                # border rows ("border", row) among stage rows (atom, offset, ...): any fixed
                # order will do, the patterns are only compared
                pattern = tuple(sorted((relative(o, i + offset) for o in neighbours), key=repr))
                upcoming = [r for r in stages.irregular if r - offset > i]
                stop = min(count, (upcoming[0] - offset - margin) if upcoming else count)
                i += 1
                if pattern == last and stop - i >= 2:
                    items.append(("repeat", stop - i))
                    i = stop
                last = pattern
            swept.add(a)
            sweeping = (-1, -1)
            segments.append(("sweep", a, items))

    history: list[tuple] = []  # the relative state and pivots of each stage simulated
    simulated = 0
    t = 0
    while t < stages.count:
        local = {key for key in stages.rows_of(t) if key not in done and key[0] not in swept}
        candidates = set(local)
        for s in range(t + 1, min(t + lookahead, stages.count - 1) + 1):
            candidates |= {
                key for key in stages.rows_of(s) if key not in done and key[0] not in swept
            }
        adjacency_of = {key: adjacency(key) for key in candidates}
        pivots: list[tuple[Key, list[Key]]] = []
        eliminated.clear()
        while local:
            ready = [key for key in candidates if not waits(key)] if postpone else candidates
            if not ready:
                raise NoStages("zero diagonal entries that wait for later stages")
            key = min(
                ready,
                key=lambda k: (len(adjacency_of[k]), (stages.stage(*k) or 0) - t, k),
            )
            others = adjacency_of.pop(key)
            pivots.append((key, sorted(others)))
            candidates.discard(key)
            local.discard(key)
            eliminated.add(key)
            if (stages.stage(*key) or 0) > t:
                done.add(key)
            for u in others:
                mine = adjacency_of[u] if u in candidates else fill.setdefault(u, set())
                mine.discard(key)
                mine |= others - {u}
        for key in candidates:  # rows of later stages still to eliminate keep their fill
            fill[key] = adjacency_of[key]
        current = t
        done = {key for key in done if (stages.stage(*key) or 0) > t}
        fill = {u: {v for v in vs if alive(v)} for u, vs in fill.items() if alive(u)}
        simulated += 1
        segments.append(
            ("stage", t, [(rows.row(*k), [rows.row(*o) for o in c]) for k, c in pivots])
        )
        state = (
            frozenset(
                (relative(u, t), frozenset(relative(v, t) for v in vs))
                for u, vs in fill.items()
                if vs
            ),
            frozenset(relative(key, t) for key in done),
            tuple((relative(k, t), tuple(relative(o, t) for o in c)) for k, c in pivots),
        )
        history.append((t, state))
        t += 1
        # the period: the state and pivots repeat those of 1 or 2 stages before, twice over
        period = next(
            (
                p
                for p in (1, 2)
                if len(history) >= 2 * p + 1
                and all(history[-1 - j][1] == history[-1 - j - p][1] for j in range(p))
                and history[-1 - p][0] == t - 1 - p
                and history[-1 - 2 * p][0] == t - 1 - 2 * p
            ),
            None,
        )
        if period is None:
            continue
        # jump to the next irregular stage, less a margin: stages t .. target-1 repeat t-1 (not
        # when t-1 is irregular: a chain that ends there without a coupling to t leaves no sign
        # of its end in the states)
        margin = 2 * stages.width + 2 + lookahead
        upcoming = [s for s in stages.irregular if s >= t - 1]
        target = min(
            (upcoming[0] - margin) if upcoming else stages.count, stages.count - lookahead - 1
        )
        count = (target - t) // period * period
        if count < 2 * period:
            continue
        target = t + count
        segments.append(("repeat", t - period, count, period))
        fill = {
            _shifted(stages, u, count): {_shifted(stages, v, count) for v in vs}
            for u, vs in fill.items()
        }
        done = {_shifted(stages, key, count) for key in done}
        current = target - 1
        t = target
    # the border, by minimum degree on its pattern
    border_pivots: list[tuple[int, list[int]]] = []
    adjacency_of = {key: adjacency(key) for key in stages.border}
    remaining = set(stages.border)
    while remaining:
        key = min(remaining, key=lambda k: (len(adjacency_of[k] & remaining), k))
        others = adjacency_of[key] & remaining
        border_pivots.append((rows.row(*key), sorted(rows.row(*o) for o in others)))
        for u in others:
            adjacency_of[u] |= others - {u}
        remaining.discard(key)
    return StageFactor(stages, segments, border_pivots, simulated)


def factor_operations(factor: StageFactor) -> int:
    """The operations of the numeric LDL (:func:`operations`), from the stages alone."""
    total = 0
    recent: list[int] = []  # operations of each stage simulated
    for segment in factor.segments:
        if segment[0] == "sweep":
            last = 0
            for item in segment[2]:
                if item[0] == "pivot":
                    last = operations([len(item[2])])
                    total += last
                else:
                    total += item[1] * last
        elif segment[0] == "stage":
            recent.append(operations([len(c) for _, c in segment[2]]))
            total += recent[-1]
        else:
            _, _, count, period = segment
            total += count // period * sum(recent[-period:])
    return total + operations([len(c) for _, c in factor.border])


# latency model of the numeric LDL, in cycles: a pivot's column waits for the earlier pivots
# whose column holds it; then a multiplication, a balanced sum of one term per earlier pivot,
# the division and the scaling of its entries
PIVOT_LATENCY = 22
TERM_LATENCY = 4
LOOP_SAMPLES = 6  # iterations of a loop simulated to find its latency per iteration
TIME_TOLERANCE = 0.05  # estimated times this close count as equal (the estimate's error)


def critical_path(factor: StageFactor) -> int:
    """About the latency of the numeric LDL, in cycles: the longest chain of dependent pivots,
    each costing ``PIVOT_LATENCY + TERM_LATENCY ceil(log2(d + 1))`` for ``d`` earlier pivots it
    waits for. The pivots are simulated in order, but a loop only for ``LOOP_SAMPLES``
    iterations: the rows on chains still waiting then also wait past the iterations skipped,
    moved by them, their times later by as many times the latency of the last iteration (so
    that the time does not grow with the size)."""
    stages = factor.stages
    rows = stages.rows
    ready: dict[int, tuple[int, int]] = {}  # row -> (time it may start, pivots it waits for)

    def moved(row: int, shift: int) -> int:
        return rows.row(*_shifted(stages, rows.locate(row), shift))

    def run(pivots: Pivots, touched: set[int]) -> int:
        """Simulate ``pivots`` (the rows they make wait added to ``touched``); returns the
        latest finish."""
        latest = 0
        for pivot, column in pivots:
            start, waits = ready.pop(pivot, (0, 0))
            finish = start + PIVOT_LATENCY + TERM_LATENCY * math.ceil(math.log2(waits + 1))
            latest = max(latest, finish)
            for row in column:
                before = ready.get(row, (0, 0))
                ready[row] = (max(before[0], finish), before[1] + 1)
                touched.add(row)
        return latest

    total = 0
    for item in pivot_items(factor):
        if item[0] == "pivots":
            total = max(total, run(item[1], set()))
            continue
        _, count, template, shift = item
        samples = min(count, LOOP_SAMPLES)
        touched: set[int] = set()
        finishes = [
            run(
                [(moved(p, k * shift), [moved(r, k * shift) for r in c]) for p, c in template],
                touched,
            )
            for k in range(1, samples + 1)
        ]
        skipped = count - samples
        growth = finishes[-1] - finishes[-2] if samples > 1 else 0
        total = max(total, finishes[-1] + skipped * growth)
        if skipped == 0:
            continue
        # the rows still waiting stay (a later loop samples the same first stages), and their
        # copies moved past the skipped iterations wait as much longer
        waiting = {row: ready[row] for row in touched if row in ready}
        for row, (start, waits) in waiting.items():
            if rows.locate(row)[0] in stages.chain_offset:
                target = moved(row, skipped * shift)
            else:
                target = row
            before = ready.get(target, (0, 0))
            ready[target] = (max(before[0], start + skipped * growth), max(before[1], waits))
    return total


def _scheduled(pivots: Pivots) -> Pivots:
    """The pivots of a stage reordered so that independent chains of pivots alternate (for
    the processor to overlap them): a pivot may go once the earlier pivots whose column holds
    it have, and could start when the last of them finishes (each taking one unit); of those
    that may, the one that could start first goes first, ties by the longest chain after it.
    Two pivots neither of whose columns holds the other give the same factor in either order,
    so the columns do not change."""
    index = {pivot: q for q, (pivot, _) in enumerate(pivots)}
    later = [[index[row] for row in column if row in index] for _, column in pivots]
    waits = [0] * len(pivots)
    for targets in later:
        for q in targets:
            waits[q] += 1
    height = [0] * len(pivots)
    for q in reversed(range(len(pivots))):
        height[q] = 1 + max((height[t] for t in later[q]), default=0)
    start = [0] * len(pivots)  # earliest start, from the pivots placed
    ready = [q for q in range(len(pivots)) if waits[q] == 0]
    order = []
    while ready:
        q = min(ready, key=lambda q: (start[q], -height[q], q))
        ready.remove(q)
        order.append(q)
        for t in later[q]:
            start[t] = max(start[t], start[q] + 1)
            waits[t] -= 1
            if waits[t] == 0:
                ready.append(t)
    assert len(order) == len(pivots)
    return [pivots[q] for q in order]


def _schedule_stages(factor: StageFactor) -> None:
    """Reorder the pivots of each simulated stage (:func:`_scheduled`), in place."""
    factor.segments = [
        ("stage", segment[1], _scheduled(segment[2])) if segment[0] == "stage" else segment
        for segment in factor.segments
    ]


OPTIONS = ((1, True), (1, False), (0, True), (0, False))  # (lookahead, sweeps) tried


def minimum_degree_operations(n: int, blocks: list[AffineBlock]) -> int:
    """The operations of the numeric LDL (:func:`operations`) ordered by minimum degree on the
    matrix's entries: a cost that grows with the size, unlike that of the stages."""
    from .factorizations import _symmetric_ordering

    rows: list[dict[int, int]] = [{} for _ in range(n)]
    for block in blocks:
        for i, j in zip(*(axis.tolist() for axis in block.subscripts())):
            rows[i][j] = rows[j][i] = min(i, j) * n + max(i, j)
    with warnings.catch_warnings():  # the factorization itself warns, when it uses this ordering
        warnings.simplefilter("ignore")
        permutation = _symmetric_ordering(rows)
    position = np.argsort(permutation).tolist()
    columns: list[set[int]] = [set() for _ in range(n)]  # rows of each column of L, by position
    for i, row in enumerate(rows):
        for j in row:
            if position[i] < position[j]:
                columns[position[i]].add(position[j])
    for k in range(n):  # a column's rows are also those of its first row's column
        if columns[k]:
            first = min(columns[k])
            columns[first] |= columns[k] - {first}
    return operations([len(column) for column in columns])


def stage_factor(
    n: int, blocks: list[AffineBlock], options=OPTIONS, folds: bool = True, ldl: bool = False
) -> StageFactor:
    """The ordering and the factor's pattern of a symmetric matrix from its blocks: of the
    eliminations with each (lookahead, sweeps) of ``options``, those whose estimated time,
    ``max(operations / 2, critical path)`` in cycles (the numeric LDL along the stages is a
    recurrence, often bound by its latency), is within ``TIME_TOLERANCE`` of the least, and of
    these the one of fewest operations. With ``folds``, the eliminations of the folded matrix
    (:class:`Fold`, from both ends) are candidates too. With ``ldl`` (the ordering of an LDL, whose
    diagonal may have structural zeros, where the LU's rows are matched to put a nonzero on every
    diagonal entry), an elimination with a pivot that vanishes whatever the values
    (:func:`vanishing_pivot`) is no candidate, and the one that postpones the rows of these zeros
    replaces it, and stages coupled across ``LONG`` or more of them are refused when they take more
    than ``COSTLIER`` times the operations of minimum degree."""
    stages = narrow_stages(n, blocks)
    if ldl and stages.count >= 2 * LONG and stages.width > WIDE * stages.count:
        raise NoStages("stages coupled with nearly all the others, which cannot repeat")
    variants: list[tuple[Stages, Fold | None]] = [(stages, None)]
    fold = fold_of(stages) if folds else None
    if fold is not None:
        try:
            folded = narrow_stages(n, fold.blocks(blocks))
            # a fold whose stages are not the pairs (k, count - 1 - k), as when the chains start
            # at different stages, leaves irregular stages throughout: nothing would repeat
            if folded.count <= stages.count - fold.middle + 2 * stages.width + 2:
                variants.append((folded, fold))
        except NoStages:
            pass
    candidates: list[tuple[int, int, int, StageFactor]] = []  # (time, operations, index, factor)
    for variant_stages, variant_fold in variants:
        for lookahead, sweeps in options:
            for postpone in (False, True) if ldl else (False,):
                try:
                    factor = eliminate_by_stages(variant_stages, lookahead, sweeps, postpone)
                except NoStages:
                    factor = None
                    continue
                if not ldl or vanishing_pivot(factor) is None:
                    break
                factor = None  # the LDL, with no pivoting, would divide by 0
            if factor is None:
                continue
            factor.options = (lookahead, sweeps)
            factor.fold = variant_fold
            operations_count = factor_operations(factor)
            estimate = max(operations_count // 2, critical_path(factor))
            candidates.append((estimate, operations_count, len(candidates), factor))
    best = None
    if candidates:
        least = min(candidate[0] for candidate in candidates)
        best = min(
            (c for c in candidates if c[0] <= least * (1 + TIME_TOLERANCE)),
            key=lambda c: (c[1], c[2]),
        )
    if best is None:
        raise NoStages("no elimination by stages")
    # stages coupled across few of them, as along a horizon, cost about the same as minimum degree
    wide = ldl and stages.width >= LONG
    if wide and best[1] > COSTLIER * minimum_degree_operations(n, blocks):
        raise NoStages("many more operations than with minimum degree")
    _schedule_stages(best[3])
    return best[3]


# ----------------------------------------------------------------------------------------------
# 5. the numeric factorization: scalar operations on slots, loops over repeated stages
# ----------------------------------------------------------------------------------------------

SlotKey = tuple  # ("stage", namespace, rel, stage) or ("fixed", namespace, rows)


class Slots:
    """Slots of values keyed by rows: a key with a row on a chain is placed at
    ``base[namespace] + offset[rel] * count + stage``, ``stage`` the least stage of its rows on
    chains, ``rel`` their classes and stage differences and ``count`` the number of stages (so
    that each offset's slots are contiguous along the stages, and a loop over the stages reads
    them with unit steps); the others are fixed."""

    stages: Stages
    keys: set
    layout: dict  # key -> slot, once placed
    size: int
    widths: dict[str, int]  # namespace -> offsets per stage
    offsets: dict[str, dict]  # namespace -> rel -> offset
    base: dict[str, int]  # namespace -> first slot of its stage region

    def __init__(self, stages: Stages) -> None:
        self.stages = stages
        self.keys = set()
        self.layout = {}
        self.size = 0
        self.widths = {}
        self.offsets = {}
        self.base = {}

    def key(self, namespace: str, *row_list: int) -> SlotKey:
        stages = self.stages
        classes = []
        for row in row_list:
            a, i = stages.rows.locate(row)
            if a in stages.chain_offset:
                classes.append((("chain", a), i + stages.chain_offset[a]))
            else:
                classes.append((("row", row), None))
        on_chains = [s for _, s in classes if s is not None]
        if not on_chains:
            key = ("fixed", namespace, tuple(sorted(row_list)))
        else:
            least = min(on_chains)
            rel = tuple(sorted((c, None if s is None else s - least) for c, s in classes))
            key = ("stage", namespace, rel, least)
        self.keys.add(key)
        return key

    def place(self) -> None:
        """Lay the slots out: each namespace's stage region, then the fixed slots."""
        for key in sorted(self.keys, key=repr):
            if key[0] == "stage":
                rels = self.offsets.setdefault(key[1], {})
                rels.setdefault(key[2], len(rels))
        for namespace, rels in sorted(self.offsets.items()):
            self.base[namespace] = self.size
            self.widths[namespace] = len(rels)
            self.size += len(rels) * self.stages.count
        for key in sorted(self.keys, key=repr):
            if key[0] == "stage":
                self.layout[key] = self.slot(key)
        for key in sorted((k for k in self.keys if k[0] == "fixed"), key=repr):
            self.layout[key] = self.size
            self.size += 1

    def slot(self, key: SlotKey) -> int:
        """The slot of a key (after :meth:`place`)."""
        if key[0] == "stage":
            offset = self.offsets[key[1]][key[2]]
            return self.base[key[1]] + offset * self.stages.count + key[3]
        return self.layout[key]

    def step(self, key: SlotKey, stages: int) -> int:
        """How far the slot moves when its rows move ``stages`` stages along their chains."""
        return stages if key[0] == "stage" else 0


Operation = tuple  # (kind, destination key, operand keys...)


def pivot_operations(slots: Slots, pivot: int, column: list[int]) -> list[Operation]:
    """Right-looking LDL of one pivot: ``r = 1/d``; then for each row k of the column, in
    order, one ``update``: ``t = F[k, j] r``, ``F[i, k] -= F[i, j] t`` for the rows i from k on
    (``F[i, j]`` still the Schur complement's), then ``F[k, j] = t`` (``t`` a local value)."""
    entry = slots.key
    inverse = entry("inverse", pivot)
    result: list[Operation] = [("recip", inverse, entry("F", pivot, pivot))]
    for index, k in enumerate(column):
        pairs = [key for i in column[index:] for key in (entry("F", i, k), entry("F", i, pivot))]
        result.append(("update", entry("F", k, pivot), inverse, *pairs))
    return result


@dataclass
class Program:
    """Items: ``("ops", operations)`` or ``("loop", count, body, shift, reverse)``: the body run
    for k = 1..count (count..1 if ``reverse``) with every slot moved by ``k shift`` stages."""

    slots: Slots
    items: list[tuple]

    def length(self) -> int:
        """Operations written (a loop's body once)."""
        return sum(len(item[1]) if item[0] == "ops" else len(item[2]) for item in self.items)

    def executed(self) -> int:
        return sum(
            len(item[1]) if item[0] == "ops" else item[1] * len(item[2]) for item in self.items
        )


Pivots = list[tuple[int, list[int]]]


def pivot_items(factor: StageFactor) -> list[tuple]:
    """The factor's pivots in order: ``("pivots", pivots)``, or ``("loop", count, pivots,
    shift)`` for ``pivots`` repeated ``count`` times, moved by ``k shift`` stages the k-th time."""
    stages = factor.stages
    rows = stages.rows

    def moved(row: int, shift: int) -> int:
        return rows.row(*_shifted(stages, rows.locate(row), shift))

    items: list[tuple] = []
    recent: list[Pivots] = []
    for segment in factor.segments:
        if segment[0] == "sweep":
            for item in segment[2]:
                if item[0] == "pivot":
                    last = (item[1], item[2])
                    items.append(("pivots", [last]))
                else:
                    items.append(("loop", item[1], [last], 1))
                    last = (moved(last[0], item[1]), [moved(r, item[1]) for r in last[1]])
        elif segment[0] == "stage":
            recent.append(segment[2])
            items.append(("pivots", segment[2]))
        else:
            _, _, count, period = segment
            template = recent[-period:]
            items.append(
                ("loop", count // period, [pc for pivots in template for pc in pivots], period)
            )
            recent = [
                [(moved(p, count), [moved(r, count) for r in c]) for p, c in pivots]
                for pivots in template
            ]
    items.append(("pivots", factor.border))
    return items


def _rows_with_diagonal(rows: Rows) -> set[int]:
    """The rows with a structural nonzero on the diagonal."""
    result: set[int] = set()
    for run in rows.diagonal:
        result.update(range(run.start, run.start + run.step * run.count, run.step))
    return result


def vanishing_pivot(factor: StageFactor) -> int | None:
    """The first pivot of an elimination that is zero whatever the values of the matrix's entries,
    or None.

    A pivot is the ratio of two leading minors of the matrix in the elimination order. For typical
    values, a leading minor is not zero exactly when its rows can be paired with its columns
    through structural nonzeros. A diagonal entry that is structurally zero and filled is not
    enough: two rows eliminated fill the block of four others, but with a matrix of rank 2, and
    its third pivot vanishes. The pairing is extended pivot by pivot: a row with a diagonal entry
    pairs with its own column, and another one looks for an augmenting path, which is short on
    stages.

    Args:
        factor (StageFactor): the elimination.

    Returns:
        int | None: the row of that pivot (of the folded matrix when ``factor.fold`` is set).
    """
    stages = factor.stages
    rows = stages.rows
    with_diagonal = _rows_with_diagonal(rows)
    if len(with_diagonal) == sum(atom.count for atom in rows.atoms):
        return None  # no zero diagonal entry
    row_of: dict[int, int] = {}  # column -> the row paired with it
    column_of: dict[int, int] = {}  # row -> the column paired with it

    def pivots_in_order() -> Iterator[int]:
        """The pivots, the loops followed iteration by iteration."""
        for item in pivot_items(factor):
            if item[0] == "pivots":
                yield from (pivot for pivot, _ in item[1])
                continue
            _, count, template, shift = item
            for k in range(1, count + 1):
                for pivot, _ in template:
                    yield rows.row(*_shifted(stages, rows.locate(pivot), k * shift))

    def paired(pivot: int) -> bool:
        """Pair the rows of the pivots up to ``pivot`` with their columns."""
        came_from: dict[int, int] = {}  # column -> row it was reached from
        queue = deque([pivot])
        while queue:
            row = queue.popleft()
            columns = [rows.row(*key) for key in rows.neighbours(*rows.locate(row))]
            if row in with_diagonal:
                columns.append(row)
            for column in columns:
                if column in came_from or (column != pivot and column not in row_of):
                    continue  # seen, or of a later pivot
                came_from[column] = row
                if column != pivot:
                    queue.append(row_of[column])
                    continue
                while True:  # shift the pairs along the path
                    row = came_from[column]
                    before = column_of.get(row, pivot)
                    row_of[column], column_of[row] = row, column
                    if row == pivot:
                        return True
                    column = before
        return False

    for pivot in pivots_in_order():
        if pivot in with_diagonal:
            row_of[pivot] = column_of[pivot] = pivot
        elif not paired(pivot):
            return pivot
    return None


def _program(slots: Slots, items: list[tuple], operations_of, reverse: bool = False) -> list[tuple]:
    """Program items from pivot items, with the operations of each pivot; ``reverse`` runs the
    pivots backwards."""
    result = []
    for item in reversed(items) if reverse else items:
        pivots = item[1] if item[0] == "pivots" else item[2]
        if reverse:
            pivots = pivots[::-1]
        operations_list = [op for p, c in pivots for op in operations_of(slots, p, c)]
        if item[0] == "pivots":
            result.append(("ops", operations_list))
        else:
            result.append(("loop", item[1], operations_list, item[3], reverse))
    return result


class _LeftLooking:
    """The earlier pivots whose column holds a row, for the left-looking LDL: the pivots met so
    far one by one, and the loops met so far (each iteration's pivots found by their shift)."""

    stages: Stages
    rows: Rows
    border: set[int]
    columns: dict[int, set[int]]  # pivot met one by one -> its column
    holding: dict[int, list[int]]  # row -> pivots met one by one whose column holds it
    loops: list[tuple[int, int, dict[int, list[tuple[int, int, list[int]]]]]]
    # (count, shift, chain -> [(position of the row, pivot, column)]) of each loop met
    read_pairs: set[tuple[int, int]]  # pairs of border rows, no matrix entry, read by a pivot
    canonical: bool  # earlier pivots in an order that moves with the rows (to compare iterations)

    def __init__(self, stages: Stages) -> None:
        self.stages = stages
        self.rows = stages.rows
        self.border = {stages.rows.row(*key) for key in stages.border}
        self.columns = {}
        self.holding = {}
        self.loops = []
        self.read_pairs = set()
        self.canonical = False

    def moved(self, row: int, shift: int) -> int:
        return self.rows.row(*_shifted(self.stages, self.rows.locate(row), shift))

    def add(self, pivot: int, column: list[int]) -> None:
        self.columns[pivot] = set(column)
        for row in column:
            self.holding.setdefault(row, []).append(pivot)

    def remove(self, pivot: int) -> None:
        for row in self.columns.pop(pivot):
            self.holding[row].remove(pivot)

    def add_loop(self, count: int, template: list[tuple[int, list[int]]], shift: int) -> None:
        by_chain: dict[int, list[tuple[int, int, list[int]]]] = {}
        for pivot, column in template:
            for row in column:
                a, i = self.rows.locate(row)
                if a in self.stages.chain_offset:
                    by_chain.setdefault(a, []).append((i, pivot, column))
                elif row not in self.border:
                    raise NoStages("a short row in a repeated stage")
        self.loops.append((count, shift, by_chain))

    def earlier(self, row: int) -> list[tuple[int, set[int]]]:
        """The earlier pivots whose column holds ``row``, with their columns (the loops' only
        for a row on a chain: a border row is in every iteration's column, and its entries are
        updated in place instead)."""
        found = {k: self.columns[k] for k in self.holding.get(row, [])}
        a, i = self.rows.locate(row)
        if a not in self.stages.chain_offset:
            return self._ordered(row, found)
        for count, shift, by_chain in self.loops:
            for j, pivot, column in by_chain.get(a, []):
                delta = i - j
                # iteration 1 + delta / shift (the entries are the first iteration's)
                if delta >= 0 and delta % shift == 0 and delta // shift < count:
                    k = self.moved(pivot, delta)
                    if k not in found:
                        found[k] = {self.moved(r, delta) for r in column}
        return self._ordered(row, found)

    def _ordered(self, row: int, found: dict[int, set[int]]) -> list[tuple[int, set[int]]]:
        """The earlier pivots in the order found, or with ``canonical`` in an order that the
        rows' moving along the chains does not change: those on a chain by chain and stage
        relative to ``row``'s, then the others by row."""
        if not self.canonical:
            return list(found.items())
        own = self.stages.stage(*self.rows.locate(row)) or 0

        def order(pivot: int) -> tuple:
            a, i = self.rows.locate(pivot)
            if a in self.stages.chain_offset:
                return (0, a, self.stages.stage(a, i) - own)
            return (1, pivot, 0)

        return sorted(found.items(), key=lambda pair: order(pair[0]))

    def operation(self, slots: Slots, pivot: int, column: list[int]) -> Operation:
        """The left-looking LDL of one pivot, as one ``column`` operation: ``w_m = L[j, k_m]
        D[k_m]`` for the earlier pivots ``k_m`` whose column holds j; ``D[j] = A[j, j] - sum
        L[j, k_m] w_m``; ``r = 1/D[j]``; each ``L[i, j] = (A[i, j] - sum L[i, k_m] w_m) r``
        over the ``k_m`` whose column also holds i; then, for a pivot off the border, the
        border's entries updated in place, ``F[b, c] -= L[b, j] u_c`` with ``u_c = L[c, j]
        D[j]``. The specification lists these steps, with indices into the keys."""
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
            """Whether ``F[i, pivot]`` holds a value on entry: a matrix entry, or for two
            border rows, the in-place updates of the pivots off the border (zero without
            them: :meth:`border_pairs` and ``read_pairs`` are zeroed first)."""
            if rows.has_entry(i, pivot):
                return True
            if on_border and i in self.border:
                self.read_pairs.add((i, pivot))
                return True
            return False

        steps: list[tuple] = []
        for m, (k, _) in enumerate(found):
            steps.append(("w", m, index(entry("F", pivot, k)), index(entry("F", k, k))))
        terms = tuple((index(entry("F", pivot, k)), m) for m, (k, _) in enumerate(found))
        steps.append(("diagonal", index(entry("F", pivot, pivot)), given(pivot), terms))
        steps.append(("inverse", index(entry("inverse", pivot))))
        border_rows = [] if on_border else [i for i in column if i in self.border]
        kept = {i: u for u, i in enumerate(border_rows)}
        for i in column:
            terms = tuple((index(entry("F", i, k)), m) for m, (k, c) in enumerate(found) if i in c)
            steps.append(("entry", index(entry("F", i, pivot)), given(i), terms, kept.get(i)))
        for x, b in enumerate(border_rows):
            for c in border_rows[x:]:
                steps.append(
                    ("border", index(entry("F", b, c)), index(entry("F", b, pivot)), kept[c])
                )
        return ("column", tuple(steps), *keys)

    def border_pairs(self) -> set[tuple[int, int]]:
        """The pairs of border rows whose entries are updated in place (from a pivot off the
        border), so that those without a matrix entry start at zero."""
        pairs = set()
        for pivot, column in self.columns.items():
            if pivot in self.border:
                continue
            border_rows = [i for i in column if i in self.border]
            pairs.update((b, c) for x, b in enumerate(border_rows) for c in border_rows[x:])
        for _, _, by_chain in self.loops:
            for entries in by_chain.values():
                for _, pivot, column in entries:
                    border_rows = [i for i in column if i in self.border]
                    pairs.update((b, c) for x, b in enumerate(border_rows) for c in border_rows[x:])
        return pairs


def _moved_key(key: SlotKey, stages: int) -> SlotKey:
    """The key of a slot whose rows moved ``stages`` stages along their chains."""
    if key[0] == "stage":
        return (*key[:3], key[3] + stages)
    return key


# operations whose second element is a spec (the last three: the LU's, codegen/core/stage_lu.py)
SPECIFIED = ("column", "forward", "backward", "lu_column", "scale", "lu_backward")


def _left_looking_items(
    factor: StageFactor, slots: Slots, operation_of, builder: _LeftLooking | None = None
) -> tuple[list, _LeftLooking]:
    """Program items over the pivot items, each pivot's operation from ``operation_of(builder,
    slots, pivot, column)`` with the earlier pivots known to the builder (a new
    :class:`_LeftLooking` unless given; the loops' bodies written as their iteration 0).

    A repeated stage of the factor (``pivot_items``) repeats the pattern of its fill, not always
    the earlier pivots that a left-looking operation reads: a pivot before the loop off the
    chains (which the loop does not move), or near an irregular stage, may hold the rows of the
    first iterations only. Each iteration's operations are therefore compared with the first's,
    moved (with the earlier pivots in an order that moves with the rows, since the order found
    can alternate between iterations with the same terms), and a loop covers only the iterations
    equal to its first; the others start a new loop. Without this check, an iteration would read an entry that no operation writes (NaN in
    the generated C, whose memory starts as NaN)."""
    if builder is None:
        builder = _LeftLooking(factor.stages)
    items: list[tuple] = []

    def operations_of(pivots: Pivots) -> list[Operation]:
        """The operations of one iteration's pivots, each seeing the ones before it."""
        result = []
        for pivot, column in pivots:
            result.append(operation_of(builder, slots, pivot, column))
            builder.add(pivot, column)
        for pivot, _ in pivots:
            builder.remove(pivot)
        return result

    def moved_operations(operations_list: list[Operation], stages: int) -> list[Operation]:
        """The operations with their keys moved by ``stages`` stages."""
        return [
            (kind, rest[0], *[_moved_key(x, stages) for x in rest[1:]])
            if kind in SPECIFIED
            else (kind, *[_moved_key(x, stages) for x in rest])
            for kind, *rest in operations_list
        ]

    def moved_pivots(pivots: Pivots, stages: int) -> Pivots:
        """The pivots and their columns moved by ``stages`` stages."""
        return [
            (builder.moved(p, stages), [builder.moved(r, stages) for r in column])
            for p, column in pivots
        ]

    for item in pivot_items(factor):
        if item[0] == "pivots":
            operations_list = []
            for pivot, column in item[1]:
                operations_list.append(operation_of(builder, slots, pivot, column))
                builder.add(pivot, column)
            items.append(("ops", operations_list))
            continue
        _, count, template, shift = item
        done = 0  # iterations already in items
        while done < count:
            # the body: the first iteration of this loop, its earlier pivots found through the
            # pivots before it; the program moves the body by k shifts at its iteration k, so it
            # is written as its iteration 0
            first = moved_pivots(template, (done + 1) * shift)
            body = moved_operations(operations_of(first), -shift)
            # the iterations compared with the earlier pivots in an order that moves with the
            # rows (the order found can alternate between iterations, with the same terms)
            builder.canonical = True
            reference = moved_operations(operations_of(first), -shift)
            run = 1
            while done + run < count:
                builder.add_loop(run, first, shift)  # the iterations done + 1 ... done + run
                following = operations_of(moved_pivots(template, (done + run + 1) * shift))
                builder.loops.pop()
                if moved_operations(following, -(run + 1) * shift) != reference:
                    break
                run += 1
            builder.canonical = False
            items.append(("loop", run, body, shift, False))
            builder.add_loop(run, first, shift)
            done += run
    return items, builder


def ldl_program(factor: StageFactor) -> Program:
    """The numeric LDL of a stage factor, left-looking (:meth:`_LeftLooking.operation`); the
    factor's slots hold the matrix's entries on entry (the others are not read, except the
    border's, set to zero first: a border pivot reads its entries with other border rows, which
    the pivots off the border update in place)."""
    slots = Slots(factor.stages)
    items, builder = _left_looking_items(
        factor, slots, lambda builder, slots, p, c: builder.operation(slots, p, c)
    )
    zeros = [
        ("zero", slots.key("F", b, c))
        for b, c in sorted(builder.border_pairs() | builder.read_pairs)
        if not factor.stages.rows.has_entry(b, c)
    ]
    return Program(slots, [("ops", zeros), *items])


def solve_program(factor: StageFactor, slots: Slots, vector: str = "y") -> Program:
    """``A \\ b`` from the LDL of a stage factor (in its slots): the slots of namespace
    ``vector`` hold ``b`` by row on entry and the solution on exit. Forward, left-looking:
    ``z[j] -= sum L[j, k] z[k]`` over the earlier pivots k whose column holds j (for a pivot off
    the border; the border's rows are updated in place, ``z[b] -= L[b, j] z[j]``); backward:
    ``x[j] = z[j] / D[j] - sum L[i, j] x[i]`` over the rows i of its column."""
    entry = slots.key

    def forward(builder: _LeftLooking, slots: Slots, pivot: int, column: list[int]) -> Operation:
        found = builder.earlier(pivot)
        on_border = pivot in builder.border
        if on_border:
            found = [(k, c) for k, c in found if k in builder.border]
        border_rows = [] if on_border else [i for i in column if i in builder.border]
        keys = [entry(vector, pivot)]
        for k, _ in found:
            keys += [entry("F", pivot, k), entry(vector, k)]
        for b in border_rows:
            keys += [entry(vector, b), entry("F", b, pivot)]
        return ("forward", (len(found), len(border_rows)), *keys)

    def backward(slots: Slots, pivot: int, column: list[int]) -> list[Operation]:
        keys = [entry(vector, pivot), entry("inverse", pivot)]
        for i in column:
            keys += [entry("F", i, pivot), entry(vector, i)]
        return [("backward", len(column), *keys)]

    items, _ = _left_looking_items(factor, slots, forward)
    return Program(slots, items + _program(slots, pivot_items(factor), backward, reverse=True))


def _column(steps: tuple, memory: np.ndarray, places: list[int]) -> None:
    """Run the steps of a ``column`` operation (:meth:`_LeftLooking.operation`) on the slots
    ``places`` of its keys."""
    w: dict[int, float] = {}
    kept: dict[int, float] = {}
    r = 0.0
    for step in steps:
        if step[0] == "w":
            w[step[1]] = memory[places[step[2]]] * memory[places[step[3]]]
        elif step[0] in ("diagonal", "entry"):
            value = memory[places[step[1]]] if step[2] else 0.0
            for x, m in step[3]:
                value -= memory[places[x]] * w[m]
            if step[0] == "diagonal":
                memory[places[step[1]]] = value
                r = 1.0 / value
            else:
                memory[places[step[1]]] = value * r
                if step[4] is not None:
                    kept[step[4]] = value
        elif step[0] == "inverse":
            memory[places[step[1]]] = r
        else:  # border
            memory[places[step[1]]] -= memory[places[step[2]]] * kept[step[3]]


def _lu_column(steps: tuple, memory: np.ndarray, places: list[int]) -> None:
    """Run the steps of an ``lu_column`` operation (``stage_lu._LU.operation``) on the slots
    ``places`` of its keys."""
    r = 0.0
    for step in steps:
        if step[0] == "diagonal":
            _, destination, given, terms, scale, threshold, absolutes = step
            value = memory[places[destination]] if given else 0.0
            for x, y in terms:
                value -= memory[places[x]] * memory[places[y]]
            if scale is not None:  # as the scalar LU's guard_pivot
                largest = max([memory[places[scale]]] + [abs(memory[places[a]]) for a in absolutes])
                least = threshold * largest
                if abs(value) < least:
                    value = least if value >= 0 else -least
            memory[places[destination]] = value
            r = 1.0 / value
        elif step[0] == "inverse":
            memory[places[step[1]]] = r
        elif step[0] == "entry":
            _, lower, upper, given, lower_terms, upper_terms, column_scale = step
            value = memory[places[lower]] if given else 0.0
            for x, y in lower_terms:
                value -= memory[places[x]] * memory[places[y]]
            if column_scale is not None:  # the scale of column i, before A[j, i] is overwritten
                place = places[column_scale]
                memory[place] = max(memory[place], abs(memory[places[upper]]))
            other = memory[places[upper]] if given else 0.0
            for x, y in upper_terms:
                other -= memory[places[x]] * memory[places[y]]
            memory[places[lower]] = value * r
            memory[places[upper]] = other
        else:  # border
            memory[places[step[1]]] -= memory[places[step[2]]] * memory[places[step[3]]]


def run_program(program: Program, memory: np.ndarray) -> None:
    """Run a program on the slots ``memory`` (placed)."""
    slots = program.slots
    for item in program.items:
        if item[0] == "ops":
            repetitions = [(item[1], 0)]
        else:
            ks = range(1, item[1] + 1)
            repetitions = [(item[2], k * item[3]) for k in (reversed(ks) if item[4] else ks)]
        for body, shift in repetitions:
            for kind, destination, *operands in body:
                if kind in SPECIFIED:
                    places = [slots.slot(o) + slots.step(o, shift) for o in operands]
                    if kind == "column":
                        _column(destination, memory, places)
                    elif kind == "lu_column":
                        _lu_column(destination, memory, places)
                    elif kind == "scale":
                        memory[places[0]] = max(abs(memory[p]) for p in places[1:])
                    elif kind == "lu_backward":
                        value = memory[places[0]]
                        for x in range(destination):
                            value -= memory[places[2 + 2 * x]] * memory[places[3 + 2 * x]]
                        memory[places[0]] = value * memory[places[1]]
                    elif kind == "forward":
                        terms, border_count = destination
                        value = memory[places[0]]
                        for x in range(terms):
                            value -= memory[places[1 + 2 * x]] * memory[places[2 + 2 * x]]
                        memory[places[0]] = value
                        for x in range(border_count):
                            base = 1 + 2 * terms + 2 * x
                            memory[places[base]] -= memory[places[base + 1]] * value
                    else:
                        value = memory[places[0]] * memory[places[1]]
                        for x in range(destination):
                            value -= memory[places[2 + 2 * x]] * memory[places[3 + 2 * x]]
                        memory[places[0]] = value
                    continue
                d = slots.slot(destination) + slots.step(destination, shift)
                a = [slots.slot(o) + slots.step(o, shift) for o in operands]
                if kind == "zero":
                    memory[d] = 0.0
                    continue
                if kind == "update":
                    t = memory[d] * memory[a[0]]
                    for target, source in zip(a[1::2], a[2::2]):
                        memory[target] -= memory[source] * t
                    memory[d] = t
                elif kind == "recip":
                    memory[d] = 1.0 / memory[a[0]]
                elif kind == "mul":
                    memory[d] = memory[a[0]] * memory[a[1]]
                elif kind == "submul":
                    memory[d] -= memory[a[0]] * memory[a[1]]
                else:
                    memory[d] = memory[a[0]]


def operations(columns: list[int]) -> int:
    """Multiplications of the numeric LDL, about: sum of c (c + 3) / 2."""
    return sum(c * (c + 3) // 2 for c in columns)


def factor_pivots(factor: StageFactor) -> list[tuple[int, list[int]]]:
    """The pivots of the whole factor in order, each with the rows of its column of L (as
    many as the matrix has rows: for checks), as rows of the original matrix (unfolded)."""
    stages = factor.stages
    rows = stages.rows

    def moved(row: int, shift: int) -> int:
        return rows.row(*_shifted(stages, rows.locate(row), shift))

    result: list[tuple[int, list[int]]] = []
    recent: list[list[tuple[int, list[int]]]] = []  # the pivots of the last stages, in order
    for segment in factor.segments:
        if segment[0] == "sweep":
            for item in segment[2]:
                if item[0] == "pivot":
                    result.append((item[1], item[2]))
                    continue
                pivot, column = result[-1]
                result.extend(
                    (moved(pivot, k), [moved(r, k) for r in column]) for k in range(1, item[1] + 1)
                )
            continue
        if segment[0] == "stage":
            recent.append(segment[2])
            result.extend(segment[2])
            continue
        _, _, count, period = segment
        template = recent[-period:]
        for repetition in range(count // period):
            shift = (repetition + 1) * period
            for pivots in template:
                result.extend((moved(p, shift), [moved(r, shift) for r in c]) for p, c in pivots)
        recent = [
            [(moved(p, count), [moved(r, count) for r in c]) for p, c in pivots]
            for pivots in template
        ]
    result.extend(factor.border)
    fold = factor.fold
    if fold is not None:
        result = [(fold.row(p), sorted(fold.row(r) for r in c)) for p, c in result]
    return result
