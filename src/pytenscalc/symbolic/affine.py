"""Affine blocks: sets of subscripts given by an integer box and an affine map.

An :class:`AffineBlock` lists the subscripts ``start + sum_i k_i steps[i]``, ``0 <= k_i <
counts[i]``, in box order (the first coordinate the fastest). It describes, with a few numbers,
index lists that would otherwise be as long as the tensor: a slice (one coordinate), a diagonal (one
coordinate that moves two subscripts), the box of a sub-tensor in row-major order, a repetition (a
coordinate of step 0). Nodes that take index lists (``subsref``, ``vec2tensor``) store blocks when
the list is regular, so that building, hashing and comparing them costs the same whatever the sizes.

Normal forms, so that equal index lists give the same node:

- a block is normalized (:meth:`AffineBlock.normalized`): no coordinate of count 1, no two
  consecutive coordinates that make one run, a canonical empty block;
- an explicit list that is one block (:func:`find_block`) is stored as that block; an irregular
  list stays a tuple.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class AffineBlock:
    """The subscripts ``start + sum_i k_i steps[i]``, ``0 <= k_i < counts[i]``, in box order.

    Attributes:
        start (tuple[int, ...]): subscripts at ``k = 0``; its length is the number of subscripts
            (the block's ``ndim``).
        steps (tuple[tuple[int, ...], ...]): subscript step of each coordinate, innermost (fastest)
            first; each of length ``ndim``.
        counts (tuple[int, ...]): number of values of each coordinate; same length as ``steps``.
    """

    start: tuple[int, ...]
    steps: tuple[tuple[int, ...], ...] = ()
    counts: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        # plain ints, so that equal blocks have equal reprs (the structural hash reads them)
        object.__setattr__(self, "start", tuple(int(s) for s in self.start))
        object.__setattr__(self, "steps", tuple(tuple(int(s) for s in step) for step in self.steps))
        object.__setattr__(self, "counts", tuple(int(n) for n in self.counts))
        if len(self.steps) != len(self.counts):
            raise ValueError("AffineBlock: as many steps as counts are needed")
        if any(len(step) != len(self.start) for step in self.steps):
            raise ValueError("AffineBlock: each step needs one entry per subscript")
        if any(n < 0 for n in self.counts):
            raise ValueError("AffineBlock: negative count")

    @staticmethod
    def run(start: int, step: int, count: int) -> AffineBlock:
        """One-subscript block ``start + k step``, ``0 <= k < count``, normalized.

        Args:
            start (int): first value.
            step (int): step (0 repeats the value).
            count (int): number of values.

        Returns:
            AffineBlock: the block.
        """
        return AffineBlock((start,), ((step,),), (count,)).normalized()

    @staticmethod
    def from_range(values: range) -> AffineBlock:
        """The block of a Python ``range``.

        Args:
            values (range): the range.

        Returns:
            AffineBlock: the normalized block.
        """
        return AffineBlock.run(values.start, values.step, len(values))

    @staticmethod
    def product(axes: Sequence[AffineBlock]) -> AffineBlock:
        """The subscripts of the Cartesian product of one-subscript blocks, in row-major order
        (the last axis the fastest), as ``np.ix_`` and ``np.meshgrid(indexing="ij")`` give them.

        Args:
            axes (Sequence[AffineBlock]): one block with ``ndim == 1`` per axis.

        Returns:
            AffineBlock: the normalized block, with ``ndim == len(axes)``.
        """
        ndim = len(axes)
        if any(block.ndim != 1 for block in axes):
            raise ValueError("AffineBlock.product: each axis needs a block of one subscript")
        if any(block.size == 0 for block in axes):
            return AffineBlock.empty(ndim)
        start = tuple(block.start[0] for block in axes)
        steps: list[tuple[int, ...]] = []
        counts: list[int] = []
        for axis in reversed(range(ndim)):
            for step, count in zip(axes[axis].steps, axes[axis].counts):
                steps.append(tuple(step[0] if a == axis else 0 for a in range(ndim)))
                counts.append(count)
        return AffineBlock(start, tuple(steps), tuple(counts)).normalized()

    @staticmethod
    def empty(ndim: int) -> AffineBlock:
        """The canonical empty block.

        Args:
            ndim (int): number of subscripts.

        Returns:
            AffineBlock: a block with no entries.
        """
        return AffineBlock((0,) * ndim, ((0,) * ndim,), (0,))

    @property
    def ndim(self) -> int:
        """int: number of subscripts of each entry."""
        return len(self.start)

    @property
    def size(self) -> int:
        """int: number of entries."""
        return int(np.prod(self.counts, dtype=np.int64))

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Smallest and largest value of each subscript, without listing the entries.

        Returns:
            tuple[np.ndarray, np.ndarray]: shapes: (ndim,), (ndim,); meaningless for an empty
            block.
        """
        low = np.array(self.start, dtype=np.int64)
        high = low.copy()
        for step, count in zip(self.steps, self.counts):
            reach = np.array(step, dtype=np.int64) * (count - 1)
            low += np.minimum(reach, 0)
            high += np.maximum(reach, 0)
        return low, high

    def subscripts(self) -> np.ndarray:
        """Subscripts of the entries, in box order (the first coordinate the fastest).

        Returns:
            np.ndarray: shape: (ndim, size).
        """
        if self.size == 0:
            return np.zeros((self.ndim, 0), dtype=np.int64)
        if not self.counts:
            return np.array(self.start, dtype=np.int64).reshape(self.ndim, 1)
        grids = np.indices(self.counts[::-1]).reshape(len(self.counts), -1)[::-1]  # (rank, size)
        steps = np.array(self.steps, dtype=np.int64).reshape(len(self.counts), self.ndim)
        return np.array(self.start, dtype=np.int64)[:, None] + steps.T @ grids

    def normalized(self) -> AffineBlock:
        """The same entries in the same order, in normal form: coordinates of count 1 dropped,
        consecutive coordinates that make one run merged, the canonical empty block.

        Returns:
            AffineBlock: the normal form.
        """
        if self.size == 0:
            return AffineBlock.empty(self.ndim)
        steps = []
        counts = []
        for step, count in zip(self.steps, self.counts):
            if count == 1:
                continue
            if steps and step == tuple(counts[-1] * s for s in steps[-1]):
                counts[-1] *= count  # this coordinate continues the run of the previous one
                continue
            steps.append(step)
            counts.append(count)
        return AffineBlock(self.start, tuple(steps), tuple(counts))


def find_block(points: np.ndarray) -> AffineBlock | None:
    """The block whose entries, in box order, are the given points, if there is one.

    Takes the first run of points with a constant step as the innermost coordinate, then looks
    for the outer coordinates among the starts of the runs. The cost grows with the number of
    points: this is for lists written out explicitly.

    Args:
        points (np.ndarray): shape: (n, ndim).

    Returns:
        AffineBlock | None: the normalized block, or None for an irregular list.
    """
    points = np.asarray(points, dtype=np.int64)
    n, ndim = points.shape
    if n == 0:
        return AffineBlock.empty(ndim)
    if n == 1:
        return AffineBlock(tuple(points[0]))
    differences = points[1:] - points[:-1]  # shape: (n - 1, ndim)
    step = differences[0]
    breaks = np.flatnonzero(np.any(differences != step, axis=1))
    length = n if len(breaks) == 0 else int(breaks[0]) + 1  # points in the first run
    if length == n:
        return AffineBlock(tuple(points[0]), (tuple(step),), (n,)).normalized()
    if n % length:
        return None
    chunks = points.reshape(n // length, length, ndim)
    shifts = chunks[:, :1, :] - chunks[:1, :1, :]  # shape: (n // length, 1, ndim)
    if np.any(chunks - shifts != chunks[:1]):
        return None
    outer = find_block(chunks[:, 0, :])
    if outer is None:
        return None
    return AffineBlock(
        tuple(points[0]), (tuple(step),) + outer.steps, (length,) + outer.counts
    ).normalized()


IndexSet = AffineBlock | tuple[int, ...]
"""The subscripts kept along one axis by a ``subsref``: a one-subscript block, or a tuple of
irregular subscripts."""

SubscriptList = tuple[AffineBlock, ...] | tuple[tuple[int, ...], ...]
"""The subscripts of the entries of a ``vec2tensor``, in order: blocks one after the other, or a
tuple of irregular rows."""


def index_set(values: Any, n: int, axis: int = 0) -> IndexSet:
    """Normal form of the subscripts kept along one axis, checked against its length.

    Args:
        values (Any): an :class:`AffineBlock` of one subscript, a ``range``, or a sequence of
            integers (0-based, repetitions allowed).
        n (int): the length of the axis.
        axis (int): the axis, for the error messages.

    Returns:
        IndexSet: a normalized block, or a tuple of integers for an irregular list.
    """
    if isinstance(values, range):
        values = AffineBlock.from_range(values)
    if isinstance(values, AffineBlock):
        if values.ndim != 1:
            raise ValueError(f"subscripts of axis {axis}: a block of one subscript is needed")
        result: IndexSet = values.normalized()
        if values.size:
            low, high = values.bounds()
            if low[0] < 0 or high[0] >= n:
                raise IndexError(f"subscript out of range [0, {n}) in dimension {axis}")
        return result
    array = np.asarray(values, dtype=np.int64).reshape(-1)
    if np.any(array < 0) or np.any(array >= n):
        raise IndexError(f"subscript out of range [0, {n}) in dimension {axis}")
    block = find_block(array[:, None])
    if block is not None:
        return block
    return tuple(int(i) for i in array)


def index_size(values: IndexSet) -> int:
    """Number of subscripts in an index set.

    Args:
        values (IndexSet): the index set.

    Returns:
        int: its length.
    """
    return values.size if isinstance(values, AffineBlock) else len(values)


def expand_index(values: IndexSet) -> np.ndarray:
    """The subscripts of an index set, listed.

    Args:
        values (IndexSet): the index set.

    Returns:
        np.ndarray: shape: (index_size(values),).
    """
    if isinstance(values, AffineBlock):
        return values.subscripts()[0]
    return np.asarray(values, dtype=np.int64).reshape(-1)


def subscript_list(values: Any, ndim: int) -> SubscriptList:
    """Normal form of the subscripts of the entries of a ``vec2tensor``.

    Args:
        values (Any): an :class:`AffineBlock`, a sequence of blocks (their entries one after the
            other), or an ``n x ndim`` array of subscripts.
        ndim (int): number of subscripts of each entry.

    Returns:
        SubscriptList: non-empty normalized blocks, or a tuple of rows for an irregular list.
    """
    if isinstance(values, AffineBlock):
        values = (values,)
    if (
        isinstance(values, (tuple, list))
        and values
        and all(isinstance(block, AffineBlock) for block in values)
    ):
        if any(block.ndim != ndim for block in values):
            raise ValueError(f"vec2tensor: blocks of {ndim} subscripts are needed")
        blocks = tuple(block.normalized() for block in values if block.size)
        return blocks
    array = np.asarray(values, dtype=np.int64).reshape(-1, ndim)
    block = find_block(array)
    if block is not None:
        return (block,) if block.size else ()
    return tuple(tuple(int(i) for i in row) for row in array)


def subscript_count(values: SubscriptList) -> int:
    """Number of entries in a subscript list.

    Args:
        values (SubscriptList): the list.

    Returns:
        int: its length.
    """
    return sum(item.size if isinstance(item, AffineBlock) else 1 for item in values)


def expand_subscripts(values: SubscriptList, ndim: int) -> np.ndarray:
    """The subscripts of a subscript list, listed.

    Args:
        values (SubscriptList): the list.
        ndim (int): number of subscripts of each entry.

    Returns:
        np.ndarray: shape: (subscript_count(values), ndim).
    """
    if values and isinstance(values[0], AffineBlock):
        parts = [block.subscripts().T for block in values]  # type: ignore[union-attr]
        return np.concatenate(parts, axis=0)
    return np.asarray(values, dtype=np.int64).reshape(-1, ndim)


def complement(values: AffineBlock, n: int) -> list[AffineBlock] | None:
    """The subscripts of ``range(n)`` not in a one-coordinate block, as a few runs.

    Args:
        values (AffineBlock): a block of one subscript with at most one coordinate, and a
            nonzero step (no repetitions).
        n (int): the length of the axis.

    Returns:
        list[AffineBlock] | None: increasing runs, at most ``step + 1`` of them; None for a block
        with more coordinates or repetitions.
    """
    if values.size == 0:
        return [AffineBlock.run(0, 1, n)]
    if len(values.counts) > 1:
        return None
    low, high = values.bounds()
    first, last = int(low[0]), int(high[0])
    step = abs(values.steps[0][0]) if values.counts else 1
    if step == 0:
        return None
    count = values.size
    pieces = [AffineBlock.run(0, 1, first)]
    pieces += [AffineBlock.run(first + r, step, count - 1) for r in range(1, step)]
    pieces.append(AffineBlock.run(last + 1, 1, n - last - 1))
    return [piece for piece in pieces if piece.size]
