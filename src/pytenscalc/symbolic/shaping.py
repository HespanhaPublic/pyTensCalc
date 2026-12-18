"""Reshaping, indexing, concatenation and permutation of dimensions."""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from typing import Any

import numpy as np

from .affine import (
    AffineBlock,
    complement,
    expand_index,
    index_set,
    index_size,
    subscript_count,
    subscript_list,
)
from .constructors import as_expression, ones, zeros
from .node import Expression, Shape


def reshape(x: Any, shape: int | Sequence[int]) -> Expression:
    """Reshape a tensor, in row-major (C) order as numpy.

    Args:
        x (Any): the tensor.
        shape (int | Sequence[int]): the new shape, with the same number of entries; an integer
            for a vector.

    Returns:
        Expression: the reshaped tensor.
    """
    x = as_expression(x)
    if isinstance(shape, numbers.Integral):
        shape = (shape,)
    shape = tuple(int(n) for n in shape)
    if int(np.prod(shape, dtype=int)) != x.size:
        raise ValueError(f"reshape cannot change the number of entries ({x.shape} -> {shape})")
    if x.kind == "reshape":
        # for nested reshapes, only the last one counts
        x = x.operands[0]
    if x.kind == "zeros":
        return zeros(shape)
    if x.kind == "ones":
        return ones(shape)
    if x.shape == shape:
        return x
    return Expression("reshape", shape, None, (x,))


def subsref(x: Any, subscripts: Sequence[Any]) -> Expression:
    """Subtensor with the entries of given subscripts along each dimension (no dimension dropped).

    Args:
        x (Any): the tensor.
        subscripts (Sequence[Any]): for each dimension, the 0-based subscripts to keep
            (repetitions allowed): a ``range``, an :class:`AffineBlock` of one subscript or a
            sequence of integers. The node stores a block when the subscripts are one
            (:func:`affine.index_set`), so equal subscripts give equal nodes.

    Returns:
        Expression: tensor of shape ``tuple(len(s) for s in subscripts)``.
    """
    x = as_expression(x)
    if len(subscripts) != x.ndim:
        raise ValueError(
            f"subsref: {len(subscripts)} subscripts for a tensor with {x.ndim} dimensions"
        )
    subs = tuple(index_set(sub, n, axis) for axis, (sub, n) in enumerate(zip(subscripts, x.shape)))
    whole = all(sub == AffineBlock.run(0, 1, n) for sub, n in zip(subs, x.shape))
    shape = tuple(index_size(sub) for sub in subs)
    if x.kind == "zeros":
        return zeros(shape)
    if x.kind == "ones":
        return ones(shape)
    if whole:
        return x
    return Expression("subsref", shape, subs, (x,))


def getitem(x: Expression, index: Any) -> Expression:
    """``x[index]`` with numpy-like basic indexing.

    Each dimension takes an integer (the dimension is dropped), a slice, a sequence of integers or a
    boolean mask (the dimension is kept). Missing trailing indices select whole dimensions.

    Args:
        x (Expression): the tensor.
        index (Any): the index.

    Returns:
        Expression: the subtensor.
    """
    if not isinstance(index, tuple):
        index = (index,)
    if any(item is Ellipsis for item in index):
        position = index.index(Ellipsis)
        fill = x.ndim - (len(index) - 1)
        index = index[:position] + (slice(None),) * fill + index[position + 1 :]
    if len(index) > x.ndim:
        raise IndexError(f"too many indices ({len(index)}) for a tensor with {x.ndim} dimensions")
    index = index + (slice(None),) * (x.ndim - len(index))
    subscripts = []
    shape = []
    for item, n in zip(index, x.shape):
        if isinstance(item, (numbers.Integral, np.integer)):
            i = int(item)
            if i < 0:
                i += n
            subscripts.append((i,))
        elif isinstance(item, slice):
            sub = range(*item.indices(n))
            subscripts.append(sub)
            shape.append(len(sub))
        else:
            array = np.asarray(item)
            if array.dtype == bool:
                if array.shape != (n,):
                    raise IndexError(f"boolean index of shape {array.shape} for dimension {n}")
                sub = tuple(int(i) for i in np.flatnonzero(array))
            else:
                if array.ndim != 1:
                    raise IndexError("integer index arrays must have one dimension")
                sub = tuple(int(i) + n if i < 0 else int(i) for i in array)
            subscripts.append(sub)
            shape.append(len(sub))
    result = subsref(x, subscripts)
    return reshape(result, shape)


def repmat(x: Any, repetitions: Sequence[int]) -> Expression:
    """Tile a tensor (MATLAB's ``repmat``, numpy's ``tile`` with one count per dimension).

    Args:
        x (Any): the tensor.
        repetitions (Sequence[int]): number of copies along each dimension.

    Returns:
        Expression: tensor of shape ``x.shape[i] * repetitions[i]``.
    """
    x = as_expression(x)
    repetitions = tuple(int(n) for n in repetitions)
    shape = x.shape
    if len(shape) == 1 and len(repetitions) == 2:
        # vectors are taken as columns, as in TensCalc
        shape = (shape[0], 1)
        x = reshape(x, shape)
    if len(shape) != len(repetitions):
        raise ValueError(f"repmat: {len(repetitions)} repetitions for a tensor with shape {shape}")
    new_shape = tuple(n * r for n, r in zip(shape, repetitions))
    if x.kind == "zeros":
        return zeros(new_shape)
    if x.kind == "ones":
        return ones(new_shape)
    # each axis: its subscripts 0, ..., n - 1, repeated r times
    subscripts = [AffineBlock((0,), ((1,), (0,)), (n, r)) for n, r in zip(shape, repetitions)]
    return subsref(x, subscripts)


def vec2tensor(x: Any, shape: Sequence[int], subscripts: Any, axis: int = 0) -> Expression:
    """Expand a dimension of a tensor into a sparse block (TensCalc's ``vec2tensor``).

    For a vector ``x`` of length ``n``, returns ``y`` of the given shape with
    ``y[tuple(subscripts[i])] = x[i]`` and zeros elsewhere. For a general tensor, dimension ``axis``
    of ``x`` (of length ``n``) is replaced by the dimensions of ``shape``.

    Args:
        x (Any): the tensor.
        shape (Sequence[int]): shape that replaces dimension ``axis``.
        subscripts (Any): the ``n`` distinct 0-based subscripts: an ``n x len(shape)`` array, an
            :class:`AffineBlock` of ``len(shape)`` subscripts, or a sequence of blocks (their
            entries one after the other). The node stores blocks when the array is one
            (:func:`affine.subscript_list`); blocks are not checked for overlaps.
        axis (int): the dimension of ``x`` to expand.

    Returns:
        Expression: the expanded tensor.
    """
    x = as_expression(x)
    shape = tuple(int(n) for n in shape)
    subs = subscript_list(subscripts, len(shape))
    if x.ndim < 1:
        raise ValueError("vec2tensor needs a tensor with at least one dimension")
    if not 0 <= axis < x.ndim:
        raise ValueError(f"vec2tensor: axis {axis} out of range for shape {x.shape}")
    count = subscript_count(subs)
    if count != x.shape[axis]:
        raise ValueError(f"vec2tensor: {count} subscripts for dimension of length {x.shape[axis]}")
    if subs and isinstance(subs[0], AffineBlock):
        for block in subs:
            low, high = block.bounds()  # type: ignore[union-attr]
            if np.any(low < 0) or np.any(high >= np.asarray(shape)):
                raise IndexError("vec2tensor: subscript out of range")
    else:
        array = np.asarray(subs, dtype=np.int64).reshape(-1, len(shape))
        if len(np.unique(array, axis=0)) != array.shape[0]:
            raise ValueError("vec2tensor: subscripts must be distinct")
        if np.any(array < 0) or np.any(array >= np.asarray(shape)):
            raise IndexError("vec2tensor: subscript out of range")
    new_shape = x.shape[:axis] + shape + x.shape[axis + 1 :]
    if x.kind == "zeros":
        return zeros(new_shape)
    return Expression("vec2tensor", new_shape, (axis, shape, subs), (x,))


def subsasgn(x: Any, index: Any, value: Any) -> Expression:
    """Tensor equal to ``x`` except for ``x[index] = value`` (expressions are immutable).

    Args:
        x (Any): the tensor.
        index (Any): a numpy-like index as in :func:`getitem` (integers keep their dimension
            here, so the selected block has ``x.ndim`` dimensions).
        value (Any): the new entries, with as many entries as the selected block (or a scalar).

    Returns:
        Expression: the new tensor.
    """
    x = as_expression(x)
    value = as_expression(value)
    if not isinstance(index, tuple):
        index = (index,)
    index = index + (slice(None),) * (x.ndim - len(index))
    subs: list[Any] = []
    for item, n in zip(index, x.shape):
        if isinstance(item, (numbers.Integral, np.integer)):
            subs.append(range(int(item) % n, int(item) % n + 1))
        elif isinstance(item, slice):
            subs.append(range(*item.indices(n)))
        else:
            array = np.asarray(item)
            subs.append(list(np.flatnonzero(array)) if array.dtype == bool else list(array % n))
    sets = [index_set(sub, n, axis) for axis, (sub, n) in enumerate(zip(subs, x.shape))]
    block_shape = tuple(index_size(s) for s in sets)
    block_size = int(np.prod(block_shape, dtype=int))
    if value.ndim == 0 and block_size != 1:
        value = _grow_scalar(value, block_shape)
    if value.size != block_size:
        raise ValueError(f"subsasgn: {value.size} values for a block of shape {block_shape}")
    if all(s == AffineBlock.run(0, 1, n) for s, n in zip(sets, x.shape)):
        return reshape(value, x.shape)
    flat_value = reshape(value, (block_size,))
    complements = [
        complement(s, n) if isinstance(s, AffineBlock) else None for s, n in zip(sets, x.shape)
    ]
    if all(c is not None for c in complements):
        # the assigned box, then the kept entries as boxes: for each axis a, the entries inside
        # the assigned subscripts along the axes before a and outside them along a
        assigned = AffineBlock.product(sets)  # type: ignore[arg-type]
        if x.kind == "zeros":
            return vec2tensor(flat_value, x.shape, (assigned,))
        blocks = [assigned]
        values = [flat_value]
        for axis, pieces in enumerate(complements):
            for piece in pieces:  # type: ignore[union-attr]
                box_sets = (
                    list(sets[:axis])
                    + [piece]
                    + [AffineBlock.run(0, 1, n) for n in x.shape[axis + 1 :]]
                )
                box = AffineBlock.product(box_sets)  # type: ignore[arg-type]
                if box.size == 0:
                    continue
                blocks.append(box)
                values.append(reshape(subsref(x, box_sets), (box.size,)))
        return vec2tensor(concatenate(values, axis=0), x.shape, tuple(blocks))
    # irregular subscripts: list the entries (cost growing with the tensor)
    lists = [expand_index(s) for s in sets]
    grids = np.meshgrid(*lists, indexing="ij")
    assigned = np.stack([g.ravel() for g in grids], axis=1)  # row-major order of the block
    all_subscripts = np.stack(
        [g.ravel() for g in np.meshgrid(*[np.arange(n) for n in x.shape], indexing="ij")], axis=1
    )
    assigned_linear = set(np.atleast_1d(np.ravel_multi_index(assigned.T, x.shape)).tolist())
    kept = [k for k in range(x.size) if k not in assigned_linear]
    flat_x = reshape(x, (x.size,))
    kept_values = subsref(flat_x, [kept])
    values = concatenate([flat_value, kept_values], axis=0)
    subscripts = np.concatenate([assigned, all_subscripts[kept]], axis=0)
    return vec2tensor(values, x.shape, subscripts)


def concatenate(tensors: Sequence[Any], axis: int = 0) -> Expression:
    """Concatenate tensors along a dimension (TensCalc's ``cat``).

    Tensors with fewer dimensions are extended with trailing singleton dimensions; empty tensors are
    dropped.

    Args:
        tensors (Sequence[Any]): the tensors.
        axis (int): the dimension.

    Returns:
        Expression: the concatenation.
    """
    tensors = [as_expression(t) for t in tensors]
    tensors = [t for t in tensors if t.size > 0]
    if not tensors:
        return zeros((0,))
    ndim = max(axis + 1, max(t.ndim for t in tensors))
    extended = []
    for t in tensors:
        if t.ndim < ndim:
            t = reshape(t, t.shape + (1,) * (ndim - t.ndim))
        extended.append(t)
    if len(extended) == 1:
        return extended[0]
    shape = list(extended[0].shape)
    for t in extended[1:]:
        if t.shape[:axis] + t.shape[axis + 1 :] != tuple(shape[:axis] + shape[axis + 1 :]):
            raise ValueError(f"incompatible shapes for concatenation along dimension {axis}")
        shape[axis] += t.shape[axis]
    if all(t.kind == "zeros" for t in extended):
        return zeros(shape)
    if all(t.kind == "ones" for t in extended):
        return ones(shape)
    return Expression("cat", shape, axis, extended)


def tile(x: Any, repetitions: int | Sequence[int]) -> Expression:
    """Tile a tensor as numpy's ``tile``.

    Unlike :func:`repmat`, which takes a vector as a column, the shorter of ``x.shape`` and
    ``repetitions`` is extended with leading 1s, so ``tile`` of a 3-vector by ``(2, 1)`` is a 2-by-3
    matrix.

    Args:
        x (Any): the tensor.
        repetitions (int | Sequence[int]): number of copies along each dimension.

    Returns:
        Expression: the tiled tensor.
    """
    x = as_expression(x)
    if isinstance(repetitions, numbers.Integral):
        repetitions = (repetitions,)
    repetitions = (1,) * (x.ndim - len(repetitions)) + tuple(int(n) for n in repetitions)
    if x.ndim < len(repetitions):
        x = reshape(x, (1,) * (len(repetitions) - x.ndim) + x.shape)
    if x.ndim == 0:
        return x
    return repmat(x, repetitions)


def _same_ndim(tensors: list[Expression], function: str) -> None:
    if len({t.ndim for t in tensors}) > 1:
        shapes = ", ".join(str(t.shape) for t in tensors)
        raise ValueError(f"{function}: tensors with different numbers of dimensions ({shapes})")


def vstack(tensors: Sequence[Any]) -> Expression:
    """Stack tensors vertically, as numpy's ``vstack``.

    Scalars and vectors of length ``n`` are taken as 1-by-1 and 1-by-``n`` matrices first, so
    ``vstack`` of two 3-vectors is a 2-by-3 matrix. :func:`concatenate` with ``axis=0`` joins
    vectors into a longer vector instead (MATLAB's ``[x; y]``).

    Args:
        tensors (Sequence[Any]): the tensors, with the same number of dimensions once scalars and
            vectors are taken as matrices.

    Returns:
        Expression: the concatenation along dimension 0.
    """
    tensors = [as_expression(t) for t in tensors]
    tensors = [reshape(t, (1,) * (2 - t.ndim) + t.shape) if t.ndim < 2 else t for t in tensors]
    _same_ndim(tensors, "vstack")
    return concatenate(tensors, axis=0)


def hstack(tensors: Sequence[Any]) -> Expression:
    """Stack tensors horizontally, as numpy's ``hstack``.

    Scalars are taken as vectors of length 1; vectors are joined into a longer vector, and other
    tensors along dimension 1. :func:`concatenate` with ``axis=1`` makes the columns of a matrix
    from vectors instead (MATLAB's ``[x, y]``).

    Args:
        tensors (Sequence[Any]): the tensors, with the same number of dimensions once scalars are
            taken as vectors.

    Returns:
        Expression: the concatenation.
    """
    tensors = [as_expression(t) for t in tensors]
    tensors = [reshape(t, (1,)) if t.ndim == 0 else t for t in tensors]
    _same_ndim(tensors, "hstack")
    return concatenate(tensors, axis=0 if tensors and tensors[0].ndim == 1 else 1)


def _grow_scalar(x: Expression, shape: Shape) -> Expression:
    """Tensor of the given shape with every entry equal to the scalar ``x``.

    Args:
        x (Expression): a scalar.
        shape (Shape): the shape.

    Returns:
        Expression: the tensor.
    """
    if x.kind == "zeros":
        return zeros(shape)
    if x.kind == "ones":
        return ones(shape)
    x = reshape(x, (1,) * len(shape))
    return subsref(x, [AffineBlock.run(0, 0, n) for n in shape])


def diag(x: Any, k: int = 0) -> Expression:
    """Diagonal matrix from a vector (``k``-th diagonal), or main diagonal of a square matrix.

    Args:
        x (Any): vector or square matrix.
        k (int): diagonal of the result for a vector (0: main, > 0 above, < 0 below).

    Returns:
        Expression: the matrix or the vector.
    """
    from .tprod import tprod

    x = as_expression(x)
    if x.ndim == 1:
        n = x.shape[0]
        m = n + abs(k)
        diagonal = AffineBlock((max(-k, 0), max(k, 0)), ((1, 1),), (n,))
        return vec2tensor(x, (m, m), diagonal)
    if x.ndim == 2 and x.shape[0] == x.shape[1]:
        if k != 0:
            raise ValueError("diag of a matrix only extracts the main diagonal")
        return tprod(x, (1, 1))
    raise ValueError(f"diag is ambiguous for shape {x.shape}")


def transpose(x: Any, axes: Sequence[int] | None = None) -> Expression:
    """Transpose of a matrix, or permutation of dimensions as numpy's ``transpose``.

    Args:
        x (Any): the tensor.
        axes (Sequence[int] | None): ``axes[k]`` is the dimension of ``x`` that becomes
            dimension ``k``; default: transpose of a matrix (scalars and vectors are unchanged).

    Returns:
        Expression: the transpose.
    """
    from .tprod import tprod

    x = as_expression(x)
    if axes is not None:
        axes = tuple(int(a) for a in axes)
        if sorted(axes) != list(range(x.ndim)):
            raise ValueError(f"transpose: {axes} is not a permutation of the dimensions")
        labels = [0] * x.ndim
        for k, a in enumerate(axes):
            labels[a] = k + 1  # tprod labels: dimension a of x goes to position k
        return tprod(x, tuple(labels))
    if x.ndim < 2:
        return x
    if x.ndim > 2:
        raise ValueError("transpose of a tensor needs axes (use transpose(x, axes))")
    if x.kind == "ctranspose":
        return x.operands[0]
    if x.kind == "eye":
        return x
    if x.kind == "zeros":
        return zeros(x.shape[::-1])
    if x.kind == "ones":
        return ones(x.shape[::-1])
    return Expression("ctranspose", x.shape[::-1], None, (x,))
