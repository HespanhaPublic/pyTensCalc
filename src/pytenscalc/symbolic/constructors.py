"""Constructors of leaf expressions: variables, constants, zeros, ones, identity tensors."""

from __future__ import annotations

import numbers
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

from .node import Expression, _as_shape, is_sparse


def variable(name: str, *shape: Any) -> Expression:
    """Symbolic variable (TensCalc's ``Tvariable``).

    Two variables with the same name and shape are the same variable. A structured matrix
    (symmetric, diagonal, Toeplitz, ...) is built from a variable of its free entries by
    :func:`~pytenscalc.symbolic.structured.structured` and its wrappers.

    Args:
        name (str): a valid Python identifier.
        *shape (Any): its shape, as ``variable("x", 3, 4)`` or ``variable("x", (3, 4))``; none
            for a scalar.

    Returns:
        Expression: the variable.

    Raises:
        ValueError: if the name is not an identifier.
    """
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError(f"variable name must be a valid identifier (not {name!r})")
    return Expression("variable", _as_shape(shape), name)


def zeros(*shape: Any) -> Expression:
    """Tensor of zeros (TensCalc's ``Tzeros``).

    Args:
        *shape (Any): its shape.

    Returns:
        Expression: the tensor.
    """
    return Expression("zeros", _as_shape(shape))


def ones(*shape: Any) -> Expression:
    """Tensor of ones (TensCalc's ``Tones``).

    Args:
        *shape (Any): its shape.

    Returns:
        Expression: the tensor.
    """
    return Expression("ones", _as_shape(shape))


def eye(*shape: Any) -> Expression:
    """Identity tensor (TensCalc's ``Teye``).

    For a shape ``(n1, ..., nk, n1, ..., nk)``, the entry ``(i1, ..., ik, j1, ..., jk)`` is 1 when
    ``i == j`` and 0 otherwise. ``eye(n)`` is the ``n x n`` identity matrix.

    Args:
        *shape (Any): its shape: ``n`` for an ``n x n`` matrix, or a shape with an even number of
            dimensions whose two halves are equal.

    Returns:
        Expression: the tensor.
    """
    shape_ = _as_shape(shape)
    if len(shape_) == 1:
        shape_ = (shape_[0], shape_[0])
    if len(shape_) % 2:
        raise ValueError(f"eye needs an even number of dimensions (not {shape_})")
    half = len(shape_) // 2
    if shape_[:half] != shape_[half:]:
        raise ValueError(f"the two halves of the shape of eye must be equal (not {shape_})")
    if not shape_:
        return ones(())
    return Expression("eye", shape_)


class ConstantZerosWarning(UserWarning):
    """A constant tensor has some entries equal to 0 (see :func:`constant`)."""


def _warn_zeros(shape: tuple[int, ...], zeros: int, stacklevel: int = 3) -> None:
    """Warn that a constant of ``shape`` has ``zeros`` entries equal to 0, at the caller's
    ``stacklevel``."""
    size = int(np.prod(shape, dtype=int))
    warnings.warn(
        f"constant of shape {shape} has {zeros} of its {size} entries equal to 0: the block "
        "code generation treats a constant as dense, so its zeros are not structural and the "
        "pivoting of ldl and lu does not see them; pass it as a parameter if that matters",
        ConstantZerosWarning,
        stacklevel=stacklevel,
    )


def constant(value: Any, shape: Sequence[int] | None = None) -> Expression:
    """Constant tensor (TensCalc's ``Tconstant``).

    Constants with all entries 0 or 1, and identity matrices, become :func:`zeros`, :func:`ones` and
    :func:`eye`, which simplify further operations. Other constants with some entries equal to 0
    give a :class:`ConstantZerosWarning`: the block code generation treats a constant as one dense
    block, so its zeros are values, not structural zeros, and the factorizations' pivoting does not
    see them. As in TensCalc, a constant keeps the storage it
    is given: a 2-D SciPy sparse matrix or array stays sparse (its value is a canonical
    ``scipy.sparse.csr_array``), which the ``python-scipy`` backend keeps sparse; other backends
    see its dense value (:func:`constant_array`).

    Args:
        value (Any): numeric value (number, array-like, or SciPy sparse matrix or array).
        shape (Sequence[int] | None): shape of the tensor; default: that of ``value``. A sparse
            value given another shape becomes dense.

    Returns:
        Expression: the constant.
    """
    if is_sparse(value):
        if value.ndim == 2 and (shape is None or tuple(int(n) for n in shape) == value.shape):
            return _sparse_constant(value)
        value = value.toarray()
    array = np.asarray(value, dtype=float)
    if shape is not None:
        shape = tuple(int(n) for n in shape)
        if array.size != int(np.prod(shape, dtype=int)):
            raise ValueError(f"constant: value with shape {array.shape} does not fit shape {shape}")
        array = array.reshape(shape)
    if not np.any(array):
        return zeros(array.shape)
    if np.all(array == 1):
        return ones(array.shape)
    if (
        array.ndim == 2
        and array.shape[0] == array.shape[1]
        and np.array_equal(array, np.eye(array.shape[0]))
    ):
        return eye(array.shape)
    zero_count = int(np.sum(array == 0))
    if zero_count:
        _warn_zeros(array.shape, zero_count)
    array = array.copy()
    array.flags.writeable = False
    return Expression("constant", array.shape, array)


def _sparse_constant(value: Any) -> Expression:
    """Constant with a 2-D sparse value, kept as a canonical, read-only ``csr_array``."""
    import scipy.sparse as sp

    matrix = sp.csr_array(value, dtype=float, copy=True)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    shape = matrix.shape
    if matrix.nnz == 0:
        return zeros(shape)
    if matrix.nnz == shape[0] * shape[1] and np.all(matrix.data == 1):
        return ones(shape)
    if (
        shape[0] == shape[1]
        and matrix.nnz == shape[0]
        and np.all(matrix.data == 1)
        and np.all(matrix.diagonal() == 1)
    ):
        return eye(shape)
    if matrix.nnz < shape[0] * shape[1]:
        _warn_zeros(shape, shape[0] * shape[1] - matrix.nnz, stacklevel=4)
    matrix.indices = matrix.indices.astype(np.int64)
    matrix.indptr = matrix.indptr.astype(np.int64)
    for array in (matrix.data, matrix.indices, matrix.indptr):
        array.flags.writeable = False
    return Expression("constant", shape, matrix)


def constant_array(expression: Expression) -> np.ndarray:
    """Dense value of a constant node, whatever its storage.

    Args:
        expression (Expression): a node of kind ``constant``.

    Returns:
        np.ndarray: a new array; shape: expression.shape.
    """
    value = expression.parameters
    if is_sparse(value):
        return value.toarray()
    return np.array(value)


def as_expression(value: Any) -> Expression:
    """Convert a number or array into a constant expression (TensCalc's ``toCalculus``).

    Args:
        value (Any): an Expression, a number or an array-like.

    Returns:
        Expression: the expression.
    """
    if isinstance(value, Expression):
        return value
    if isinstance(value, (numbers.Number, np.ndarray, list, tuple)):
        return constant(value)
    raise TypeError(f"cannot convert {type(value).__name__} into an Expression")
