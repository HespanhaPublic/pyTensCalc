"""CVXPY and CasADi names for pytenscalc operations, to help port models written with them.

Each returns the same expression as the pytenscalc operation it names (``same_as``), so the
derivatives and the generated code are those of that operation.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .arithmetic import maximum, minimum, norm2, sum_squares, tensor_sum
from .constructors import as_expression
from .node import Expression
from .shaping import concatenate, reshape


def quad_form(x: Any, weight: Any) -> Expression:
    """The quadratic form ``x' P x`` (CVXPY's ``quad_form``): :func:`norm2` with a weight.

    Args:
        x (Any): a vector.
        weight (Any): the square matrix ``P``.

    Returns:
        Expression: a scalar.
    """
    return norm2(x, weight)


def sumsqr(x: Any) -> Expression:
    """Sum of the squares of all entries (CasADi's ``sumsqr``): :func:`sum_squares`.

    Args:
        x (Any): the tensor.

    Returns:
        Expression: a scalar.
    """
    return sum_squares(x)


def dot(a: Any, b: Any) -> Expression:
    """Sum of the products of the entries of two tensors of the same shape (CasADi's ``dot``):
    ``tc.sum(a * b)``. For the matrix product use ``a @ b``.

    Args:
        a (Any): a tensor.
        b (Any): a tensor of the same shape.

    Returns:
        Expression: a scalar.
    """
    return tensor_sum(as_expression(a) * b)


def multiply(a: Any, b: Any) -> Expression:
    """Entry-wise product (CVXPY's ``multiply``): ``a * b``.

    Args:
        a (Any): a tensor.
        b (Any): a tensor of the same shape, or a scalar.

    Returns:
        Expression: the product.
    """
    return as_expression(a) * b


def square(x: Any) -> Expression:
    """Entry-wise square (CVXPY's ``square``): ``x * x``.

    Args:
        x (Any): the tensor.

    Returns:
        Expression: the squares, with the shape of ``x``.
    """
    x = as_expression(x)
    return x * x


def fmax(a: Any, b: Any) -> Expression:
    """Entry-wise maximum (CasADi's ``fmax``): :func:`maximum`.

    Args:
        a (Any): a tensor.
        b (Any): a tensor of the same shape, or a scalar.

    Returns:
        Expression: the maximum.
    """
    return maximum(a, b)


def fmin(a: Any, b: Any) -> Expression:
    """Entry-wise minimum (CasADi's ``fmin``): :func:`minimum`.

    Args:
        a (Any): a tensor.
        b (Any): a tensor of the same shape, or a scalar.

    Returns:
        Expression: the minimum.
    """
    return minimum(a, b)


def _at_least_vectors(tensors: Sequence[Any]) -> list[Expression]:
    """The tensors, with scalars taken as vectors of length 1 (CasADi's scalars are 1-by-1)."""
    tensors = [as_expression(t) for t in tensors]
    return [reshape(t, (1,)) if t.ndim == 0 else t for t in tensors]


def vertcat(*tensors: Any) -> Expression:
    """Stack vertically, as CasADi's ``vertcat``: vectors (CasADi's columns) and scalars into a
    longer vector, matrices along their rows: ``tc.concatenate(tensors, axis=0)``.

    Args:
        *tensors (Any): the tensors.

    Returns:
        Expression: the concatenation along dimension 0.
    """
    return concatenate(_at_least_vectors(tensors), axis=0)


def horzcat(*tensors: Any) -> Expression:
    """Stack horizontally, as CasADi's ``horzcat``: vectors (CasADi's columns) become the columns
    of a matrix, matrices are joined along their columns: ``tc.concatenate(tensors, axis=1)``.

    Args:
        *tensors (Any): the tensors.

    Returns:
        Expression: the concatenation along dimension 1.
    """
    return concatenate(_at_least_vectors(tensors), axis=1)
