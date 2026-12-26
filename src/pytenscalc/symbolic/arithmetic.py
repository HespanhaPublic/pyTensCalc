"""Sums, entry-by-entry and matrix products, divisions, powers, reductions and norms."""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from typing import Any

import numpy as np

from .constructors import as_expression, zeros
from .node import Expression, Shape
from .shaping import _grow_scalar, reshape
from .simplify import simplified


def _plus(terms: list[tuple[Expression, int]], shape: Shape) -> Expression:
    """Signed sum of tensors of the same shape.

    Args:
        terms (list[tuple[Expression, int]]): pairs (tensor, sign +1 or -1).
        shape (Shape): their shape.

    Returns:
        Expression: the sum.
    """
    return simplified("plus", shape, None, [term for term, _ in terms], [s for _, s in terms])


def _match_scalars(x: Expression, y: Expression) -> tuple[Expression, Expression]:
    """Grow a scalar operand to the shape of the other operand.

    Args:
        x (Expression): first operand.
        y (Expression): second operand.

    Returns:
        tuple[Expression, Expression]: the operands, with the same shape.
    """
    if x.ndim == 0 and y.ndim > 0:
        x = _grow_scalar(x, y.shape)
    elif y.ndim == 0 and x.ndim > 0:
        y = _grow_scalar(y, x.shape)
    if x.shape != y.shape:
        raise ValueError(f"operands of different shapes: {x.shape} and {y.shape}")
    return x, y


def plus(x: Any, y: Any) -> Expression:
    """``x + y`` for tensors of the same shape or a scalar and a tensor."""
    x, y = _match_scalars(as_expression(x), as_expression(y))
    return _plus([(x, 1), (y, 1)], x.shape)


def minus(x: Any, y: Any) -> Expression:
    """``x - y`` for tensors of the same shape or a scalar and a tensor."""
    x, y = _match_scalars(as_expression(x), as_expression(y))
    return _plus([(x, 1), (y, -1)], x.shape)


def times(x: Any, y: Any) -> Expression:
    """``x * y``: entry-by-entry product of tensors of the same shape, or scalar times tensor."""
    from .tprod import tprod

    x = as_expression(x)
    y = as_expression(y)
    if x.ndim == 0 or y.ndim == 0:
        return mtimes(x, y)
    if x.shape != y.shape:
        raise ValueError(f"times: operands of different shapes {x.shape} and {y.shape}")
    labels = tuple(range(1, x.ndim + 1))
    return tprod(x, labels, y, labels)


def mtimes(x: Any, y: Any) -> Expression:
    """``x @ y``: TensCalc's ``mtimes``.

    - matrix @ matrix and matrix @ vector: matrix products;
    - vector @ matrix: ``x' * A``; vector @ vector: inner product;
    - a scalar operand multiplies every entry of the other.

    Args:
        x (Any): first operand.
        y (Any): second operand.

    Returns:
        Expression: the product.
    """
    from .tprod import tprod

    x = as_expression(x)
    y = as_expression(y)
    nx, ny = x.ndim, y.ndim
    if nx == 2 and ny == 2:
        return tprod(x, (1, -1), y, (-1, 2))
    if nx == 2 and ny == 1:
        return tprod(x, (1, -1), y, (-1,))
    if nx == 1 and ny == 2 and x.shape[0] == y.shape[0]:
        return tprod(x, (-1,), y, (-1, 1))
    if nx == 1 and ny == 2 and y.shape[0] == 1:
        return tprod(reshape(x, (x.shape[0], 1)), (1, -1), y, (-1, 2))
    if nx == 1 and ny == 1:
        return tprod(x, (-1,), y, (-1,))
    if nx == 0:
        return tprod(x, (), y, tuple(range(1, ny + 1)))
    if ny == 0:
        return tprod(y, (), x, tuple(range(1, nx + 1)))
    raise ValueError(f"mtimes is ambiguous for shapes {x.shape} and {y.shape}")


def rdivide(x: Any, y: Any) -> Expression:
    """``x / y``: entry-by-entry division of tensors of the same shape, or with a scalar."""
    x = as_expression(x)
    y = as_expression(y)
    if x.shape != y.shape and x.ndim > 0 and y.ndim > 0:
        raise ValueError(f"rdivide: operands of different shapes {x.shape} and {y.shape}")
    shape = x.shape if x.ndim > 0 else y.shape
    return simplified("rdivide", shape, None, (x, y))


def _normalize_axes(axis: int | Sequence[int] | None, ndim: int) -> tuple[int, ...]:
    """Dimensions of a reduction, as numpy reads them: negative ones count from the end.

    Args:
        axis (int | Sequence[int] | None): the dimensions; ``None`` for all.
        ndim (int): number of dimensions of the tensor.

    Returns:
        tuple[int, ...]: the dimensions, each in ``range(ndim)``, in the order given.

    Raises:
        ValueError: if a dimension is out of range or repeated.
    """
    if axis is None:
        return tuple(range(ndim))
    given = (axis,) if isinstance(axis, (int, np.integer)) else tuple(axis)
    axes = []
    for a in given:
        a = int(a)
        if not -ndim <= a < ndim:
            raise ValueError(f"axis {a} is out of range for a tensor with {ndim} dimensions")
        axes.append(a % ndim)
    if len(set(axes)) != len(axes):
        raise ValueError(f"repeated axis in {given}")
    return tuple(axes)


def tensor_sum(x: Any, axis: int | Sequence[int] | None = None) -> Expression:
    """Sum of the entries along some dimensions.

    Args:
        x (Any): the tensor.
        axis (int | Sequence[int] | None): dimensions to sum over; ``None`` sums all entries.

    Returns:
        Expression: tensor without the summed dimensions.
    """
    from .tprod import tprod

    x = as_expression(x)
    axes = _normalize_axes(axis, x.ndim)
    labels = [0] * x.ndim
    for k, a in enumerate(axes):
        labels[a] = -(k + 1)
    next_label = 1
    for i in range(x.ndim):
        if labels[i] == 0:
            labels[i] = next_label
            next_label += 1
    return tprod(x, tuple(labels))


def _reduce(x: Any, axis: int | Sequence[int] | None, kind: str) -> Expression:
    """Reduction (min, max, all, any) along some dimensions.

    Args:
        x (Any): the tensor.
        axis (int | Sequence[int] | None): dimensions to reduce; ``None`` for all.
        kind (str): the reduction.

    Returns:
        Expression: tensor without the reduced dimensions.
    """
    x = as_expression(x)
    axes = _normalize_axes(axis, x.ndim)
    shape = tuple(n for i, n in enumerate(x.shape) if i not in axes)
    return Expression(kind, shape, axes, (x,))


def tensor_min(x: Any, axis: int | Sequence[int] | None = None) -> Expression:
    """Smallest entries along some dimensions (all when ``axis`` is None); no gradient."""
    return _reduce(x, axis, "min")


def tensor_max(x: Any, axis: int | Sequence[int] | None = None) -> Expression:
    """Largest entries along some dimensions (all when ``axis`` is None); no gradient."""
    return _reduce(x, axis, "max")


def tensor_all(x: Any, axis: int | Sequence[int] | None = None) -> Expression:
    """1 when all entries along the dimensions are nonzero, else 0; no gradient."""
    return _reduce(x, axis, "all")


def tensor_any(x: Any, axis: int | Sequence[int] | None = None) -> Expression:
    """1 when some entry along the dimensions is nonzero, else 0; no gradient."""
    return _reduce(x, axis, "any")


def minimum(x: Any, y: Any) -> Expression:
    """Entry-by-entry minimum of two tensors (or a tensor and a scalar); no gradient."""
    x, y = _match_scalars(as_expression(x), as_expression(y))
    return Expression("min2", x.shape, None, (x, y))


def maximum(x: Any, y: Any) -> Expression:
    """Entry-by-entry maximum of two tensors (or a tensor and a scalar); no gradient."""
    x, y = _match_scalars(as_expression(x), as_expression(y))
    return Expression("max2", x.shape, None, (x, y))


def where(condition: Any, x: Any, y: Any = 0.0) -> Expression:
    """``x`` when a scalar condition is nonzero, else ``y`` (as ``numpy.where``).

    The one not chosen counts as 0 whatever its value, also when it is NaN or infinite, where
    ``condition * x + (1 - condition) * y`` would be NaN; it is still computed. The gradient is that
    of the one chosen: the condition is taken as constant.

    Args:
        condition (Any): a scalar.
        x (Any): a tensor.
        y (Any): a tensor of the same shape, or a scalar.

    Returns:
        Expression: the tensor chosen.

    Raises:
        ValueError: if the condition is not a scalar, or the shapes differ.
    """
    condition = as_expression(condition)
    if condition.shape != ():
        raise ValueError(f"the condition must be a scalar (not shape {condition.shape})")
    x, y = _match_scalars(as_expression(x), as_expression(y))
    chosen = [
        simplified("where", x.shape, nonzero, (condition, e))
        for nonzero, e in ((True, x), (False, y))
    ]
    return _plus([(e, 1) for e in chosen], x.shape)


def sum_squares(x: Any, weight: Any = None) -> Expression:
    """Sum of the squares of all entries, or the quadratic form ``x' S x``.

    Args:
        x (Any): the tensor (a vector when ``weight`` is given).
        weight (Any): optional square matrix ``S``.

    Returns:
        Expression: a scalar.
    """
    from .tprod import tprod

    x = as_expression(x)
    if weight is None:
        return simplified("sum_squares", (), None, (x,))
    weight = as_expression(weight)
    if x.ndim != 1 or weight.shape != (x.shape[0], x.shape[0]):
        raise ValueError(
            f"sum_squares(x, S) needs a vector and a square matrix: {x.shape}, {weight.shape}"
        )
    return tprod(x, (-1,), tprod(weight, (1, -1), x, (-1,)), (-1,))


def quad_over_lin(x: Any, t: Any, axis: int | Sequence[int] | None = None) -> Expression:
    """Sum of the squares of ``x``, divided by ``t`` (CVXPY's ``quad_over_lin``).

    It is convex where ``t > 0``. ``quad_over_lin(x, t) <= t`` is a smooth way to write
    ``norm(x) <= t``, also where ``x`` is 0. Unlike CVXPY's, it does not add the constraint
    ``t >= 0``: include it in the problem, which is not convex without it.

    Args:
        x (Any): the tensor.
        t (Any): a scalar, or a tensor with the shape of the sum.
        axis (int | Sequence[int] | None): dimensions of ``x`` to sum over; ``None`` for all.

    Returns:
        Expression: a tensor without the summed dimensions.

    Raises:
        ValueError: if the shape of ``t`` is neither that of the sum nor that of a scalar.
    """
    x, t = as_expression(x), as_expression(t)
    squares = sum_squares(x) if axis is None else tensor_sum(power(x, 2), axis)
    if t.shape not in ((), squares.shape):
        raise ValueError(
            f"quad_over_lin: t must be a scalar or have the shape {squares.shape} of the sum"
            f" (not {t.shape})"
        )
    return rdivide(squares, t)


def norm1(x: Any) -> Expression:
    """Sum of the absolute values of all entries (not differentiable at 0)."""
    from .componentwise import componentwise

    x = as_expression(x)
    if x.kind == "zeros":
        return zeros(())
    return tensor_sum(componentwise(x, "abs"))


def norminf(x: Any) -> Expression:
    """Largest absolute value of the entries (no gradient)."""
    x = as_expression(x)
    return simplified("norminf", (), None, (x,))


def norm(x: Any, order: Any = 2) -> Expression:
    """Vector norms (1, 2, inf, p), matrix 1- and inf-norms, Frobenius norm (``"fro"``).

    Args:
        x (Any): the tensor.
        order (Any): 1, 2, ``np.inf``, ``"fro"`` or a number ``p``.

    Returns:
        Expression: a scalar.
    """
    from .componentwise import componentwise

    x = as_expression(x)
    if x.kind == "zeros":
        return zeros(())
    if order == "fro":
        return componentwise(sum_squares(x), "sqrt")
    if x.ndim == 0:
        return componentwise(x, "abs")
    if order == 2:
        if x.ndim != 1:
            raise ValueError("2-norm only for vectors")
        return componentwise(sum_squares(x), "sqrt")
    if order == 1:
        if x.ndim == 1:
            return tensor_sum(componentwise(x, "abs"))
        if x.ndim == 2:
            return tensor_max(tensor_sum(componentwise(x, "abs"), 0))
        raise ValueError("1-norm only for vectors and matrices")
    if order == np.inf:
        if x.ndim == 1:
            return tensor_max(componentwise(x, "abs"))
        if x.ndim == 2:
            return tensor_max(tensor_sum(componentwise(x, "abs"), 1))
        raise ValueError("inf-norm only for vectors and matrices")
    if isinstance(order, numbers.Real) and x.ndim == 1:
        powered = componentwise(componentwise(x, "abs"), "power", float(order))
        return componentwise(tensor_sum(powered), "power", 1 / float(order))
    raise ValueError(f"unsupported norm order {order!r} for shape {x.shape}")


def power(x: Any, exponent: Any) -> Expression:
    """``x ** p``: entry-by-entry power with a constant scalar exponent."""
    from .componentwise import componentwise

    if isinstance(exponent, Expression) or np.ndim(exponent) != 0:
        raise TypeError("power only supports constant scalar exponents")
    exponent = float(exponent)
    x = as_expression(x)
    if exponent == 1:
        return x
    if exponent == 2:
        return componentwise(x, "square")
    if exponent == 3:
        return componentwise(x, "cube")
    if exponent == 0.5:
        return componentwise(x, "sqrt")
    return componentwise(x, "power", exponent)


def largest_step(x: Any, dx: Any) -> Expression:
    """Largest step ``max {alpha > 0 : x + alpha dx >= 0}`` for ``x >= 0`` (interior point step)."""
    x = as_expression(x)
    dx = as_expression(dx)
    if x.shape != dx.shape:
        raise ValueError(f"largest_step: operands of different shapes {x.shape} and {dx.shape}")
    return Expression("largest_step", (), None, (x, dx))


def as_dense(x: Any) -> Expression:
    """Mark a tensor to be stored as a full (not sparse) array; same values."""
    x = as_expression(x)
    return simplified("as_dense", x.shape, None, (x,))
