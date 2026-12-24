"""Replace variables by expressions (port of ``Tcalculus.substitute``)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .constructors import as_expression
from .node import Expression, ExpressionKey
from .shaping import reshape, subsref


def substitute(expression: Any, variable: Expression | Sequence[Expression], value: Any) -> Any:
    """Replace every occurrence of a variable by an expression of the same shape.

    Args:
        expression (Any): an Expression, or a list, tuple or dict of them (numbers are returned
            unchanged).
        variable (Expression | Sequence[Expression]): the variable; or a sequence of variables,
            in which case ``value`` is a vector cut into pieces, one per variable, in order, all
            replaced at once (as :func:`substitute_all`).
        value (Any): the new expression.

    Returns:
        Any: the expression(s) after the substitution.
    """
    value = as_expression(value)
    if isinstance(variable, Expression):
        return substitute_all(expression, [(variable, value)])
    if value.ndim != 1:
        raise ValueError("substituting several variables needs a vector value")
    replacements = []
    start = 0
    for var in variable:
        piece = subsref(value, [range(start, start + var.size)])
        replacements.append((var, reshape(piece, var.shape)))
        start += var.size
    if start != value.size:
        raise ValueError(f"the variables have {start} entries, the value {value.size}")
    return substitute_all(expression, replacements)


def substitute_all(expression: Any, replacements: Sequence[tuple[Expression, Any]]) -> Any:
    """Replace several variables at once, each by an expression of the same shape.

    The replacements are simultaneous: a variable that occurs in a new expression is not replaced
    in it. ``substitute(substitute(f, u, g), d, h)`` would also replace ``d`` inside ``g``.

    Args:
        expression (Any): an Expression, or a list, tuple or dict of them (numbers are returned
            unchanged).
        replacements (Sequence[tuple[Expression, Any]]): the pairs (variable, new expression).

    Returns:
        Any: the expression(s) after the substitution.
    """
    if isinstance(expression, Mapping):
        return {k: substitute_all(v, replacements) for k, v in expression.items()}
    if isinstance(expression, (list, tuple)):
        return type(expression)(substitute_all(v, replacements) for v in expression)
    if not isinstance(expression, Expression):
        return expression
    values: dict[ExpressionKey, Expression] = {}
    for variable, value in replacements:
        value = as_expression(value)
        if variable.kind != "variable":
            raise TypeError(f"can only substitute variables (not {variable.kind})")
        if variable.shape != value.shape:
            raise ValueError(
                f"variable shape {variable.shape} differs from value shape {value.shape}"
            )
        if variable.key in values:
            raise ValueError(f"variable {variable} is replaced twice")
        values[variable.key] = value
    cache_key = tuple((key, value.key) for key, value in values.items())
    return _substitute(expression, values, cache_key, {})


def _substitute(
    expression: Expression,
    values: dict[ExpressionKey, Expression],
    cache_key: tuple,
    memo: dict[ExpressionKey, Expression],
) -> Expression:
    cached = expression._substitute_cache.get(cache_key)
    if cached is not None:
        return cached
    cached = memo.get(expression.key)
    if cached is not None:
        return cached
    if expression.kind == "variable":
        result = values.get(expression.key, expression)
    else:
        operands = tuple(_substitute(op, values, cache_key, memo) for op in expression.operands)
        if all(new is old for new, old in zip(operands, expression.operands)):
            result = expression
        else:
            result = _rebuild(expression, operands)
    expression._substitute_cache[cache_key] = result
    memo[expression.key] = result
    return result


def _rebuild(expression: Expression, operands: tuple[Expression, ...]) -> Expression:
    """Same operation as ``expression`` with new operands.

    tprod and plus are rebuilt through their constructors, so their simplifications apply to the
    new operands (e.g. a variable replaced by zeros).

    Args:
        expression (Expression): the original node.
        operands (tuple[Expression, ...]): the new operands.

    Returns:
        Expression: the new node.
    """
    from .arithmetic import _plus
    from .tprod import _simplify

    if expression.kind == "tprod":
        return _simplify(
            list(operands),
            [list(labels) for labels in expression.op_parameters],
            list(expression.shape),
            list(expression.parameters),
        )
    if expression.kind == "plus":
        return _plus(list(zip(operands, expression.op_parameters)), expression.shape)
    rebuilt = Expression(
        expression.kind,
        expression.shape,
        expression.parameters,
        operands,
        expression.op_parameters,
    )
    rebuilt.argument_nonneg = expression.argument_nonneg
    return rebuilt
