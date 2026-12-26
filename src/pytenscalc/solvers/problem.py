"""Constraints, dual variables and packing of variables (port of ``parseConstraints.m``,
``packVariables.m`` and ``packExpressions``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..symbolic.arithmetic import maximum
from ..symbolic.constructors import as_expression, variable, zeros
from ..symbolic.node import Expression, ExpressionKey
from ..symbolic.shaping import concatenate, reshape
from ..symbolic.substitute import substitute

# smallest starting value of a slack (as Ipopt's bound_push)
SLACK_START = 1e-2


@dataclass
class ParsedConstraints:
    """Constraints split by type, with their dual variables.

    Attributes:
        equalities (list[Expression]): expressions that must be zero (``Gcells``).
        inequalities (list[Expression]): expressions that must be nonnegative (``Fcells``).
        nu_placeholders (list[Expression]): variables ``nu1_``, ``nu2_``, ... that output
            expressions may use for the duals of the equalities.
        lambda_placeholders (list[Expression]): variables ``lambda1_``, ``lambda2_``, ... for the
            duals of the inequalities.
        matrix_inequalities (list[Expression]): symmetric matrices that must be positive definite
            (``matrix_ge``, ``matrix_le``; not in TensCalc's solvers).
    """

    equalities: list[Expression]
    inequalities: list[Expression]
    nu_placeholders: list[Expression]
    lambda_placeholders: list[Expression]
    matrix_inequalities: list[Expression]


def parse_constraints(constraints: Sequence[Expression], prefix: str = "") -> ParsedConstraints:
    """Split constraints into equalities and inequalities (``parseConstraints.m``).

    ``x == y`` becomes the equality ``x - y = 0`` and ``x >= y`` (or ``y <= x``) the inequality
    ``x - y >= 0``. ``matrix_ge(x, y)`` (or ``matrix_le(y, x)``) becomes the matrix inequality
    ``x - y`` positive definite.

    Args:
        constraints (Sequence[Expression]): constraints built with ``==``, ``>=``, ``<=``,
            ``matrix_ge`` or ``matrix_le``.
        prefix (str): prefix of the names of the placeholders (``P1`` gives ``P1nu1_``).

    Returns:
        ParsedConstraints: the constraints and the placeholders of their duals.
    """
    parsed = ParsedConstraints([], [], [], [], [])
    for k, constraint in enumerate(constraints):
        if not isinstance(constraint, Expression):
            raise TypeError(f"constraint {k} is not an expression: {constraint!r}")
        if constraint.kind == "iszero":
            expression = constraint.operands[0]
            parsed.equalities.append(expression)
            name = f"{prefix}nu{len(parsed.nu_placeholders) + 1}_"
            parsed.nu_placeholders.append(variable(name, expression.shape))
        elif constraint.kind == "ispositive":
            expression = constraint.operands[0]
            parsed.inequalities.append(expression)
            name = f"{prefix}lambda{len(parsed.lambda_placeholders) + 1}_"
            parsed.lambda_placeholders.append(variable(name, expression.shape))
        elif constraint.kind == "ispositivedefinite":
            expression = constraint.operands[0]
            if expression.ndim != 2 or expression.shape[0] != expression.shape[1]:
                raise ValueError(
                    f"constraint {k}: a matrix inequality needs a square matrix, not shape "
                    f"{expression.shape}"
                )
            parsed.matrix_inequalities.append(expression)
        else:
            raise NotImplementedError(f"constraint of type {constraint.kind} is not implemented")
    return parsed


def add_slacks(parsed: ParsedConstraints) -> tuple[list[Expression], list[Expression]]:
    """Move the inequalities onto new variables, in place: ``F >= 0`` becomes ``s >= 0`` and, after
    the other equalities, ``F - s == 0`` (option ``slack_inequalities``). The placeholders of the
    duals stay as they are: ``lambda1_`` is still the dual of the first inequality.

    Args:
        parsed (ParsedConstraints): the constraints.

    Returns:
        tuple[list[Expression], list[Expression]]: the slacks ``slack1_``, ``slack2_``, ... (one
        for each inequality, with its shape) and their starting values, ``max(F, SLACK_START)``.
    """
    inequalities = parsed.inequalities
    slacks = [variable(f"slack{k}_", F.shape) for k, F in enumerate(inequalities, start=1)]
    parsed.equalities = parsed.equalities + [F - s for F, s in zip(inequalities, slacks)]
    parsed.inequalities = list(slacks)
    return slacks, [maximum(F, SLACK_START) for F in inequalities]


def pack_expressions(expressions: Sequence[Expression]) -> Expression:
    """Stack expressions, each flattened in row-major order, into one vector (``packExpressions``).

    Args:
        expressions (Sequence[Expression]): the expressions.

    Returns:
        Expression: vector with the sum of their sizes (a vector of size 0 when there are none).
    """
    pieces = [reshape(as_expression(e), (as_expression(e).size,)) for e in expressions]
    if not pieces:
        return zeros(0)
    if len(pieces) == 1:
        return pieces[0]
    return concatenate(pieces, axis=0)


def unpack(vector: Expression, shapes: Sequence[Expression]) -> list[Expression]:
    """Pieces of a packed vector, reshaped as the given expressions (inverse of
    :func:`pack_expressions`).

    Args:
        vector (Expression): the packed vector.
        shapes (Sequence[Expression]): expressions with the shapes of the pieces, in order.

    Returns:
        list[Expression]: one expression per piece.
    """
    pieces = []
    start = 0
    for expression in shapes:
        piece = vector[start : start + expression.size]
        pieces.append(reshape(piece, expression.shape))
        start += expression.size
    if start != vector.size:
        raise ValueError(f"the pieces have {start} entries, the vector {vector.size}")
    return pieces


def pack_variables(variables: Sequence[Expression], name: str, expressions: list) -> Expression:
    """Replace variables by pieces of a single vector variable (``packVariables.m``).

    Args:
        variables (Sequence[Expression]): the variables, stacked in this order.
        name (str): name of the vector variable.
        expressions (list): expressions (or lists or dicts of them) where the variables are
            replaced, in place.

    Returns:
        Expression: the vector variable.
    """
    for k, var in enumerate(variables):
        if var.kind != "variable":
            raise TypeError(f"can only pack variables (not {var.kind})")
        if any(var.name == other.name for other in variables[:k]):
            raise ValueError(f"variable {var.name} appears twice")
    size = sum(var.size for var in variables)
    vector = variable(name, size)
    pieces = []
    start = 0
    for var in variables:
        pieces.append(reshape(vector[start : start + var.size], var.shape))
        start += var.size
    for k, expression in enumerate(expressions):
        for var, piece in zip(variables, pieces):
            expression = substitute(expression, var, piece)
        expressions[k] = expression
    return vector


def variables_in(expressions: Sequence[Expression]) -> dict[str, Expression]:
    """The variables that the expressions depend on.

    Args:
        expressions (Sequence[Expression]): the expressions.

    Returns:
        dict[str, Expression]: the variables, by name.
    """
    found: dict[str, Expression] = {}
    seen: set[ExpressionKey] = set()
    stack = list(expressions)
    while stack:
        node = stack.pop()
        if node.key in seen:
            continue
        seen.add(node.key)
        if node.kind == "variable":
            found[node.name] = node
        stack.extend(node.operands)
    return found
