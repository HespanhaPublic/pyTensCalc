"""Text representation of expressions (port of ``@Tcalculus/str.m``)."""

from __future__ import annotations

from .constructors import constant_array
from .node import Expression


def _shape_string(shape: tuple[int, ...]) -> str:
    return "[" + ",".join(str(n) for n in shape) + "]"


def to_string(expression: Expression, max_depth: int = 5) -> str:
    """One-line description of an expression, expanded up to a given depth.

    Args:
        expression (Expression): the expression.
        max_depth (int): operands deeper than this are shown as ``...``.

    Returns:
        str: the description.
    """
    kind = expression.kind
    shape = _shape_string(expression.shape)
    if kind == "variable":
        return f"{expression.name}{shape}" + (
            "" if expression.structure is None else f" (structure {expression.structure.shape})"
        )
    if kind in ("zeros", "ones", "eye"):
        return f"{kind}({shape})"
    if kind == "constant":
        if expression.size <= 4:
            return f"constant({constant_array(expression).tolist()})"
        return f"constant{shape}"
    if max_depth <= 0:
        return f"{kind}{shape}(...)"
    operands = [to_string(op, max_depth - 1) for op in expression.operands]
    if kind == "plus":
        text = ""
        for k, (operand, sign) in enumerate(zip(operands, expression.op_parameters)):
            text += ("-" if sign < 0 else ("+" if k else "")) + operand
        return f"({text})"
    if kind == "tprod":
        arguments = ",".join(
            f"{op},{list(labels)}" for op, labels in zip(operands, expression.op_parameters)
        )
        return f"tprod{shape}({arguments})"
    if kind == "componentwise":
        name, parameters = expression.parameters
        extra = "".join(f",{p:g}" for p in parameters)
        return f"{name}({operands[0]}{extra})"
    if kind == "rdivide":
        return f"({operands[0]}./{operands[1]})"
    return f"{kind}{shape}({','.join(operands)})"
