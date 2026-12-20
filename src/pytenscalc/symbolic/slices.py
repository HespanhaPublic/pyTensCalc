"""Slices sunk below entry-by-entry functions: ``f(x[s1])`` and ``f(x[s2])`` become slices of one
``f(x[s1 | s2])``, so that the entries the slices share are computed once, by every backend.

XLA has a pass of this kind (believed to be ``SliceSinker``). The rewrite applies to the
expressions of a computation just before code generation
(:meth:`~pytenscalc.codegen.core.csparse.CSparse.graph`), after the derivatives, so it does not
change them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .affine import expand_index
from .node import Expression, ExpressionKey
from .shaping import reshape, subsref
from .substitute import _rebuild


def _topological(roots: Sequence[Expression]) -> list[Expression]:
    """The unique nodes of the roots, operands first."""
    order: list[Expression] = []
    seen: set[ExpressionKey] = set()
    for root in roots:
        stack: list[tuple[Expression, bool]] = [(root, False)]
        while stack:
            node, expanded = stack.pop()
            if node.key in seen:
                continue
            if expanded:
                seen.add(node.key)
                order.append(node)
            else:
                stack.append((node, True))
                stack.extend((op, False) for op in reversed(node.operands) if op.key not in seen)
    return order


def _function_key(node: Expression) -> Any:
    """The function of a ``componentwise`` node and its parameters, comparable (None when they
    cannot be compared, which leaves the node alone)."""
    try:
        hash(node.parameters)
    except TypeError:
        return None
    return node.parameters


def _slice(node: Expression) -> Expression | None:
    """The slice ``x[s]`` (a ``subsref``) that a componentwise node reads, directly or through a
    reshape (``x[2, 1:]`` drops a dimension), or None."""
    operand = node.operands[0]
    if operand.kind == "reshape":
        operand = operand.operands[0]
    return operand if operand.kind == "subsref" else None


def _reshaped(node: Expression, value: Expression) -> Expression:
    """``value`` (the slice of the merged function) in the shape of ``node``."""
    return value if value.shape == node.shape else reshape(value, node.shape)


class _Merge:
    """Componentwise nodes of one function of slices of one tensor that differ along one axis:
    they read ``source[union]`` along ``axis`` and the same subscripts along the other axes."""

    source: Expression
    function: Expression  # one of the nodes: its kind, parameters and shape type
    axis: int
    union: list[int]
    subscripts: tuple[Any, ...]  # the subscripts of the members along the other axes

    def __init__(
        self, function: Expression, source: Expression, axis: int, union: list[int]
    ) -> None:
        self.function = function
        self.source = source
        self.axis = axis
        self.union = union
        self.subscripts = _slice(function).parameters

    def relative(self, node: Expression) -> tuple[Any, ...]:
        """The subscripts of a member in the merged node."""
        position = {k: p for p, k in enumerate(self.union)}
        piece = _slice(node)
        return tuple(
            [position[int(k)] for k in expand_index(sub)] if i == self.axis else range(n)
            for i, (sub, n) in enumerate(zip(piece.parameters, piece.shape))
        )

    def build(self, source: Expression) -> Expression:
        """The merged node, on the (possibly rewritten) source."""
        subscripts = tuple(
            self.union if i == self.axis else sub for i, sub in enumerate(self.subscripts)
        )
        operand = subsref(source, subscripts)
        return Expression("componentwise", operand.shape, self.function.parameters, (operand,), ())


def _plan(nodes: list[Expression]) -> tuple[dict[ExpressionKey, Any], int]:
    """For each componentwise node of a slice to rewrite, its merge, or the whole node ``f(x)``
    when that node exists; and the number of nodes rewritten."""
    wholes: dict[tuple[Any, ExpressionKey], Expression] = {}
    groups: dict[tuple[Any, ExpressionKey], list[Expression]] = {}
    for node in nodes:
        if node.kind != "componentwise":
            continue
        function = _function_key(node)
        if function is None:
            continue
        piece = _slice(node)
        if piece is not None:
            groups.setdefault((function, piece.operands[0].key), []).append(node)
        else:
            wholes[(function, node.operands[0].key)] = node
    plan: dict[ExpressionKey, Any] = {}
    for key, members in groups.items():
        whole = wholes.get(key)
        if whole is not None:
            # f(x) is computed anyway: f(x[s]) is a slice of it
            for node in members:
                plan[node.key] = whole
            continue
        remaining = list(members)
        ndim = _slice(members[0]).ndim
        for axis in range(ndim):
            buckets: dict[tuple[Any, ...], list[Expression]] = {}
            for node in remaining:
                subscripts = _slice(node).parameters
                buckets.setdefault(subscripts[:axis] + subscripts[axis + 1 :], []).append(node)
            for bucket in buckets.values():
                read = [expand_index(_slice(n).parameters[axis]) for n in bucket]
                union = sorted({int(k) for entries in read for k in entries})
                if len(union) >= sum(len(entries) for entries in read):
                    continue  # no entry shared: nothing to save
                merge = _Merge(bucket[0], _slice(bucket[0]).operands[0], axis, union)
                for node in bucket:
                    plan[node.key] = merge
                remaining = [n for n in remaining if n.key not in plan]
    return plan, len(plan)


def sink_slices(roots: Sequence[Expression]) -> tuple[list[Expression], int]:
    """Rewrite entry-by-entry functions of overlapping slices of one tensor as slices of one
    function.

    Two cases, for one function (with the same parameters) of slices of one tensor ``x``:

    - when ``f(x)`` itself is in the computation, ``f(x[s])`` becomes ``f(x)[s]``;
    - slices that read the same subscripts along every axis but one, and share entries along it,
      become slices of ``f(x[u])``, ``u`` the union of their subscripts along that axis: no entry
      that no slice reads is computed. One slice that repeats subscripts (a gather, as the matrix
      of :func:`~pytenscalc.symbolic.structured.symmetric`) shares entries with itself, and
      becomes a gather of ``f`` of its distinct entries.

    Slices that share no entry are left alone (merging them would save nothing).

    Args:
        roots (Sequence[Expression]): the expressions of the computation.

    Returns:
        tuple[list[Expression], int]: the rewritten expressions, in the same order, and the number
        of nodes rewritten.
    """
    nodes = _topological(roots)
    plan, count = _plan(nodes)
    if not plan:
        return list(roots), 0
    new: dict[ExpressionKey, Expression] = {}
    merged: dict[int, Expression] = {}
    for node in nodes:
        if node.key in new:
            continue  # a whole f(x), already rebuilt for one of its slices
        target = plan.get(node.key)
        if isinstance(target, Expression):
            # a slice of the whole f(x), rebuilt on its (possibly rewritten) operand
            whole = new.get(target.key)
            if whole is None:
                operand = target.operands[0]
                rewritten = new.get(operand.key, operand)
                whole = target if rewritten is operand else _rebuild(target, (rewritten,))
                new[target.key] = whole
            result = _reshaped(node, subsref(whole, _slice(node).parameters))
        elif target is not None:
            built = merged.get(id(target))
            if built is None:
                built = target.build(new.get(target.source.key, target.source))
                merged[id(target)] = built
            result = _reshaped(node, subsref(built, target.relative(node)))
        else:
            operands = tuple(new.get(op.key, op) for op in node.operands)
            if all(a is b for a, b in zip(operands, node.operands)):
                continue
            result = _rebuild(node, operands)
        new[node.key] = result
    return [new.get(root.key, root) for root in roots], count
