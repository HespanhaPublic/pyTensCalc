"""Rules that add alternative forms of the values of a computation to its e-graph
(:mod:`~pytenscalc.codegen.core.egraph`), and the rewrite that applies them before code
generation.

These are the rules of the e-graph. Those that simplify every expression as it is created are in
:mod:`pytenscalc.symbolic.simplify`, which compares the two.

:meth:`~pytenscalc.codegen.core.computation.Computation.graph` calls :func:`rewrite` on the expressions of
a computation, after the derivatives, so the rules do not change them. Each rule adds nodes, records
their equalities in the e-graph and returns the *changes* it proposes (sets of new nodes to choose
together); the extraction keeps a change when it lowers the count of operations of the whole graph.

The rules (:data:`RULES`), chosen by name with the option ``rewrite_rules`` of the solvers
(:attr:`~pytenscalc.codegen.core.computation.Computation.rewrite_rules`); all but
``as_products`` are on by default (:data:`DEFAULT_RULES`), since a rule that changes nothing alone may
pay together with others:

- ``sink_slices`` (:func:`sink_slices`): ``f(x[s]) = f(x)[s]`` for entry-by-entry functions, so
  that entries that slices of one tensor share are computed once (XLA has a pass of this kind,
  believed to be ``SliceSinker``);
- ``compose_slices`` (:func:`compose_slices`): ``x[s1][s2] = x[s1[s2]]``;
- ``slice_of_concatenation`` (:func:`slice_of_concatenation`): a slice of a concatenation that
  falls in one of its operands is a slice of that operand;
- ``slice_of_sum`` (:func:`slice_of_sum`): ``(a + b)[s] = a[s] + b[s]``;
- ``merge_products`` (:func:`merge_products`): a ``tprod`` of a ``tprod`` is one ``tprod`` of
  their operands;
- ``split_products`` (:func:`split_products`): the converse, a ``tprod`` of three or more
  operands as a ``tprod`` of a ``tprod`` of two of them (with ``merge_products``, other orders of
  association of a product: one round reorders three factors, longer products need more rounds);
- ``distribute_products`` (:func:`distribute_products`): ``tprod(a + b, x) = tprod(a, x) +
  tprod(b, x)``;
- ``factor_sums`` (:func:`factor_sums`): the converse, ``tprod(a, x) + tprod(b, x) = tprod(a + b,
  x)``;
- ``as_products`` (:func:`as_products`): the diagonal matrix of a vector and the transpose of a
  matrix as ``tprod`` (sums and the diagonal of a matrix are ``tprod`` already), so that the rules
  on products apply to them.

The rules ``slice_of_sum``, ``merge_products``, ``split_products``, ``distribute_products`` and
``factor_sums`` can change the order of the floating-point operations, so the values may differ by
rounding.
"""

from __future__ import annotations

import bisect
import math
import time
from collections.abc import Callable, Sequence
from typing import Any

from ...symbolic.affine import expand_index
from ...symbolic.arithmetic import _plus
from ...symbolic.constructors import eye
from ...symbolic.node import Expression
from ...symbolic.shaping import diag, reshape, subsref
from ...symbolic.simplify import sorted_product
from ...symbolic.tprod import expand_factor
from .egraph import EGraph, ENode

VIEWS = frozenset({"subsref", "reshape"})
VIEW_COST = 1e-3  # a slice or a reshape: no arithmetic, but fewer of them win ties


def operation_count(node: ENode) -> float:
    """The cost of a node for the extraction: the arithmetic operations it does, counted as if
    its operands were dense.

    A ``tprod`` costs its entries times the lengths of its sums times its multiplications (at
    least one), a sum its entries times its additions, another operation its entries; a slice or
    a reshape, which only read the entries of their operand, costs :data:`VIEW_COST`.

    Args:
        node (ENode): the node.

    Returns:
        float: its cost.
    """
    prototype = node.prototype
    if prototype.kind in VIEWS:
        return VIEW_COST
    size = float(prototype.size)
    if prototype.kind == "tprod":
        return size * math.prod(prototype.parameters) * max(1, len(prototype.operands) - 1)
    if prototype.kind == "plus":
        return size * max(1, len(prototype.operands) - 1)
    return size


def entry_count(node: ENode) -> float:
    """The cost of a node for the extraction with the objective ``"estimated_memory"``: the
    entries of its value, counted as if it were dense; a slice or a reshape, which the backends often store
    as a view of its operand, costs :data:`VIEW_COST`.

    Args:
        node (ENode): the node.

    Returns:
        float: its cost.
    """
    prototype = node.prototype
    if prototype.kind in VIEWS:
        return VIEW_COST
    return float(prototype.size)


def node_count(node: ENode) -> float:
    """The cost of a node for the extraction with the objective ``"estimated_code_size"``: one per
    node (each is a loop nest or a run of scalar instructions in the code), :data:`VIEW_COST` for a slice or
    a reshape.

    Args:
        node (ENode): the node.

    Returns:
        float: its cost.
    """
    return VIEW_COST if node.prototype.kind in VIEWS else 1.0


OBJECTIVES: dict[str, Callable[[ENode], float]] = {
    "estimated_operations": operation_count,
    "estimated_memory": entry_count,
    "estimated_code_size": node_count,
}
"""The costs the extraction can minimize, by name: arithmetic operations, entries stored, or
nodes. All three are estimates made before any code exists; the solvers' option
``rewrite_objective`` can also measure the generated code of each."""


def _function_key(node: ENode) -> Any:
    """The function of a ``componentwise`` node and its parameters, comparable (None when they
    cannot be compared, which leaves the node alone)."""
    try:
        hash(node.prototype.parameters)
    except TypeError:
        return None
    return node.prototype.parameters


def _slice(graph: EGraph, c: int) -> ENode | None:
    """A slice ``x[s]`` (a ``subsref`` node) whose value is that of class ``c``, directly or
    through a reshape (``x[2, 1:]`` drops a dimension), or None."""
    for node in graph.classes[c]:
        if node.prototype.kind == "subsref":
            return node
    for node in graph.classes[c]:
        if node.prototype.kind == "reshape":
            for inner in graph.classes[graph.find(node.operands[0])]:
                if inner.prototype.kind == "subsref":
                    return inner
    return None


def _reshaped(shape: tuple[int, ...], value: Expression) -> Expression:
    """``value`` in the given shape."""
    return value if value.shape == shape else reshape(value, shape)


class _Member:
    """A componentwise node of a slice: its class, the node, and the slice it reads."""

    c: int
    node: ENode
    piece: Expression  # the slice x[s]: its subscripts and shape
    source: int  # the class of x

    def __init__(self, c: int, node: ENode, piece: ENode) -> None:
        self.c = c
        self.node = node
        self.piece = piece.prototype
        self.source = piece.operands[0]


def sink_slices(graph: EGraph) -> list[list[ENode]]:
    """Add ``f(x)[s]`` as an alternative of ``f(x[s])``, for entry-by-entry functions.

    Two cases, for one function (with the same parameters) of slices of one tensor ``x``:

    - when ``f(x)`` itself is in the e-graph, ``f(x[s])`` gets the alternative ``f(x)[s]``;
    - slices that read the same subscripts along every axis but one, and share entries along it,
      get the alternatives ``f(x[u])[r]``, ``u`` the union of their subscripts along that axis and
      ``r`` the place of each slice's in it: no entry that no slice reads is computed. One slice
      that repeats subscripts (a gather, as the matrix of
      :func:`~pytenscalc.symbolic.structured.symmetric`) shares entries with itself, and gets a
      gather of ``f`` of its distinct entries.

    Slices that share no entry get no alternative (it would save nothing).

    Args:
        graph (EGraph): the e-graph; :meth:`~EGraph.rebuild` must follow.

    Returns:
        list[list[ENode]]: the changes: each ``f(x)[s]`` alone, and the members of a merge
        together.
    """
    wholes: dict[tuple[Any, int], int] = {}
    groups: dict[tuple[Any, int], list[_Member]] = {}
    for c in list(graph.classes):
        for node in graph.classes[c]:
            if node.prototype.kind != "componentwise":
                continue
            function = _function_key(node)
            if function is None:
                continue
            operand = graph.find(node.operands[0])
            piece = _slice(graph, operand)
            if piece is None:
                wholes.setdefault((function, operand), c)
            else:
                member = _Member(c, node, piece)
                groups.setdefault((function, graph.find(member.source)), []).append(member)
            break
    changes: list[list[ENode]] = []
    for key, members in groups.items():
        whole = wholes.get(key)
        if whole is not None:
            # f(x) is computed anyway: f(x[s]) is a slice of it
            for member in members:
                value = subsref(graph.representative(whole), member.piece.parameters)
                changes.append([_alternative(graph, member, value)])
            continue
        remaining = list(members)
        ndim = remaining[0].piece.ndim
        for axis in range(ndim):
            buckets: dict[tuple[Any, ...], list[_Member]] = {}
            for member in remaining:
                subscripts = member.piece.parameters
                buckets.setdefault(subscripts[:axis] + subscripts[axis + 1 :], []).append(member)
            merged: set[int] = set()
            for bucket in buckets.values():
                read = [expand_index(m.piece.parameters[axis]) for m in bucket]
                union = sorted({int(k) for entries in read for k in entries})
                if len(union) >= sum(len(entries) for entries in read):
                    continue  # no entry shared: nothing to save
                changes.append(_merge(graph, bucket, axis, union))
                merged.update(id(m) for m in bucket)
            remaining = [m for m in remaining if id(m) not in merged]
    return changes


def _merge(graph: EGraph, bucket: list[_Member], axis: int, union: list[int]) -> list[ENode]:
    """Add ``f(x[u])`` and its slices as the alternatives of the members of a bucket."""
    first = bucket[0]
    subscripts = tuple(union if i == axis else sub for i, sub in enumerate(first.piece.parameters))
    operand = subsref(graph.representative(first.source), subscripts)
    function = first.node.prototype
    built = Expression("componentwise", operand.shape, function.parameters, (operand,), ())
    position = {k: p for p, k in enumerate(union)}
    change = []
    for member in bucket:
        piece = member.piece
        relative = tuple(
            [position[int(k)] for k in expand_index(sub)] if i == axis else range(n)
            for i, (sub, n) in enumerate(zip(piece.parameters, piece.shape))
        )
        change.append(_alternative(graph, member, subsref(built, relative)))
    return change


def _alternative(graph: EGraph, member: _Member, value: Expression) -> ENode:
    """Add ``value`` (in the shape of the member) to the member's class."""
    value = _reshaped(member.node.prototype.shape, value)
    graph.union(member.c, graph.add_expression(value))
    return graph.node_of(value)


def _add_alternative(graph: EGraph, c: int, value: Expression) -> list[ENode]:
    """Add ``value`` to class ``c`` and return the change that chooses it."""
    graph.union(c, graph.add_expression(value))
    return [graph.node_of(value)]


def _new_match(graph: EGraph, rule: str, *nodes: ENode | None, extra: Any = None) -> bool:
    """Whether a rule has not yet applied a match of these nodes (then recorded as applied): the
    alternative a match adds depends only on its nodes and their operands' classes."""
    key = (rule, extra, *(None if n is None else n.key(graph.find) for n in nodes))
    if key in graph.matched:
        return False
    graph.matched.add(key)
    return True


def _first(graph: EGraph, c: int, kind: str) -> ENode | None:
    """A node of a kind in class ``c``, or None."""
    return next((n for n in graph.classes[graph.find(c)] if n.prototype.kind == kind), None)


def _nodes(graph: EGraph, kind: str) -> list[tuple[int, ENode]]:
    """The nodes of a kind, with their classes (a snapshot: rules add nodes while they run)."""
    return [
        (c, node)
        for c, nodes in list(graph.classes.items())
        for node in list(nodes)
        if node.prototype.kind == kind
    ]


def compose_slices(graph: EGraph) -> list[list[ENode]]:
    """Add ``x[s1[s2]]`` as an alternative of ``x[s1][s2]``.

    Args:
        graph (EGraph): the e-graph; :meth:`~EGraph.rebuild` must follow.

    Returns:
        list[list[ENode]]: the changes, one per slice of a slice.
    """
    changes = []
    for c, node in _nodes(graph, "subsref"):
        inner = _first(graph, node.operands[0], "subsref")
        if inner is None or not _new_match(graph, "compose_slices", node, inner):
            continue
        composed = [
            list(expand_index(inner_sub)[expand_index(outer_sub)])
            for inner_sub, outer_sub in zip(inner.prototype.parameters, node.prototype.parameters)
        ]
        value = subsref(graph.representative(inner.operands[0]), composed)
        changes.append(_add_alternative(graph, c, value))
    return changes


def slice_of_concatenation(graph: EGraph) -> list[list[ENode]]:
    """Add ``a[s']`` as an alternative of ``cat(a, b, ...)[s]`` when the subscripts ``s`` along
    the axis of the concatenation fall in operand ``a`` (``s'`` relative to its start).

    Args:
        graph (EGraph): the e-graph; :meth:`~EGraph.rebuild` must follow.

    Returns:
        list[list[ENode]]: the changes, one per such slice.
    """
    changes = []
    for c, node in _nodes(graph, "subsref"):
        cat = _first(graph, node.operands[0], "cat")
        if cat is None or not _new_match(graph, "slice_of_concatenation", node, cat):
            continue
        axis = cat.prototype.parameters
        subscripts = node.prototype.parameters
        along = expand_index(subscripts[axis])
        start = 0
        for operand in cat.operands:
            piece = graph.representative(operand)
            n = piece.shape[axis]
            if len(along) and along.min() >= start and along.max() < start + n:
                relative = [
                    list(along - start) if i == axis else sub for i, sub in enumerate(subscripts)
                ]
                changes.append(_add_alternative(graph, c, subsref(piece, relative)))
                break
            start += n
    return changes


def slice_of_sum(graph: EGraph) -> list[list[ENode]]:
    """Add ``a[s] + b[s]`` as an alternative of ``(a + b)[s]``.

    Args:
        graph (EGraph): the e-graph; :meth:`~EGraph.rebuild` must follow.

    Returns:
        list[list[ENode]]: the changes, one per slice of a sum.
    """
    changes = []
    for c, node in _nodes(graph, "subsref"):
        total = _first(graph, node.operands[0], "plus")
        if total is None or not _new_match(graph, "slice_of_sum", node, total):
            continue
        subscripts = node.prototype.parameters
        terms = [
            (subsref(graph.representative(o), subscripts), sign)
            for o, sign in zip(total.operands, total.prototype.op_parameters)
        ]
        changes.append(_add_alternative(graph, c, _plus(terms, node.prototype.shape)))
    return changes


def as_products(graph: EGraph) -> list[list[ENode]]:
    """Add ``tprod(eye(n), (1, 2), v, (1,))`` as an alternative of ``diag(v)`` and
    ``tprod(x, (2, 1))`` as one of ``x.T``.

    Args:
        graph (EGraph): the e-graph; :meth:`~EGraph.rebuild` must follow.

    Returns:
        list[list[ENode]]: the changes, one per diagonal matrix or transpose.
    """
    changes = []
    for c, node in _nodes(graph, "vec2tensor"):
        if not _new_match(graph, "as_products", node):
            continue
        vector = graph.representative(node.operands[0])
        if vector.ndim != 1 or node.prototype.shape != (vector.shape[0],) * 2:
            continue
        diagonal = diag(vector)
        if (
            diagonal.kind != "vec2tensor"
            or diagonal._parameter_key != node.prototype._parameter_key
        ):
            continue
        n = vector.shape[0]
        value = sorted_product([eye((n, n)), vector], [[1, 2], [1]], [n, n], [])
        changes.append(_add_alternative(graph, c, value))
    for c, node in _nodes(graph, "ctranspose"):
        if not _new_match(graph, "as_products", node):
            continue
        matrix = graph.representative(node.operands[0])
        value = sorted_product([matrix], [[2, 1]], list(node.prototype.shape), [])
        changes.append(_add_alternative(graph, c, value))
    return changes


def _operands(graph: EGraph, node: ENode) -> list[Expression]:
    """Expressions of the values of a node's operands."""
    return [graph.representative(o) for o in node.operands]


def _labels(node: ENode) -> list[list[int]]:
    """The labels of a ``tprod`` node's operands."""
    return [list(labels) for labels in node.prototype.op_parameters]


def merge_products(graph: EGraph) -> list[list[ENode]]:
    """Add the single ``tprod`` of the operands of a ``tprod`` and of a ``tprod`` operand as an
    alternative of the nested one.

    Args:
        graph (EGraph): the e-graph; :meth:`~EGraph.rebuild` must follow.

    Returns:
        list[list[ENode]]: the changes, one per nested product.
    """
    changes = []
    for c, node in _nodes(graph, "tprod"):
        for k, operand in enumerate(node.operands):
            inner = _first(graph, operand, "tprod")
            if inner is None:
                continue
            if not _new_match(graph, "merge_products", node, inner, extra=k):
                break
            operands = _operands(graph, node)
            operands[k] = inner.prototype  # its operands and labels, in expand_factor
            merged, labels, sums = expand_factor(
                operands, _labels(node), list(node.prototype.parameters), k
            )
            merged = merged[: len(operands) - 1] + _operands(graph, inner)
            value = sorted_product(merged, labels, list(node.prototype.shape), sums)
            changes.append(_add_alternative(graph, c, value))
            break
    return changes


def _label_sizes(operands: Sequence[Expression], labels: list[list[int]]) -> dict[int, int]:
    """The length of the dimensions of each label."""
    return {
        label: n
        for operand, operand_labels in zip(operands, labels)
        for label, n in zip(operand_labels, operand.shape)
    }


def split_products(graph: EGraph) -> list[list[ENode]]:
    """Add, for a ``tprod`` of three or more operands and each pair of them, the ``tprod`` of the
    pair's product with the other operands; the pair's product sums the labels that no other
    operand has.

    Args:
        graph (EGraph): the e-graph; :meth:`~EGraph.rebuild` must follow.

    Returns:
        list[list[ENode]]: the changes, one per product and pair.
    """
    changes = []
    for c, node in _nodes(graph, "tprod"):
        count = len(node.operands)
        if count < 3 or not _new_match(graph, "split_products", node):
            continue
        operands = _operands(graph, node)
        labels = _labels(node)
        sizes = _label_sizes(operands, labels)
        for i in range(count):
            for j in range(i + 1, count):
                pair = labels[i] + labels[j]
                outside = {label for k in range(count) if k not in (i, j) for label in labels[k]}
                kept = sorted(
                    {label for label in pair if label > 0 or label in outside},
                    key=lambda label: (label < 0, abs(label)),
                )
                summed = sorted({label for label in pair if label < 0 and label not in outside})
                inner_label = {label: p + 1 for p, label in enumerate(kept)}
                inner_label.update({label: -(p + 1) for p, label in enumerate(summed)})
                inner = sorted_product(
                    [operands[i], operands[j]],
                    [[inner_label[label] for label in labels[i]],
                     [inner_label[label] for label in labels[j]]],
                    [sizes[label] for label in kept],
                    [sizes[label] for label in summed],
                )  # fmt: skip
                outer_labels = [labels[k] for k in range(count) if k not in (i, j)] + [kept]
                outer_sums = sorted({-label for lab in outer_labels for label in lab if label < 0})
                renumber = {-old: -(new + 1) for new, old in enumerate(outer_sums)}
                outer_labels = [
                    [renumber.get(label, label) for label in lab] for lab in outer_labels
                ]
                value = sorted_product(
                    [operands[k] for k in range(count) if k not in (i, j)] + [inner],
                    outer_labels,
                    list(node.prototype.shape),
                    [sizes[-old] for old in outer_sums],
                )
                changes.append(_add_alternative(graph, c, value))
    return changes


def distribute_products(graph: EGraph) -> list[list[ENode]]:
    """Add ``tprod(a, x) + tprod(b, x)`` as an alternative of ``tprod(a + b, x)``.

    Args:
        graph (EGraph): the e-graph; :meth:`~EGraph.rebuild` must follow.

    Returns:
        list[list[ENode]]: the changes, one per product of a sum.
    """
    changes = []
    for c, node in _nodes(graph, "tprod"):
        for k, operand in enumerate(node.operands):
            total = _first(graph, operand, "plus")
            if total is None:
                continue
            if not _new_match(graph, "distribute_products", node, total, extra=k):
                break
            operands = _operands(graph, node)
            labels = _labels(node)
            shape = list(node.prototype.shape)
            sums = list(node.prototype.parameters)
            terms = []
            for term, sign in zip(total.operands, total.prototype.op_parameters):
                factors = list(operands)
                factors[k] = graph.representative(term)
                terms.append((sorted_product(factors, labels, shape, sums), sign))
            changes.append(_add_alternative(graph, c, _plus(terms, node.prototype.shape)))
            break
    return changes


def factor_sums(graph: EGraph) -> list[list[ENode]]:
    """Add ``tprod(a + b, x)`` as an alternative of ``tprod(a, x) + tprod(b, x)``: terms of a sum
    that are products with the same labels and the same other operands are factored.

    Args:
        graph (EGraph): the e-graph; :meth:`~EGraph.rebuild` must follow.

    Returns:
        list[list[ENode]]: the changes, one per group of terms factored.
    """
    changes = []
    for c, node in _nodes(graph, "plus"):
        products = [_first(graph, term, "tprod") for term in node.operands]
        if not _new_match(graph, "factor_sums", node, *products):
            continue
        groups: dict[Any, list[tuple[int, ENode, int]]] = {}
        for position, (term, sign) in enumerate(zip(node.operands, node.prototype.op_parameters)):
            product = _first(graph, term, "tprod")
            if product is None:
                continue
            labels = product.prototype.op_parameters
            for k in range(len(product.operands)):
                others = tuple(
                    sorted(
                        (graph.find(o), tuple(labels[i]))
                        for i, o in enumerate(product.operands)
                        if i != k
                    )
                )
                key = (product.prototype.shape, product.prototype.parameters, labels[k], others)
                members = groups.setdefault(key, [])
                # x * x has the same other operand for both factors: it is still one term
                if not members or members[-1][0] != position:
                    members.append((position, product, k))
        used: set[int] = set()
        for members in groups.values():
            members = [m for m in members if m[0] not in used]
            if len({m[0] for m in members}) < 2:
                continue
            signs = node.prototype.op_parameters
            position, product, k = members[0]
            factor_terms = [(graph.representative(p.operands[j]), signs[i]) for i, p, j in members]
            factor = _plus(factor_terms, graph.representative(product.operands[k]).shape)
            operands = _operands(graph, product)
            operands[k] = factor
            factored = sorted_product(
                operands,
                _labels(product),
                list(product.prototype.shape),
                list(product.prototype.parameters),
            )
            grouped = {m[0] for m in members}
            rest = [
                (graph.representative(o), signs[i])
                for i, o in enumerate(node.operands)
                if i not in grouped
            ]
            used |= grouped
            value = _plus([(factored, 1)] + rest, node.prototype.shape)
            changes.append(_add_alternative(graph, c, value))
    return changes


Rule = Callable[[EGraph], list[list[ENode]]]

RULES: dict[str, Rule] = {
    "sink_slices": sink_slices,
    "compose_slices": compose_slices,
    "slice_of_concatenation": slice_of_concatenation,
    "slice_of_sum": slice_of_sum,
    "merge_products": merge_products,
    "split_products": split_products,
    "distribute_products": distribute_products,
    "factor_sums": factor_sums,
    "as_products": as_products,
}
"""Every rule, by name."""

# as_products makes some computations larger; the others were at worst 4% slower on 24 problems, and up
# to 2.1 times faster (benchmarks/results/study_rounds.json)
DEFAULT_RULES: tuple[str, ...] = tuple(rule for rule in RULES if rule != "as_products")
"""The rules applied by default."""
# the expressions with more nodes are left as they are: problems written with tensors have a few
# hundred nodes, while on formulas written term by term, with thousands, the extraction takes minutes
MAX_EXPRESSION_NODES = 1000
DEFAULT_ROUNDS = 2  # more rounds take longer to build and gained nothing


def check_objective(objective: str) -> None:
    """Raise ValueError when a name is not that of an objective of the extraction.

    Args:
        objective (str): the name.
    """
    if objective not in OBJECTIVES:
        raise ValueError(
            f"unknown rewrite objective {objective!r} (the objectives: {list(OBJECTIVES)})"
        )


def check_rules(names: Sequence[str]) -> None:
    """Raise ValueError when a name is not that of a rule.

    Args:
        names (Sequence[str]): the names.
    """
    unknown = [name for name in names if name not in RULES]
    if unknown:
        raise ValueError(f"unknown rewrite rules {unknown} (the rules: {list(RULES)})")


def rewrite(
    roots: Sequence[Expression],
    rules: Sequence[str] = DEFAULT_RULES,
    rounds: int = DEFAULT_ROUNDS,
    max_nodes: int | None = None,
    report: dict[str, Any] | None = None,
    objective: str = "estimated_operations",
) -> tuple[list[Expression], int]:
    """Apply the rules to the expressions of a computation and extract, by the cost of the
    objective (:data:`OBJECTIVES`), the expressions to generate code from.

    Each round applies every rule, in order, to the e-graph the rules before it have grown, so
    that with more rounds a rule applies to the nodes another rule added (a round adds at most
    one level of nested rewrites). The rounds stop early when one adds no node, or when the
    e-graph holds more than ``max_nodes`` nodes.

    Args:
        roots (Sequence[Expression]): the expressions of the computation.
        rules (Sequence[str]): the names of the rules (:data:`RULES`).
        rounds (int): the most rounds.
        max_nodes (int | None): the most nodes of the e-graph, after which no round starts
            (default: 10 times the nodes of the expressions, plus 1000; and expressions of more
            than ``MAX_EXPRESSION_NODES`` nodes are left as they are).
        report (dict[str, Any] | None): when given, filled with what happened: ``rules``,
            ``objective``,
            ``rounds`` (run), ``max_nodes``, ``expression_nodes`` (before the rules),
            ``egraph_nodes`` and ``egraph_classes`` (after them), ``seconds``; why the rounds
            stopped (``stopped``: ``"saturated"`` when a round added no node, ``"max_nodes"``,
            ``"rounds"``, or ``"too_large"`` when no rule was applied) and ``saturated``;
            ``best_round``, the last round that created a node of the extracted expressions (0 when
            they are the original ones), so that the same choice was within reach after it;
            ``original_cost`` and ``cost``, the operation counts of the original and extracted expressions; ``extraction``
            (:meth:`~pytenscalc.codegen.core.egraph.EGraph.extract`'s report); for each round, in
            ``by_round``, the ``nodes`` it added, the ``egraph_nodes`` and ``egraph_classes``
            after it, the ``changes`` its rules proposed, the nodes of the extracted expressions
            it created (``chosen``) and its ``seconds``; and for each rule, in ``by_rule``, the
            ``changes`` it proposed, the ``nodes`` it added and the nodes of the extracted
            expressions it created (``chosen``).

        objective (str): what the extraction minimizes (:data:`OBJECTIVES`):
            ``"estimated_operations"``, ``"estimated_memory"`` or ``"estimated_code_size"``;
            ``original_cost`` and ``cost`` in the report are in its unit.

    Returns:
        tuple[list[Expression], int]: the expressions, in the same order, and the number of nodes
        replaced by an alternative.
    """
    start = time.perf_counter()
    check_rules(rules)
    check_objective(objective)
    cost = OBJECTIVES[objective]
    graph = EGraph()
    classes = [graph.add_expression(root) for root in roots]
    expression_nodes = len(graph.nodes)
    too_large = max_nodes is None and expression_nodes > MAX_EXPRESSION_NODES
    if too_large:
        rules = ()
    if max_nodes is None:
        max_nodes = 10 * expression_nodes + 1000
    changes: list[list[ENode]] = []
    seen: set[tuple[int, ...]] = set()
    creator: list[tuple[int, str, int]] = []  # (first node index, rule, round) of each run
    by_rule = {name: {"changes": 0, "nodes": 0, "chosen": 0} for name in rules}
    by_round: list[dict[str, Any]] = []
    rounds_run = 0
    stopped = "rounds"
    for _ in range(rounds):
        rounds_run += 1
        round_start = time.perf_counter()
        before = len(graph.nodes)
        changes_before = len(changes)
        for name in rules:
            first = len(graph.nodes)
            creator.append((first, name, rounds_run))
            found = RULES[name](graph)
            by_rule[name]["nodes"] += len(graph.nodes) - first
            if found:
                graph.rebuild()
            for change in found:
                key = tuple(node.index for node in change)
                if key not in seen:
                    seen.add(key)
                    changes.append(change)
                    by_rule[name]["changes"] += 1
        by_round.append(
            {
                "nodes": len(graph.nodes) - before,
                "egraph_nodes": len(graph.nodes),
                "egraph_classes": len(graph.classes),
                "changes": len(changes) - changes_before,
                "chosen": 0,
                "seconds": time.perf_counter() - round_start,
            }
        )
        if len(graph.nodes) == before:
            stopped = "too_large" if too_large else "saturated"
            break
        if len(graph.nodes) > max_nodes:
            stopped = "max_nodes"
            break
    extraction: dict[str, Any] = {}
    if changes:
        result, chosen = graph.extract(classes, cost, changes, report=extraction)
    else:
        result, chosen = list(roots), []
    firsts = [first for first, _, _ in creator]
    best_round = 0
    for node in chosen:
        position = bisect.bisect_right(firsts, node.index) - 1
        if position >= 0:
            _, name, created = creator[position]
            by_rule[name]["chosen"] += 1
            by_round[created - 1]["chosen"] += 1
            best_round = max(best_round, created)
    if report is not None:
        original_cost = extraction.get("original_cost")
        if original_cost is None:
            original = {c: nodes[0] for c, nodes in graph.classes.items()}
            original_cost = graph._total_cost([graph.find(c) for c in classes], original, cost)
        report.update(
            rules=list(rules),
            objective=objective,
            rounds=rounds_run,
            max_nodes=max_nodes,
            stopped=stopped,
            saturated=stopped == "saturated",
            best_round=best_round,
            original_cost=original_cost,
            cost=extraction.get("cost", original_cost),
            extraction=extraction,
            by_round=by_round,
            expression_nodes=expression_nodes,
            egraph_nodes=len(graph.nodes),
            egraph_classes=len(graph.classes),
            seconds=time.perf_counter() - start,
            by_rule=by_rule,
        )
    return result, len(chosen)
