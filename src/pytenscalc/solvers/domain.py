"""Check, at build time, that the arguments of functions with a restricted domain stay in it.

A logarithm or a square root of a negative number stops a solver with the exit reason ``NAN``. The
interior-point method keeps the inequalities of the problem strictly satisfied at every step, but
not the equalities, which hold only at the solution. So an argument is safe when the inequalities
keep it positive. :func:`unsafe_arguments` looks for the others, with interval arithmetic: it takes
the bounds of the variables from the inequalities, and computes from them a range for every
expression. The arguments in the inequalities themselves are safe too: where an inequality is NaN,
the line search shortens the step. The ranges are sufficient only: an argument that is positive for another reason (an
equality, or several inequalities together) is reported too, unless the user declares it
nonnegative (``log(x, nonneg=True)``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..symbolic.affine import expand_index
from ..symbolic.evaluate import _evaluate_node, evaluate
from ..symbolic.node import Expression, ExpressionKey
from .convexity import _Rules

Range = tuple[np.ndarray, np.ndarray]

# largest number of products of entries for which the range of a tensor product is computed
MAX_PRODUCT_ENTRIES = 1_000_000
# an argument above minus this counts as nonnegative: the bounds have rounding errors
TOLERANCE = 1e-12
# longest text of an argument in a message
MAX_TEXT = 60

# functions that increase: the range of the value is that of the ends
_INCREASING = {
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "atan": np.arctan,
    "cube": lambda x: x**3,
    "relu": lambda x: np.maximum(x, 0),
    "softplus": lambda x: np.logaddexp(0, x),
    "sigmoid": lambda x: 1 / (1 + np.exp(-x)),
    "sign": np.sign,
    "heaviside": lambda x: np.heaviside(x, 0.5),
    "round": np.round,
    "ceil": np.ceil,
    "floor": np.floor,
    "single": lambda x: x,
    "double": lambda x: x,
}
# the range of functions that are bounded and do not increase
_BOUNDED = {"sin": (-1, 1), "cos": (-1, 1), "datan": (0, 1), "dsigmoid": (0, 1), "normpdf": (0, 1)}
# operations that only move entries
_SHAPING = frozenset(
    {"subsref", "reshape", "cat", "ctranspose", "as_dense", "vec2tensor", "min", "max"}
    | {"min2", "max2"}
)


@dataclass
class UnsafeArgument:
    """An argument that the inequalities do not keep in the domain of its function.

    Attributes:
        function (str): the function: ``"log"``, ``"sqrt"`` or ``"power"``.
        argument (Expression): its argument.
        entries (list[tuple[int, ...]]): the entries of the argument that may be negative.
    """

    function: str
    argument: Expression
    entries: list[tuple[int, ...]]


def _restricted(node: Expression) -> str | None:
    """The function of a node when it is defined only for positive numbers."""
    if node.kind != "componentwise":
        return None
    name, parameters = node.parameters
    if name in ("log", "sqrt"):
        return name
    if name == "power" and float(parameters[0]) != int(parameters[0]):
        return name
    return None


def _nodes(expressions: Iterable[Expression]) -> list[Expression]:
    """Every node of the expressions, each after its operands."""
    seen: set[ExpressionKey] = set()
    ordered: list[Expression] = []
    stack = [(e, False) for e in expressions]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            ordered.append(node)
        elif node.key not in seen:
            seen.add(node.key)
            stack.append((node, True))
            stack.extend((o, False) for o in node.operands)
    return ordered


def _declared(expressions: Iterable[Expression]) -> list[Expression]:
    """The arguments that the user declared nonnegative."""
    # by object, not by key: the declaration is not part of the identity of a node
    seen: set[int] = set()
    found = []
    stack = list(expressions)
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if node.argument_nonneg:
            found.append(node.operands[0])
        stack.extend(node.operands)
    return found


def _full(shape: tuple[int, ...]) -> Range:
    return np.full(shape, -np.inf), np.full(shape, np.inf)


def _clean(low: Any, high: Any, shape: tuple[int, ...]) -> Range:
    """A range of a given shape, unbounded where it could not be computed."""
    low, high = (np.broadcast_to(np.asarray(v, dtype=float), shape) for v in (low, high))
    return np.where(np.isnan(low), -np.inf, low), np.where(np.isnan(high), np.inf, high)


def _times(a: Range, b: Range) -> Range:
    products = np.stack([x * y for x in a for y in b])
    products[np.isnan(products)] = 0.0  # 0 times infinity: 0 is a bound that is reached
    return products.min(axis=0), products.max(axis=0)


def _square(a: Range) -> Range:
    ends = np.stack([np.square(a[0]), np.square(a[1])])
    return np.where((a[0] <= 0) & (a[1] >= 0), 0.0, ends.min(axis=0)), ends.max(axis=0)


def _reciprocal(a: Range) -> Range:
    """The range of ``1 / a``, unbounded where ``a`` can have either sign."""
    low, high = a
    positive, negative = low >= 0, high <= 0
    small = np.where(positive, 1 / high, np.where(negative, 1 / -np.abs(high), -np.inf))
    large = np.where(positive, 1 / np.abs(low), np.where(negative, 1 / low, np.inf))
    return small, large


def _product(node: Expression, ranges: Sequence[Range]) -> Range:
    """The range of a tensor product, from the ranges of the products of its entries."""
    labels = [tuple(p) for p in node.op_parameters]
    if len(labels) == 2 and node.shape == () and _Rules.quadratic_form(node, [0, 1]):
        return np.zeros(()), np.array(np.inf)
    sizes: dict[int, int] = {}
    for operand, own in zip(node.operands, labels):
        sizes.update(zip(own, operand.shape))
    axes = [label for label in range(1, node.ndim + 1)]
    axes += sorted(label for label in sizes if label < 0)
    if any(label not in sizes for label in axes[: node.ndim]):
        return _full(node.shape)
    if np.prod([float(sizes[a]) for a in axes]) > MAX_PRODUCT_ENTRIES:
        nonnegative = all((low >= 0).all() for low, _ in ranges)
        return (np.zeros(node.shape), _full(node.shape)[1]) if nonnegative else _full(node.shape)

    def spread(value: np.ndarray, own: tuple[int, ...]) -> np.ndarray:
        """An operand, with one axis for each label of the product."""
        if len(set(own)) < len(own):
            distinct = list(dict.fromkeys(own))
            letters = {label: chr(ord("a") + k) for k, label in enumerate(distinct)}
            subscripts = "".join(letters[o] for o in own) + "->" + "".join(letters.values())
            value, own = np.einsum(subscripts, value), tuple(distinct)
        present = [a for a in axes if a in own]
        value = np.transpose(value, [own.index(a) for a in present])
        return value.reshape([sizes[a] if a in own else 1 for a in axes])

    factors: dict[Any, list[Range]] = {}
    for operand, own, (low, high) in zip(node.operands, labels, ranges):
        factors.setdefault((operand.key, own), []).append((spread(low, own), spread(high, own)))
    total: Range = (np.ones(()), np.ones(()))
    for same in factors.values():  # an expression times itself is nonnegative
        pairs, single = divmod(len(same), 2)
        for factor in [_square(same[0])] * pairs + same[:1] * single:
            total = _times(total, factor)
    whole = [sizes[a] for a in axes]
    summed = tuple(range(node.ndim, len(axes)))
    return tuple(np.broadcast_to(t, whole).sum(axis=summed) for t in total)


class _Ranges:
    """The ranges of the expressions of a problem.

    Attributes:
        variables (set[ExpressionKey]): the variables to optimize; the others are parameters.
        known (dict[ExpressionKey, Range]): the ranges found.
        bounds (dict[ExpressionKey, Range]): what the inequalities say of an expression.
        sums (dict[frozenset, Range]): what they say of a sum, by its terms that are not constant.
    """

    variables: set[ExpressionKey]
    known: dict[ExpressionKey, Range]
    bounds: dict[ExpressionKey, Range]
    sums: dict[frozenset, Range]

    def __init__(self, variables: Sequence[Expression]) -> None:
        self.variables = {v.key for v in variables}
        self.known = {}
        self.bounds = {}
        self.sums = {}

    def compute(self, nodes: Sequence[Expression]) -> None:
        """Compute the ranges of the nodes, each after its operands."""
        self.known = {}
        for node in nodes:
            low, high = _clean(*self.rule(node), node.shape)
            if node.key in self.bounds:
                low = np.maximum(low, self.bounds[node.key][0])
                high = np.minimum(high, self.bounds[node.key][1])
            self.known[node.key] = low, high

    def rule(self, node: Expression) -> Range:
        """The range of a node, from those of its operands."""
        kind = node.kind
        ranges = [self.known[o.key] for o in node.operands]
        if kind == "variable":
            low, high = _full(node.shape)
            return (np.zeros(node.shape), high) if node.nonneg else (low, high)
        if not node.operands:
            value = np.asarray(evaluate(node), dtype=float)
            return value, value
        if kind == "plus":
            return self.plus(node, ranges)
        if kind in _SHAPING:
            low, high = (_evaluate_node(node, [r[k] for r in ranges], {}) for k in (0, 1))
            return low, high
        if kind == "tprod":
            return _product(node, ranges)
        if kind == "rdivide":
            return _times(ranges[0], _reciprocal(ranges[1]))
        if kind == "sum_squares":
            low, high = _square(ranges[0])
            return low.sum(), high.sum()
        if kind == "norminf":
            return np.zeros(()), np.array(np.inf)
        if kind == "componentwise":
            return self.function(node, ranges[0])
        return _full(node.shape)

    def plus(self, node: Expression, ranges: Sequence[Range]) -> Range:
        key, constant = self.terms(node)
        low, high = _full(node.shape)
        if key in self.sums:
            low, high = (bound + constant for bound in self.sums[key])
        signed = [(a, b) if s > 0 else (-b, -a) for (a, b), s in zip(ranges, node.op_parameters)]
        total_low, total_high = _clean(
            sum(a for a, _ in signed), sum(b for _, b in signed), node.shape
        )
        return np.maximum(low, total_low), np.minimum(high, total_high)

    @staticmethod
    def terms(node: Expression, sign: int = 1) -> tuple[frozenset, Any]:
        """The terms of a sum that are not constant, with their signs, and the sum of the others."""
        constant: Any = 0.0
        varying = []
        for operand, s in zip(node.operands, node.op_parameters):
            if operand.operands or operand.kind == "variable":
                varying.append((operand.key, int(s * sign)))
            else:
                constant = constant + s * sign * np.asarray(evaluate(operand), dtype=float)
        return frozenset(varying), constant

    @staticmethod
    def function(node: Expression, argument: Range) -> Range:
        """The range of a componentwise function."""
        name, parameters = node.parameters
        low, high = argument
        if _restricted(node):  # reported when it can be negative: go on as if it could not
            low, high = np.maximum(low, 0), np.maximum(high, 0)
        if name in _INCREASING:
            return _INCREASING[name](low), _INCREASING[name](high)
        if name in _BOUNDED:
            return tuple(np.full(node.shape, float(end)) for end in _BOUNDED[name])
        if name == "square":
            return _square((low, high))
        if name == "abs":
            return tuple(np.sqrt(end) for end in _square((low, high)))
        if name == "power":
            exponent = float(parameters[0])
            if (low >= 0).all():
                ends = np.power(low, exponent), np.power(high, exponent)
                return ends if exponent > 0 else ends[::-1]
            if exponent % 2 == 0:
                return np.zeros(node.shape), _full(node.shape)[1]
        return _full(node.shape)

    def learn(self, expression: Expression, low: Any, high: Any) -> None:
        """Record that an expression is between two bounds, and what that says of its operands."""
        stack = [(expression, _clean(low, high, expression.shape))]
        while stack:
            node, (low, high) = stack.pop()
            before = self.bounds.get(node.key, _full(node.shape))
            self.bounds[node.key] = np.maximum(before[0], low), np.minimum(before[1], high)
            if node.kind == "plus":
                stack += self.learn_sum(node, low, high)
            elif node.kind == "reshape":
                shape = node.operands[0].shape
                stack.append((node.operands[0], (low.reshape(shape), high.reshape(shape))))
            elif node.kind == "subsref":
                index = np.ix_(*[expand_index(s) for s in node.parameters])
                whole = _full(node.operands[0].shape)
                np.maximum.at(whole[0], index, low)
                np.minimum.at(whole[1], index, high)
                stack.append((node.operands[0], whole))
            elif node.kind == "tprod":
                stack += self.learn_scaled(node, low, high)

    def learn_sum(
        self, node: Expression, low: np.ndarray, high: np.ndarray
    ) -> list[tuple[Expression, Range]]:
        for sign, (a, b) in ((1, (low, high)), (-1, (-high, -low))):
            key, constant = self.terms(node, sign)
            old = self.sums.get(key, _full(node.shape))
            self.sums[key] = np.maximum(old[0], a - constant), np.minimum(old[1], b - constant)
        found = []
        for i, (operand, sign) in enumerate(zip(node.operands, node.op_parameters)):
            if operand.shape != node.shape or not (operand.operands or operand.kind == "variable"):
                continue
            rest_low = rest_high = np.zeros(node.shape)
            for j, (other, s) in enumerate(zip(node.operands, node.op_parameters)):
                if j != i:
                    a, b = self.known.get(other.key) or _full(other.shape)
                    rest_low = rest_low + (a if s > 0 else -b)
                    rest_high = rest_high + (b if s > 0 else -a)
            ends = _clean(low - rest_high, high - rest_low, node.shape)
            if np.isfinite(ends[0]).any() or np.isfinite(ends[1]).any():
                found.append((operand, ends if sign > 0 else (-ends[1], -ends[0])))
        return found

    @staticmethod
    def learn_scaled(
        node: Expression, low: np.ndarray, high: np.ndarray
    ) -> list[tuple[Expression, Range]]:
        """What the bounds of a constant times an expression say of the expression."""
        varying = [i for i, o in enumerate(node.operands) if o.operands or o.kind == "variable"]
        if len(varying) != 1:
            return []
        (i,) = varying
        scales = [o for k, o in enumerate(node.operands) if k != i]
        labels = tuple(node.op_parameters[i])
        if labels != tuple(range(1, node.ndim + 1)) or any(o.shape for o in scales):
            return []
        scale = float(np.prod([float(evaluate(o)) for o in scales]))
        if scale == 0:
            return []
        ends = low / scale, high / scale
        return [(node.operands[i], ends if scale > 0 else ends[::-1])]


def _ranges_inside(
    nodes: Sequence[Expression],
    expressions: Sequence[Expression],
    variables: Sequence[Expression],
    inequalities: Sequence[Expression],
    matrix_inequalities: Sequence[Expression],
) -> _Ranges:
    """The ranges of the nodes of a problem at the points that satisfy its inequalities.

    Args:
        nodes (Sequence[Expression]): the nodes, each after its operands.
        expressions (Sequence[Expression]): as for :func:`unsafe_arguments`.
        variables (Sequence[Expression]): as for :func:`unsafe_arguments`.
        inequalities (Sequence[Expression]): as for :func:`unsafe_arguments`.
        matrix_inequalities (Sequence[Expression]): as for :func:`unsafe_arguments`.

    Returns:
        _Ranges: the ranges, in its attribute ``known``.
    """
    ranges = _Ranges(variables)
    # an inequality protects the functions in it: where it is NaN, the line search takes the point
    # as outside, and shortens the step
    protected = [
        n.operands[0] for n in _nodes([*inequalities, *matrix_inequalities]) if _restricted(n)
    ]
    protected += _declared([*expressions, *inequalities, *matrix_inequalities])
    with np.errstate(all="ignore"):
        for _ in range(2):  # the second time, with the bounds of the first
            ranges.compute(nodes)
            for expression in [*inequalities, *protected]:
                ranges.learn(expression, 0.0, np.inf)
            for matrix in matrix_inequalities:
                diagonal = np.where(np.eye(matrix.shape[0], dtype=bool), 0.0, -np.inf)
                ranges.learn(matrix, diagonal, np.inf)
        ranges.compute(nodes)
    return ranges


class NonnegativeExpressions:
    """Tells which expressions of a problem its inequalities keep nonnegative. The ranges are
    computed at the first question: most problems ask none.

    Attributes:
        problem (tuple[Sequence[Expression], ...]): the arguments of :func:`unsafe_arguments`.
        ranges (_Ranges | None): the ranges, once computed.
    """

    problem: tuple[Sequence[Expression], ...]
    ranges: _Ranges | None

    def __init__(
        self,
        expressions: Sequence[Expression],
        variables: Sequence[Expression],
        inequalities: Sequence[Expression],
        matrix_inequalities: Sequence[Expression] = (),
    ) -> None:
        self.problem = (expressions, variables, inequalities, matrix_inequalities)
        self.ranges = None

    def __call__(self, expression: Expression) -> bool:
        """Whether every entry of an expression in the problem is nonnegative."""
        if self.ranges is None:
            expressions, _, inequalities, matrix_inequalities = self.problem
            nodes = _nodes([*expressions, *inequalities, *matrix_inequalities])
            self.ranges = _ranges_inside(nodes, *self.problem)
        return bool((self.ranges.known[expression.key][0] >= 0).all())


def unsafe_arguments(
    expressions: Sequence[Expression],
    variables: Sequence[Expression],
    inequalities: Sequence[Expression],
    matrix_inequalities: Sequence[Expression] = (),
) -> list[UnsafeArgument]:
    """The arguments of logarithms, square roots and powers that are not integers which the
    inequalities do not keep nonnegative.

    Args:
        expressions (Sequence[Expression]): the costs and the constraints of the problem.
        variables (Sequence[Expression]): the variables to optimize; the others are parameters.
        inequalities (Sequence[Expression]): expressions that the solver keeps positive.
        matrix_inequalities (Sequence[Expression]): matrices that it keeps positive definite.

    Returns:
        list[UnsafeArgument]: the arguments, without those that depend only on parameters.
    """
    nodes = _nodes([*expressions, *inequalities, *matrix_inequalities])
    restricted = [node for node in nodes if _restricted(node)]
    if not restricted:
        return []
    ranges = _ranges_inside(nodes, expressions, variables, inequalities, matrix_inequalities)
    found = []
    for node in restricted:
        argument = node.operands[0]
        low = ranges.known[argument.key][0]
        if (low >= -TOLERANCE).all():
            continue
        if not any(n.key in ranges.variables for n in _nodes([argument])):
            continue
        entries = [tuple(int(i) for i in index) for index in np.argwhere(low < -TOLERANCE)]
        found.append(UnsafeArgument(node.parameters[0], argument, entries))
    return found


def describe(expression: Expression) -> str:
    """A short text for an expression, close to how the user writes it."""
    text = _text(expression, 0)
    return text if len(text) <= MAX_TEXT else text[: MAX_TEXT - 3] + "..."


def _text(node: Expression, depth: int) -> str:
    kind = node.kind
    if kind == "variable":
        return node.name
    if depth > 6:
        return "..."
    inner = [_text(o, depth + 1) for o in node.operands]
    if kind == "constant" and node.shape == ():
        return f"{float(evaluate(node)):.4g}"
    if kind == "ones":
        return "1"
    if kind in ("reshape", "as_dense"):
        return inner[0]
    if kind == "subsref":
        indices = [np.asarray(expand_index(s)) for s in node.parameters]
        return f"{inner[0]}[{', '.join(str(int(i[0])) if len(i) == 1 else ':' for i in indices)}]"
    if kind == "plus":
        pairs = sorted(zip(inner, node.op_parameters), key=lambda pair: pair[1] < 0)
        text = "".join(f" {'+' if s > 0 else '-'} {t}" for t, s in pairs)
        return text[3:] if text.startswith(" + ") else text[1:]
    if kind == "tprod" and all(o.shape == () for o in node.operands):
        return "*".join(f"({t})" if " " in t else t for t in inner)
    if kind == "rdivide":
        return "/".join(f"({t})" if " " in t else t for t in inner)
    if kind == "componentwise":
        return f"{node.parameters[0]}({inner[0]})"
    return f"{kind}({', '.join(inner)})"
