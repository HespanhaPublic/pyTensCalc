"""The rules that simplify expressions, applied when each node of an expression is created.

All the rules of this module apply to **expressions**. The rules of the **e-graph** are in another
module, :mod:`pytenscalc.codegen.core.rewrites`. They differ in when they run and in what happens to
the original form:

==================  ===================================  =======================================
question            expression rules (this module)       e-graph rules (``codegen.core.rewrites``)
==================  ===================================  =======================================
when they run       as the user's code, the derivatives  once for each computation, just before
                    and the solvers build expressions    its code is generated
what they do        replace a node by a simpler one:     add equal forms next to the original;
                    the original form is never created   the cheapest combination is kept
suited for          forms that are always better, such   forms that are better only sometimes,
                    as ``x + 0 = x``                     such as ``a @ x + b @ x = (a + b) @ x``
table of the rules  :data:`EXPRESSION_RULES`             ``RULES``
can be turned off   no                                   yes, with the option ``rewrite_rules``
==================  ===================================  =======================================

The two meet in two places:

- most forms that an e-graph rule proposes are built with the usual functions (sums, slices,
  reshapes), so the rules of this module simplify them too. The products are the exception:
  :func:`sorted_product` creates them without these rules, which could undo the form proposed;
- when the chosen forms become expressions again, the rules of sums and products of this module run
  on the nodes whose operands changed.

The functions of the other modules (``tprod``, ``reshape``, ...) check their arguments, then create
their node with :func:`simplified`, which applies the rules of its kind, in order. A rule is a
function of a :class:`Candidate`, a node not created yet, and returns

- ``None`` when it does not apply;
- another candidate of the same kind, which goes on to the next rules;
- an :class:`~pytenscalc.symbolic.node.Expression` that takes the node's place, which ends the
  rules.

Two kinds of simplification stay in the functions that build the expressions: those that depend on
the values of a constant (:func:`~pytenscalc.symbolic.constructors.constant` gives zeros, ones and
identities), and those of functions made of several nodes, which choose among them (``power``,
``norm`` and ``norm1``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

from .affine import AffineBlock
from .constructors import constant, eye, ones, zeros
from .node import Expression, ExpressionKey

Labels = tuple[int, ...]


class Candidate(NamedTuple):
    """A node that is not created yet: the arguments of
    :class:`~pytenscalc.symbolic.node.Expression`.

    Attributes:
        kind (str): type of operation.
        shape (Sequence[int]): shape of the result.
        parameters (Any): parameters of the operation.
        operands (Sequence[Expression]): the operands.
        op_parameters (Sequence[Any]): parameters of each operand.
    """

    kind: str
    shape: Sequence[int]
    parameters: Any
    operands: Sequence[Expression]
    op_parameters: Sequence[Any]


ExpressionRule = Callable[[Candidate], Candidate | Expression | None]


def simplified(
    kind: str,
    shape: Sequence[int],
    parameters: Any = None,
    operands: Sequence[Expression] = (),
    op_parameters: Sequence[Any] = (),
) -> Expression:
    """Create a node, or the simpler expression that the rules of its kind give.

    Args:
        kind (str): type of operation.
        shape (Sequence[int]): shape of the result.
        parameters (Any): parameters of the operation.
        operands (Sequence[Expression]): the operands.
        op_parameters (Sequence[Any]): parameters of each operand.

    Returns:
        Expression: the expression.
    """
    candidate = Candidate(kind, shape, parameters, operands, op_parameters)
    for rule in EXPRESSION_RULES.get(kind, ()):
        result = rule(candidate)
        if isinstance(result, Expression):
            return result
        if result is not None:
            candidate = result
    return Expression(
        kind, candidate.shape, candidate.parameters, candidate.operands, candidate.op_parameters
    )


# ----------------------------------------------------------------------
# Rules for several kinds
# ----------------------------------------------------------------------


def zero_operand(node: Candidate) -> Expression | None:
    """An operation whose result is zero when its last operand is (or its only one)."""
    return zeros(node.shape) if node.operands[-1].kind == "zeros" else None


def zero_numerator(node: Candidate) -> Expression | None:
    """``0 / y`` is 0."""
    return zeros(node.shape) if node.operands[0].kind == "zeros" else None


def ones_operand(node: Candidate) -> Expression | None:
    """An operation that only moves or repeats entries gives ones from ones."""
    return ones(node.shape) if node.operands[0].kind == "ones" else None


# ----------------------------------------------------------------------
# Sums: the operands' parameters are their signs, +1 or -1
# ----------------------------------------------------------------------


def merge_sums(node: Candidate) -> Candidate:
    """``(a + b) - (c - d)`` is ``a + b - c + d``, and the zeros are dropped."""
    terms: list[Expression] = []
    signs: list[int] = []
    for term, sign in zip(node.operands, node.op_parameters):
        if term.kind == "zeros":
            continue
        if term.kind == "plus":
            terms.extend(term.operands)
            signs.extend(sign * inner for inner in term.op_parameters)
        else:
            terms.append(term)
            signs.append(sign)
    return node._replace(operands=terms, op_parameters=signs)


def cancel_opposite_terms(node: Candidate) -> Candidate | None:
    """``a + b - a`` is ``b``: remove the pairs of equal terms with opposite signs."""
    flat = list(zip(node.operands, node.op_parameters))
    subtracted = {term.structural_hash for term, sign in flat if sign < 0}
    # the usual sum has nothing to cancel: this test keeps the build of long sums fast
    if not any(term.structural_hash in subtracted for term, sign in flat if sign > 0):
        return None
    surplus: dict[ExpressionKey, int] = {}  # of each term, those added less those subtracted
    for term, sign in flat:
        surplus[term.key] = surplus.get(term.key, 0) + sign
    kept: list[tuple[Expression, int]] = []
    for term, sign in flat:
        if surplus[term.key] * sign > 0:
            surplus[term.key] -= sign
            kept.append((term, sign))
    return node._replace(
        operands=[term for term, _ in kept], op_parameters=[sign for _, sign in kept]
    )


def sum_of_one_term(node: Candidate) -> Expression | None:
    """A sum with no terms is zero, and one with a single positive term is that term."""
    if not node.operands:
        return zeros(node.shape)
    if len(node.operands) == 1 and node.op_parameters[0] > 0:
        return node.operands[0]
    return None


def sort_terms(node: Candidate) -> Candidate:
    """Positive terms before negative ones, then by hash: the same sum written in two orders
    gives the same node."""
    flat = sorted(
        zip(node.operands, node.op_parameters),
        key=lambda pair: (-pair[1], pair[0].order_hash, pair[0].structural_hash),
    )
    return node._replace(
        operands=[term for term, _ in flat], op_parameters=[sign for _, sign in flat]
    )


# ----------------------------------------------------------------------
# Tensor products (port of ``@Tcalculus/tprod_simplify.m``): the parameters are the lengths of the
# sums, and the operands' parameters are their labels (see the module ``tprod``)
# ----------------------------------------------------------------------


def absorb_transposes(node: Candidate) -> Candidate | None:
    """A transposed factor is the factor with its labels exchanged."""
    if not any(operand.kind == "ctranspose" for operand in node.operands):
        return None
    operands = list(node.operands)
    labels = list(node.op_parameters)
    for i, operand in enumerate(operands):
        if operand.kind == "ctranspose":
            operands[i] = operand.operands[0]
            labels[i] = labels[i][::-1]
    return node._replace(operands=operands, op_parameters=labels)


def zero_factor(node: Candidate) -> Expression | None:
    """A product with a factor zero is zero."""
    if any(operand.kind == "zeros" for operand in node.operands):
        return zeros(node.shape)
    return None


def identity_factors(node: Candidate) -> Candidate | None:
    """``I @ a`` is ``a``: remove the identities by merging the labels of their dimensions."""
    if not any(operand.kind == "eye" for operand in node.operands):
        return None
    operands = list(node.operands)
    labels = [list(operand_labels) for operand_labels in node.op_parameters]
    sums = list(node.parameters)
    i = 0
    while i < len(operands):
        operand = operands[i]
        restart = False
        if operand.kind == "eye":
            eye_shape = list(operand.shape)
            n = len(eye_shape)
            for j1 in range(n):
                j2 = (j1 + n // 2) % n
                label1 = labels[i][j1]
                label2 = labels[i][j2]
                if label1 >= label2:
                    continue
                if label1 < 0:
                    # one summation disappears; a ones operand keeps the dimension of label2 if
                    # no other operand uses it (removed by the next rule when possible)
                    operands.append(ones((sums[-label1 - 1],)))
                    labels.append([label2])
                    _replace_label(labels, label1, label2)
                    for label in range(label1 - 1, -len(sums) - 1, -1):
                        _replace_label(labels, label, label + 1)
                    del sums[-label1 - 1]
                    for j in sorted((j1, j2), reverse=True):
                        del eye_shape[j]
                        del labels[i][j]
                    operands[i] = eye(eye_shape) if eye_shape else ones(())
                    restart = True
                    break
                # both labels positive: elsewhere use label1 for label2, the eye keeps label2
                _replace_label(labels, label2, label1)
                labels[i][j2] = label2
        if not restart:
            i += 1
    return node._replace(operands=operands, op_parameters=labels, parameters=sums)


def ones_factors(node: Candidate) -> Candidate | Expression:
    """Remove the factors of ones: a dimension that no other factor uses becomes a constant factor
    (when it is summed) or copies of the product of the others (a dimension of the result)."""
    from .shaping import repmat, reshape

    operands = list(node.operands)
    labels = [list(operand_labels) for operand_labels in node.op_parameters]
    shape = list(node.shape)
    factor = 1
    repetitions: dict[int, int] = {}
    for i in range(len(operands) - 1, -1, -1):
        if operands[i].kind != "ones":
            continue
        ones_shape = operands[i].shape
        for j in range(len(labels[i]) - 1, -1, -1):
            label = labels[i][j]
            # (unlike TensCalc, ones already removed do not count, so the product of two ones
            # sharing a summation keeps its factor)
            appears = any(label in labels[l] for l in range(len(operands)) if l != i)
            if not appears:
                if label < 0:
                    factor *= ones_shape[j]
                else:
                    repetitions[label] = ones_shape[j]
        del operands[i]
        del labels[i]
    # (unlike TensCalc, summations that no operand uses anymore are removed)
    sums = _remove_unused_sums(labels, list(node.parameters))
    if factor != 1:
        operands.append(constant(float(factor)))
        labels.append([])
    if not repetitions:
        return node._replace(operands=operands, op_parameters=labels, parameters=sums)
    repeated = sorted(repetitions)
    reshaped = list(shape)
    for k in reversed(repeated):
        for label in range(k + 1, len(shape) + 1):
            _replace_label(labels, label, label - 1)
        del shape[k - 1]
        reshaped[k - 1] = 1
    inner = simplified("tprod", shape, sums, operands, labels) if operands else ones(shape)
    inner = reshape(inner, reshaped)
    return repmat(inner, [repetitions.get(k, 1) for k in range(1, len(reshaped) + 1)])


def product_of_one_factor(node: Candidate) -> Expression | None:
    """A product with no factors is ones, and one with a single factor, whose dimensions stay in
    their order, is that factor."""
    if not node.operands:
        return ones(node.shape)
    if len(node.operands) == 1 and not node.parameters:
        labels = list(node.op_parameters[0])
        if labels == list(range(1, len(labels) + 1)):
            return node.operands[0]
    return None


def separate_sums(node: Candidate) -> Candidate | None:
    """``sum_k a b_k c_k`` is ``a sum_k b_k c_k``: the factors without summed dimensions multiply an
    inner product, which has the sums (TensCalc's "unflatten")."""
    no_sums = [all(label > 0 for label in labels) for labels in node.op_parameters]
    if not any(no_sums) or all(no_sums):
        return None
    pairs = list(zip(node.operands, node.op_parameters, no_sums))
    outer_operands = [operand for operand, _, flag in pairs if flag]
    outer_labels = [labels for _, labels, flag in pairs if flag]
    inner_operands = [operand for operand, _, flag in pairs if not flag]
    inner_labels = [list(labels) for _, labels, flag in pairs if not flag]
    used = sorted({label for labels in inner_labels for label in labels if label > 0})
    renumber = {old: new for new, old in enumerate(used, start=1)}
    for labels in inner_labels:
        for j, label in enumerate(labels):
            if label > 0:
                labels[j] = renumber[label]
    inner_shape = [node.shape[old - 1] for old in used]
    inner = sorted_product(inner_operands, inner_labels, inner_shape, node.parameters)
    return node._replace(
        operands=[*outer_operands, inner], op_parameters=[*outer_labels, used], parameters=[]
    )


def sort_factors(node: Candidate) -> Candidate:
    """The factors in canonical order: the same product written in two orders gives the same
    node."""
    operands, labels = _sort_operands(node.operands, node.op_parameters)
    return node._replace(operands=operands, op_parameters=labels, parameters=tuple(node.parameters))


# ----------------------------------------------------------------------
# Shapes
# ----------------------------------------------------------------------


def reshape_of_reshape(node: Candidate) -> Candidate | None:
    """Of nested reshapes, only the last one counts."""
    x = node.operands[0]
    return node._replace(operands=x.operands) if x.kind == "reshape" else None


def same_shape(node: Candidate) -> Expression | None:
    """A reshape to the same shape changes nothing."""
    x = node.operands[0]
    return x if x.shape == tuple(node.shape) else None


def whole_tensor(node: Candidate) -> Expression | None:
    """Taking every entry, in order, changes nothing (the parameters of a ``subsref`` are its
    subscripts along each dimension)."""
    x = node.operands[0]
    if all(sub == AffineBlock.run(0, 1, n) for sub, n in zip(node.parameters, x.shape)):
        return x
    return None


def concatenation_of_one(node: Candidate) -> Expression | None:
    """The concatenation of a single tensor is that tensor."""
    return node.operands[0] if len(node.operands) == 1 else None


def concatenation_of_equal_entries(node: Candidate) -> Expression | None:
    """The concatenation of zeros is zeros, and that of ones is ones."""
    kinds = {operand.kind for operand in node.operands}
    if kinds == {"zeros"}:
        return zeros(node.shape)
    if kinds == {"ones"}:
        return ones(node.shape)
    return None


def transpose_of_transpose(node: Candidate) -> Expression | None:
    """``A.T.T`` is ``A``."""
    x = node.operands[0]
    return x.operands[0] if x.kind == "ctranspose" else None


def transpose_of_identity(node: Candidate) -> Expression | None:
    """The transpose of an identity matrix is itself."""
    x = node.operands[0]
    return x if x.kind == "eye" else None


def dense_of_dense(node: Candidate) -> Expression | None:
    """A tensor already marked to be stored dense needs no second mark."""
    x = node.operands[0]
    return x if x.kind == "as_dense" else None


# ----------------------------------------------------------------------
# The table of the rules
# ----------------------------------------------------------------------

# the rules of each kind of node, in the order in which they run; the later ones of a tprod count on
# the earlier ones (such as the ones that identity_factors leaves)
EXPRESSION_RULES: dict[str, tuple[ExpressionRule, ...]] = {
    "plus": (merge_sums, cancel_opposite_terms, sum_of_one_term, sort_terms),
    "tprod": (
        absorb_transposes,
        zero_factor,
        identity_factors,
        ones_factors,
        product_of_one_factor,
        separate_sums,
        sort_factors,
    ),
    "rdivide": (zero_numerator,),
    "mrdivide": (zero_numerator,),
    "solve": (zero_operand,),
    "where": (zero_operand,),
    "sum_squares": (zero_operand,),
    "norminf": (zero_operand,),
    "reshape": (reshape_of_reshape, zero_operand, ones_operand, same_shape),
    "subsref": (zero_operand, ones_operand, whole_tensor),
    "vec2tensor": (zero_operand,),
    "cat": (concatenation_of_one, concatenation_of_equal_entries),
    "ctranspose": (transpose_of_transpose, transpose_of_identity, zero_operand, ones_operand),
    "as_dense": (dense_of_dense,),
}


# ----------------------------------------------------------------------
# Functions used by the rules of products (not rules themselves)
# ----------------------------------------------------------------------

# order of operands in a tprod: eye, ones, constants, other operations, variables
_OPERAND_PRIORITY: dict[str, int] = {"eye": 1, "ones": 2, "constant": 3, "variable": 10}


def _sort_operands(
    operands: Sequence[Expression], labels: Sequence[Sequence[int]]
) -> tuple[list[Expression], list[Labels]]:
    """Sort the operands of a tprod in a canonical order (``Tcalculus.tprod_sort_operands``).

    Args:
        operands (Sequence[Expression]): the operands.
        labels (Sequence[Sequence[int]]): their labels.

    Returns:
        tuple[list[Expression], list[Labels]]: sorted operands and labels.
    """
    order = sorted(
        range(len(operands)),
        key=lambda i: (
            _OPERAND_PRIORITY.get(operands[i].kind, 5),
            operands[i].order_hash,
            tuple(labels[i]),
            operands[i].structural_hash,
        ),
    )
    return [operands[i] for i in order], [tuple(labels[i]) for i in order]


def sorted_product(
    operands: Sequence[Expression],
    labels: Sequence[Sequence[int]],
    shape: Sequence[int],
    sums: Sequence[int],
) -> Expression:
    """Create a tprod node with its operands in canonical order, and no other simplification.

    The e-graph's rules also use it, for the products that they propose.

    Args:
        operands (Sequence[Expression]): operands.
        labels (Sequence[Sequence[int]]): labels.
        shape (Sequence[int]): shape of the result.
        sums (Sequence[int]): lengths of the sums.

    Returns:
        Expression: the node.
    """
    sorted_operands, sorted_labels = _sort_operands(operands, labels)
    return Expression("tprod", shape, tuple(sums), sorted_operands, sorted_labels)


def _replace_label(labels: list[list[int]], old: int, new: int) -> None:
    """Replace a label in every operand (in place)."""
    for operand_labels in labels:
        for j, label in enumerate(operand_labels):
            if label == old:
                operand_labels[j] = new


def _remove_unused_sums(labels: list[list[int]], sums: list[int]) -> list[int]:
    """Renumber the summations, dropping those no operand uses (in place for labels).

    Args:
        labels (list[list[int]]): labels of the operands.
        sums (list[int]): lengths of the sums.

    Returns:
        list[int]: lengths of the remaining sums.
    """
    used = sorted({-label for operand_labels in labels for label in operand_labels if label < 0})
    renumber = {old: new for new, old in enumerate(used, start=1)}
    for operand_labels in labels:
        for j, label in enumerate(operand_labels):
            if label < 0:
                operand_labels[j] = -renumber[-label]
    return [sums[old - 1] for old in used]
