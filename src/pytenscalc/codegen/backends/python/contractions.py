"""Rewrite of the products that reduce tensors of more than 2 dimensions to matrices, for the SciPy
format (:class:`formats.ScipyFormat`), which stores those tensors dense.

The Hessians of the solvers are built as tensors of 3 dimensions (the derivative of a Jacobian),
sums and concatenations of them, and only then contracted with the multipliers or the weights of a
cost: ``sum_a w_a (P_ab Q_ac)`` forms the ``(T, n, n)`` tensor ``P_ab Q_ac`` first. Dense, that
tensor dominates a solve (49 million entries for ``mpc_quadcopter`` at T = 100). The rewrite
expands each such product into a signed sum of flat products of the operands of its tprods, sums
and concatenations, and computes each flat product as a chain of products of two operands (in the
order that keeps the intermediate results smallest), with the tensors of more than 2 dimensions
that are reshapes of matrices replaced by those matrices: ``sum_a w_a P_ab Q_ac`` becomes
``P' diag(w) Q``, a product of sparse matrices.

The rewrite changes the order of the operations, and so the rounding; the other formats keep the
graph as it is.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace

from ....symbolic.affine import expand_index
from ....symbolic.arithmetic import _plus, rdivide
from ....symbolic.constructors import constant, ones
from ....symbolic.node import Expression, ExpressionKey
from ....symbolic.shaping import reshape, subsref
from ....symbolic.tprod import expand_factor, tprod
from ...core.computation import Computation

# most expansion steps for one product (the MPC problems need at most 15)
_MAX_EXPANSIONS = 10_000


@dataclass
class _Term:
    """One flat product of a signed sum: ``sign * tprod(operands, labels)`` with summations of
    lengths ``sums`` (label ``-k`` sums over ``sums[k - 1]``).

    Attributes:
        sign (int): +1 or -1.
        operands (list[Expression]): the factors.
        labels (list[list[int]]): their labels (TensCalc's convention, as :func:`tprod`).
        sums (list[int]): lengths of the summations; some may no longer be used.
        merged (frozenset[int]): summations made by merging dimensions (:func:`_merge_reshape`),
            which :func:`_split_reshape` does not split again (the two would undo each other).
    """

    sign: int
    operands: list[Expression]
    labels: list[list[int]]
    sums: list[int]
    merged: frozenset[int] = frozenset()


def rewrite_contractions(code: Computation) -> Computation:
    """A copy of the declarations whose expressions contract no tensor of more than 2 dimensions
    to a matrix or a vector (see the module docstring).

    Args:
        code (Computation): the declarations.

    Returns:
        Computation: the declarations with the rewritten expressions (``code`` itself when nothing
        changes).
    """
    memo: dict[ExpressionKey, Expression] = {}
    gets = [replace(d, expressions=[_rewrite(e, memo) for e in d.expressions]) for d in code.gets]
    copies = [replace(d, sources=[_rewrite(e, memo) for e in d.sources]) for d in code.copies]
    if all(new.key == old for new, old in zip(memo.values(), memo)):
        return code
    rewritten = Computation(code.precision)
    rewritten.sets = list(code.sets)
    rewritten.gets = gets
    rewritten.copies = copies
    rewritten.rewrite_rules = code.rewrite_rules
    rewritten.rewrite_rounds = code.rewrite_rounds
    rewritten.rewrite_objective = code.rewrite_objective
    return rewritten


def _rewrite(root: Expression, memo: dict[ExpressionKey, Expression]) -> Expression:
    """Rewrite an expression, operands first (iteratively: the graphs are deep).

    Args:
        root (Expression): the expression.
        memo (dict[ExpressionKey, Expression]): rewritten nodes, by the key of the original.

    Returns:
        Expression: the rewritten expression.
    """
    stack: list[tuple[Expression, bool]] = [(root, False)]
    while stack:
        node, expanded = stack.pop()
        key = node.key
        if key in memo:
            continue
        if not expanded:
            stack.append((node, True))
            stack.extend((op, False) for op in node.operands if op.key not in memo)
            continue
        operands = [memo[op.key] for op in node.operands]
        if any(new is not old for new, old in zip(operands, node.operands)):
            node = Expression(node.kind, node.shape, node.parameters, operands, node.op_parameters)
        if node.kind == "tprod" and node.ndim <= 2 and any(op.ndim > 2 for op in operands):
            node = _expand_tprod(node)
        memo[key] = node
    return memo[root.key]


def _expand_tprod(node: Expression) -> Expression:
    """A tprod with a result of at most 2 dimensions as a signed sum of chains of products.

    Args:
        node (Expression): the tprod.

    Returns:
        Expression: the same value, or ``node`` itself when no operand can be expanded (or the
        expansion takes more than ``_MAX_EXPANSIONS`` steps, a safeguard against rules that would
        undo each other).
    """
    shape = list(node.shape)
    start = _Term(
        1, list(node.operands), [list(b) for b in node.op_parameters], list(node.parameters)
    )
    pending = [start]
    done: list[_Term] = []
    steps = 0
    while pending:
        steps += 1
        if steps > _MAX_EXPANSIONS:
            return node
        term = pending.pop()
        expanded = _expand_once(term)
        if expanded is None:
            done.append(term)
        else:
            pending.extend(expanded)
    if steps == len(done):  # no expansion
        return node
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        products = [(_chain(term, shape), term.sign) for term in done]
    return _plus(products, tuple(shape))


def _expand_once(term: _Term) -> list[_Term] | None:
    """Apply one expansion to an operand of more than 2 dimensions of a term.

    Args:
        term (_Term): the term.

    Returns:
        list[_Term] | None: the terms whose sum is ``term``, or None when no rule applies.
    """
    for i, operand in enumerate(term.operands):
        if operand.ndim <= 2:
            continue
        labels = term.labels[i]
        if operand.kind == "zeros":
            return []
        if operand.kind == "tprod":
            operands, labels_, sums = expand_factor(term.operands, term.labels, term.sums, i)
            return [_Term(term.sign, operands, [list(b) for b in labels_], sums, term.merged)]
        if operand.kind == "plus":
            terms = []
            for piece, sign in zip(operand.operands, operand.op_parameters):
                operands = list(term.operands)
                operands[i] = piece
                terms.append(_Term(term.sign * sign, operands, term.labels, term.sums, term.merged))
            return terms
        if operand.kind == "rdivide" and operand.operands[1].ndim == 0:
            # x / s with a scalar s: the product of x and 1 / s
            numerator, denominator = operand.operands
            operands = list(term.operands)
            operands[i] = numerator
            operands.append(rdivide(1.0, denominator))
            labels_ = [*term.labels, []]
            return [_Term(term.sign, operands, labels_, term.sums, term.merged)]
        single = _drop_singleton_sums(term, i)
        if single is not None:
            return [single]
        if operand.kind == "cat":
            label = labels[operand.parameters]
            if label < 0 and labels.count(label) == 1:
                return _split_cat(term, i)
        if operand.kind == "reshape":
            merged = _merge_reshape(term, i)
            if merged is None:
                merged = _split_reshape(term, i)
            if merged is not None:
                return [merged]
        if operand.kind == "subsref" and operand.operands[0].kind == "reshape":
            moved = _subsref_before_reshape(operand)
            if moved is not None:
                operands = list(term.operands)
                operands[i] = moved
                return [_Term(term.sign, operands, term.labels, term.sums, term.merged)]
    return None


def _subsref_before_reshape(x: Expression) -> Expression | None:
    """``subsref(reshape(y))`` as ``reshape(subsref(y))``, when the reshape only splits
    dimensions, so that the reshape can then be merged (:func:`_merge_reshape`).

    Args:
        x (Expression): the subsref.

    Returns:
        Expression | None: the same value, or None when the reshape is not of that form.
    """
    import numpy as np

    reshaped = x.operands[0]
    original = reshaped.operands[0]
    groups = _split_groups(original.shape, reshaped.shape)
    if groups is None:
        return None
    subscripts = [expand_index(sub) for sub in x.parameters]
    merged = []
    for group in groups[: original.ndim]:
        index = np.zeros((), dtype=np.int64)
        for j in group:
            index = (index[..., None] * reshaped.shape[j] + subscripts[j]).reshape(-1)
        merged.append(index.reshape(-1).tolist())
    if any(len(subscripts[group[0]]) != 1 for group in groups[original.ndim :]):
        return None
    return reshape(subsref(original, merged), x.shape)


def _label_positions(labels: list[int], label: int) -> list[int]:
    return [j for j, b in enumerate(labels) if b == label]


def _drop_singleton_sums(term: _Term, i: int) -> _Term | None:
    """Remove the summations of length 1 of operand ``i`` from every operand (by reshapes).

    Returns:
        _Term | None: the new term, or None when operand ``i`` has no such summation.
    """
    singles = {b for b, n in zip(term.labels[i], term.operands[i].shape) if b < 0 and n == 1}
    if not singles:
        return None
    operands = []
    labels = []
    for operand, operand_labels in zip(term.operands, term.labels):
        if singles & set(operand_labels):
            keep = [j for j, b in enumerate(operand_labels) if b not in singles]
            operand = reshape(operand, tuple(operand.shape[j] for j in keep))
            operand_labels = [operand_labels[j] for j in keep]
        operands.append(operand)
        labels.append(list(operand_labels))
    return _Term(term.sign, operands, labels, term.sums, term.merged)


def _split_cat(term: _Term, i: int) -> list[_Term]:
    """Split a summation over a concatenation into the sums over its pieces, the other operands
    restricted to the subscripts of each piece."""
    operand = term.operands[i]
    axis = operand.parameters
    label = term.labels[i][axis]
    terms = []
    start = 0
    for piece in operand.operands:
        stop = start + piece.shape[axis]
        operands = []
        for k, (other, other_labels) in enumerate(zip(term.operands, term.labels)):
            if k == i:
                operands.append(piece)
                continue
            for j in _label_positions(other_labels, label):
                other = _take(other, j, start, stop)
            operands.append(other)
        sums = list(term.sums)
        sums[-label - 1] = stop - start
        terms.append(_Term(term.sign, operands, term.labels, sums, term.merged))
        start = stop
    return terms


def _take(x: Expression, axis: int, start: int, stop: int) -> Expression:
    """The entries ``start:stop`` of ``x`` along a dimension, through concatenations, sums and
    products, so that the pieces of a concatenation are found again.

    Args:
        x (Expression): the tensor.
        axis (int): the dimension.
        start (int): first subscript.
        stop (int): one past the last subscript.

    Returns:
        Expression: the subtensor.
    """
    if start == 0 and stop == x.shape[axis]:
        return x
    if x.kind == "cat" and x.parameters == axis:
        offset = 0
        for piece in x.operands:
            end = offset + piece.shape[axis]
            if offset <= start and stop <= end:
                return _take(piece, axis, start - offset, stop - offset)
            offset = end
    if x.kind == "plus":
        pieces = [
            (_take(op, axis, start, stop), sign) for op, sign in zip(x.operands, x.op_parameters)
        ]
        shape = list(x.shape)
        shape[axis] = stop - start
        return _plus(pieces, tuple(shape))
    if x.kind == "tprod":
        arguments = []
        for operand, labels in zip(x.operands, x.op_parameters):
            for j in _label_positions(list(labels), axis + 1):
                operand = _take(operand, j, start, stop)
            arguments += [operand, labels]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return tprod(*arguments)
    subscripts = [range(n) for n in x.shape]
    subscripts[axis] = range(start, stop)
    return subsref(x, subscripts)


def _merge_reshape(term: _Term, i: int) -> _Term | None:
    """Replace an operand that is a reshape of a tensor of fewer dimensions by that tensor, when
    the reshape only splits dimensions, each into dimensions with distinct labels of which at most
    one is a dimension of the result. The labels of each split dimension become one summation;
    the other operands that use its summations are broadcast to all its labels (with ``ones``)
    and reshaped to it; a label of the result among them is recovered by a constant sparse matrix
    of zeros and ones (``E[p, g] = 1`` when the merged subscript ``g`` has the subscript ``p``).

    Returns:
        _Term | None: the new term, or None when the reshape is not of that form.
    """
    operand = term.operands[i]
    labels = term.labels[i]
    original = operand.operands[0]
    groups = _split_groups(original.shape, operand.shape)
    if groups is None:
        return None
    merge = [group for group in groups if len(group) > 1]
    if not merge:
        return None
    for group in merge:
        group_labels = [labels[j] for j in group]
        if any(labels.count(b) > 1 for b in group_labels):
            return None
        if sum(b > 0 for b in group_labels) > 1:
            return None
    sums = list(term.sums)
    operands = list(term.operands)
    all_labels = [list(b) for b in term.labels]
    merged_labels = []
    for group in merge:
        group_labels = [labels[j] for j in group]
        sizes = [operand.shape[j] for j in group]
        sums.append(_product(sizes))
        new_label = -len(sums)
        merged_labels.append(new_label)
        summed = {b for b in group_labels if b < 0}
        for k in range(len(operands)):
            if k == i or not summed & set(all_labels[k]):
                continue
            if any(all_labels[k].count(b) > 1 for b in group_labels):
                return None
            operands[k], all_labels[k] = _merge_labels(
                operands[k], all_labels[k], group_labels, sizes, new_label
            )
        for position, b in enumerate(group_labels):
            if b > 0:
                operands.append(_selection(sizes, position))
                all_labels.append([b, new_label])
    operands[i] = original
    new_labels = []
    for j, b in enumerate(labels):
        group = next(g for g in groups if j in g)
        if len(group) == 1:
            new_labels.append(b)
        elif j == group[0]:
            new_labels.append(merged_labels[merge.index(group)])
    all_labels[i] = new_labels
    return _Term(term.sign, operands, all_labels, sums, term.merged | set(merged_labels))


def _split_reshape(term: _Term, i: int) -> _Term | None:
    """Replace an operand that is a reshape merging dimensions of a tensor by that tensor, when
    each merged dimension is a summation used once by every operand: the summation becomes one
    per dimension of the tensor, and the other operands that use it are reshaped to match.

    Returns:
        _Term | None: the new term, or None when the reshape is not of that form.
    """
    operand = term.operands[i]
    labels = term.labels[i]
    original = operand.operands[0]
    groups = _split_groups(operand.shape, original.shape)
    if groups is None or original.ndim <= operand.ndim:
        return None
    sums = list(term.sums)
    split: dict[int, list[int]] = {}  # merged label -> its new labels
    for j, group in enumerate(groups[: operand.ndim]):
        if len(group) == 1:
            continue
        label = labels[j]
        if label > 0 or label in term.merged or any(b.count(label) > 1 for b in term.labels):
            return None
        split[label] = []
        for k in group:
            sums.append(original.shape[k])
            split[label].append(-len(sums))
    if not split or len(groups) > operand.ndim:
        return None
    operands = list(term.operands)
    all_labels = [list(b) for b in term.labels]
    for k, (other, other_labels) in enumerate(zip(term.operands, term.labels)):
        if k == i or not set(split) & set(other_labels):
            continue
        shape: list[int] = []
        new_labels: list[int] = []
        for n, b in zip(other.shape, other_labels):
            if b in split:
                shape += [sums[-c - 1] for c in split[b]]
                new_labels += split[b]
            else:
                shape.append(n)
                new_labels.append(b)
        operands[k] = reshape(other, tuple(shape))
        all_labels[k] = new_labels
    operands[i] = original
    all_labels[i] = [c for b in labels for c in split.get(b, [b])]
    return _Term(term.sign, operands, all_labels, sums, term.merged)


def _selection(sizes: list[int], position: int) -> Expression:
    """Constant sparse matrix ``E`` with ``E[p, g] = 1`` when the subscript ``g`` of the row-major
    merge of dimensions of lengths ``sizes`` has ``p`` at ``position``.

    Returns:
        Expression: the constant; shape: (sizes[position], product of sizes).
    """
    import numpy as np
    import scipy.sparse as sp

    columns = np.arange(_product(sizes))
    rows = np.unravel_index(columns, sizes)[position]
    matrix = sp.csr_array(
        (np.ones(columns.size), (rows, columns)), shape=(sizes[position], columns.size)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return constant(matrix)


def _merge_labels(
    operand: Expression,
    labels: list[int],
    group_labels: list[int],
    sizes: list[int],
    new_label: int,
) -> tuple[Expression, list[int]]:
    """Broadcast an operand to all the labels of a group and merge them into one dimension.

    Args:
        operand (Expression): the operand.
        labels (list[int]): its labels, each of the group's at most once.
        group_labels (list[int]): the labels to merge, in row-major order.
        sizes (list[int]): their lengths.
        new_label (int): the label of the merged dimension.

    Returns:
        tuple[Expression, list[int]]: the new operand (the merged dimension first, then the other
        dimensions in their order) and its labels.
    """
    rest = [j for j, b in enumerate(labels) if b not in group_labels]
    # positions in the new tensor: those of the group, then the other dimensions
    target = {b: k + 1 for k, b in enumerate(group_labels)}
    operand_labels = [
        len(group_labels) + rest.index(j) + 1 if j in rest else target[b]
        for j, b in enumerate(labels)
    ]
    arguments = [operand, operand_labels]
    missing = [b for b in group_labels if b not in labels]
    if missing:
        missing_shape = tuple(sizes[group_labels.index(b)] for b in missing)
        arguments += [ones(missing_shape), [target[b] for b in missing]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        broadcast = tprod(*arguments)  # shape: group's sizes, then the other dimensions
    other_shape = tuple(operand.shape[j] for j in rest)
    merged = reshape(broadcast, (_product(sizes),) + other_shape)
    return merged, [new_label] + [labels[j] for j in rest]


def _split_groups(small: tuple[int, ...], large: tuple[int, ...]) -> list[list[int]] | None:
    """The dimensions of ``large`` that each dimension of ``small`` splits into, when a row-major
    reshape from ``small`` to ``large`` only splits dimensions (each group's lengths multiply to
    the length it comes from; dimensions of length 1 of ``large`` stay alone when they can).

    Returns:
        list[list[int]] | None: the groups of dimensions of ``large``, one per dimension of
        ``small`` (and alone for extra dimensions of length 1), or None.
    """
    groups: list[list[int]] = []
    j = 0
    for n in small:
        group = []
        size = 1
        while j < len(large) and (size < n or not group):
            group.append(j)
            size *= large[j]
            j += 1
        if size != n:
            return None
        groups.append(group)
    while j < len(large):
        if large[j] != 1:
            return None
        groups.append([j])
        j += 1
    return groups


def _product(sizes: list[int]) -> int:
    result = 1
    for n in sizes:
        result *= n
    return result


def _chain(term: _Term, shape: list[int]) -> Expression:
    """A flat product as a chain of products of two operands, contracting first the pair whose
    result is smallest (as ``np.einsum``'s greedy path), so that the intermediate results stay
    small and, when they are matrices, sparse.

    Args:
        term (_Term): the product (its sign is not applied).
        shape (list[int]): shape of the result.

    Returns:
        Expression: the product.
    """
    size: dict[int, int] = {k + 1: n for k, n in enumerate(shape)}
    size.update({-(k + 1): n for k, n in enumerate(term.sums)})
    operands = list(term.operands)
    labels = [list(b) for b in term.labels]
    result_labels = list(range(1, len(shape) + 1))

    def kept(pair: tuple[int, int]) -> list[int]:
        others = {b for k, b_list in enumerate(labels) if k not in pair for b in b_list}
        union: list[int] = []
        for k in pair:
            for b in labels[k]:
                if b not in union and (b > 0 or b in others):
                    union.append(b)
        return union

    while len(operands) > 1:
        best = None
        for a in range(len(operands)):
            for b in range(a + 1, len(operands)):
                keep = kept((a, b))
                cost = _product([size[label] for label in keep])
                if best is None or cost < best[0]:
                    best = (cost, a, b, keep)
        _, a, b, keep = best
        if len(operands) == 2:
            keep = result_labels
        product = _product_of(operands[a], labels[a], operands[b], labels[b], keep)
        for k in (b, a):
            del operands[k]
            del labels[k]
        operands.append(product)
        labels.append(keep)
    # a single operand: reorder, reduce or take diagonals
    final = _relabel([labels[0]], result_labels)
    return tprod(operands[0], final[0])


def _product_of(
    x: Expression, x_labels: list[int], y: Expression, y_labels: list[int], keep: list[int]
) -> Expression:
    """``tprod`` of two operands whose result has the dimensions ``keep`` (term labels), in that
    order, the other labels summed."""
    relabeled = _relabel([x_labels, y_labels], keep)
    return tprod(x, relabeled[0], y, relabeled[1])


def _relabel(labels: list[list[int]], keep: list[int]) -> list[list[int]]:
    """Labels of a tprod: ``keep[k]`` becomes ``k + 1``, the other labels the summations
    ``-1, -2, ...`` in order of appearance."""
    positions = {b: k + 1 for k, b in enumerate(keep)}
    summed: dict[int, int] = {}
    result = []
    for operand_labels in labels:
        new = []
        for b in operand_labels:
            if b in positions:
                new.append(positions[b])
            else:
                new.append(summed.setdefault(b, -(len(summed) + 1)))
        result.append(new)
    return result
