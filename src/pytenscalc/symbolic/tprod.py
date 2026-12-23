"""Tensor product ``tprod`` and its simplifications (port of ``@Tcalculus/tprod*.m``).

``tprod(A, a, B, b, ...)`` attaches a label to each dimension of each operand:

- a positive label ``k`` sends that dimension to dimension ``k`` (1-based) of the result; the
  positive labels used must be ``1, ..., n``;
- a negative label ``-k`` marks the ``k``-th summation; the negative labels used must be
  ``-1, ..., -m``;
- dimensions with the same label must have the same length; a label repeated within an operand takes
  its diagonal.

Examples: ``A @ x == tprod(A, (1, -1), x, (-1,))``, ``A.T == tprod(A, (2, 1))``,
``trace(A) == tprod(A, (-1, -1))``.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

from .constructors import as_expression, constant, eye, ones, zeros
from .node import Expression
from .shaping import repmat, reshape

Labels = tuple[int, ...]

# order of operands in a tprod: eye, ones, constants, other operations, variables
_OPERAND_PRIORITY: dict[str, int] = {"eye": 1, "ones": 2, "constant": 3, "variable": 10}


def _sort_operands(
    operands: list[Expression], labels: list[list[int]]
) -> tuple[list[Expression], list[Labels]]:
    """Sort the operands of a tprod in a canonical order (``Tcalculus.tprod_sort_operands``).

    Args:
        operands (list[Expression]): the operands.
        labels (list[list[int]]): their labels.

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


def _parse_arguments(
    arguments: Sequence[Any],
) -> tuple[list[int], list[int], list[Expression], list[list[int]]]:
    """Check the operands and labels of a tprod and compute the sizes of its dimensions and sums.

    Args:
        arguments (Sequence[Any]): ``A, a, B, b, ...``.

    Returns:
        tuple: shape of the result, lengths of the sums, operands, labels.
    """
    if len(arguments) % 2:
        raise ValueError("tprod needs an even number of arguments (operand, labels, ...)")
    if not arguments:
        raise ValueError("tprod needs at least one operand")
    result_shape: dict[int, int] = {}
    sum_sizes: dict[int, int] = {}
    operands: list[Expression] = []
    labels: list[list[int]] = []
    for k in range(0, len(arguments), 2):
        operand = as_expression(arguments[k])
        operand_labels = arguments[k + 1]
        if isinstance(operand_labels, int):
            operand_labels = (operand_labels,)
        operand_labels = [int(label) for label in operand_labels]
        if len(operand_labels) != operand.ndim:
            raise ValueError(
                f"tprod: operand {k // 2} has shape {operand.shape} but labels {operand_labels}"
            )
        for label, n in zip(operand_labels, operand.shape):
            if label == 0:
                raise ValueError("tprod labels cannot be 0")
            table = result_shape if label > 0 else sum_sizes
            if table.setdefault(abs(label), n) != n:
                raise ValueError(
                    f"tprod: label {label} used for dimensions of lengths {table[abs(label)]} and {n}"
                )
        operands.append(operand)
        labels.append(operand_labels)
    for table, name in ((result_shape, "positive"), (sum_sizes, "negative")):
        if sorted(table) != list(range(1, len(table) + 1)):
            raise ValueError(f"tprod: {name} labels must be consecutive, not {sorted(table)}")
    shape = [result_shape[k] for k in range(1, len(result_shape) + 1)]
    sums = [sum_sizes[k] for k in range(1, len(sum_sizes) + 1)]
    return shape, sums, operands, labels


def _flatten(
    operands: list[Expression], labels: list[list[int]], sums: list[int], k: int
) -> tuple[list[Expression], list[list[int]], list[int]]:
    """Replace a tprod operand by its own operands (associative rule).

    Args:
        operands (list[Expression]): the operands.
        labels (list[list[int]]): their labels.
        sums (list[int]): lengths of the sums.
        k (int): the operand to expand, of kind tprod.

    Returns:
        tuple: new operands, labels and sum lengths.
    """
    inner = operands[k]
    outer_labels = labels[k]
    sums = list(sums)
    new_operands = []
    new_labels = []
    offset = len(sums)
    sums.extend(inner.parameters)
    for operand, inner_labels in zip(inner.operands, inner.op_parameters):
        relabeled = []
        for label in inner_labels:
            if label > 0:
                relabeled.append(outer_labels[label - 1])
            else:
                relabeled.append(label - offset)
        new_operands.append(operand)
        new_labels.append(relabeled)
    operands = operands[:k] + operands[k + 1 :] + new_operands
    labels = labels[:k] + labels[k + 1 :] + new_labels
    return operands, labels, sums


def tprod(*arguments: Any, associate: bool = False) -> Expression:
    """Tensor product with summations (see the module docstring for the labels).

    Args:
        *arguments (Any): ``A, a, B, b, ...``: operands and their labels.
        associate (bool): expand operands that are themselves tprods (off by default, as in
            TensCalc, because it creates tprods with many operands). A tprod of a single tprod
            operand is always expanded, since that adds no operand.

    Returns:
        Expression: the product.
    """
    shape, sums, operands, labels = _parse_arguments(arguments)
    if any(n == 0 for n in sums):
        return zeros(shape)
    if len(operands) > 2:
        warnings.warn(
            "tprod with more than 2 factors is typically not computationally efficient",
            stacklevel=2,
        )
    # a tprod of one tprod (a sum, transpose or diagonal of a product) is that product with
    # relabeled dimensions: merging them never adds operands, and keeps a sum of a product from
    # building the product's larger tensor first (not in TensCalc's tprod_simplify.m)
    while len(operands) == 1 and operands[0].kind == "tprod":
        operands, labels, sums = _flatten(operands, labels, sums, 0)
    if associate:
        while True:
            nested = [i for i, operand in enumerate(operands) if operand.kind == "tprod"]
            if not nested:
                break
            operands, labels, sums = _flatten(operands, labels, sums, nested[0])
    return _simplify(operands, labels, shape, sums)


def _new_tprod(
    operands: list[Expression], labels: list[list[int]], shape: list[int], sums: list[int]
) -> Expression:
    """Create a tprod node with operands in canonical order (no simplification).

    Args:
        operands (list[Expression]): operands.
        labels (list[list[int]]): labels.
        shape (list[int]): shape of the result.
        sums (list[int]): lengths of the sums.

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


def _simplify(
    operands: list[Expression],
    labels: list[Labels] | list[list[int]],
    shape: list[int],
    sums: list[int],
) -> Expression:
    """Simplify and create a tprod (port of ``tprod_simplify.m``).

    1. absorb transposes into the labels;
    2. a zeros operand makes the result zero; remove eye operands by merging labels;
    3. remove ones operands (giving a constant factor or a repmat);
    4. return trivial products directly;
    5. "unflatten": operands without sums are multiplied by an inner tprod with the sums;
    6. sort the operands.

    Args:
        operands (list[Expression]): operands.
        labels (list[Labels] | list[list[int]]): their labels.
        shape (list[int]): shape of the result.
        sums (list[int]): lengths of the sums.

    Returns:
        Expression: the simplified product.
    """
    operands = list(operands)
    labels = [list(operand_labels) for operand_labels in labels]
    shape = list(shape)
    sums = list(sums)

    # 1. transposes: exchange labels
    for i, operand in enumerate(operands):
        if operand.kind == "ctranspose":
            operands[i] = operand.operands[0]
            labels[i] = labels[i][::-1]

    # 2. zeros and eye
    i = 0
    while i < len(operands):
        operand = operands[i]
        if operand.kind == "zeros":
            return zeros(shape)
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
                    # no other operand uses it (removed below when possible)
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

    # 3. ones: a dimension that no other operand uses becomes a constant factor (summation)
    # or a repmat (result dimension)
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
    sums = _remove_unused_sums(labels, sums)
    if factor != 1:
        operands.append(constant(float(factor)))
        labels.append([])
    if repetitions:
        repeated = sorted(repetitions)
        reshaped = list(shape)
        for k in reversed(repeated):
            for label in range(k + 1, len(shape) + 1):
                _replace_label(labels, label, label - 1)
            del shape[k - 1]
            reshaped[k - 1] = 1
        if operands:
            inner = _simplify(operands, labels, shape, sums)
        else:
            inner = ones(shape)
        inner = reshape(inner, reshaped)
        return repmat(inner, [repetitions.get(k, 1) for k in range(1, len(reshaped) + 1)])

    # 4. trivial products
    if not operands:
        return ones(shape)
    if len(operands) == 1 and labels[0] == list(range(1, len(labels[0]) + 1)) and not sums:
        return operands[0]

    # 5. unflatten: operands with only positive labels multiply an inner tprod with the sums
    no_sums = [all(label > 0 for label in operand_labels) for operand_labels in labels]
    if any(no_sums) and not all(no_sums):
        outer_operands = [op for op, flag in zip(operands, no_sums) if flag]
        outer_labels = [lab for lab, flag in zip(labels, no_sums) if flag]
        inner_operands = [op for op, flag in zip(operands, no_sums) if not flag]
        inner_labels = [list(lab) for lab, flag in zip(labels, no_sums) if not flag]
        used = sorted({label for lab in inner_labels for label in lab if label > 0})
        renumber = {old: new for new, old in enumerate(used, start=1)}
        for lab in inner_labels:
            for j, label in enumerate(lab):
                if label > 0:
                    lab[j] = renumber[label]
        inner_shape = [shape[old - 1] for old in used]
        inner = _new_tprod(inner_operands, inner_labels, inner_shape, sums)
        operands = outer_operands + [inner]
        labels = outer_labels + [list(used)]
        sums = []

    # 6. sort and create
    return _new_tprod(operands, labels, shape, sums)


def einsum(subscripts: str, *operands: Any) -> Expression:
    """Tensor product in numpy's ``einsum`` notation, e.g. ``einsum("ij,j->i", A, x)``.

    Indices missing from the output are summed. The output must be given explicitly (``->``).

    Args:
        subscripts (str): the subscripts, as in ``numpy.einsum``.
        *operands (Any): the operands.

    Returns:
        Expression: the product.
    """
    if "->" not in subscripts:
        raise ValueError("einsum needs an explicit output ('->')")
    inputs, output = subscripts.replace(" ", "").split("->")
    input_list = inputs.split(",")
    if len(input_list) != len(operands):
        raise ValueError(f"einsum: {len(input_list)} subscripts for {len(operands)} operands")
    if len(set(output)) != len(output):
        raise ValueError("einsum: repeated output index")
    label_of: dict[str, int] = {letter: k for k, letter in enumerate(output, start=1)}
    next_sum = -1
    arguments: list[Any] = []
    for letters, operand in zip(input_list, operands):
        operand_labels = []
        for letter in letters:
            if letter not in label_of:
                label_of[letter] = next_sum
                next_sum -= 1
            operand_labels.append(label_of[letter])
        arguments += [operand, tuple(operand_labels)]
    return tprod(*arguments)
