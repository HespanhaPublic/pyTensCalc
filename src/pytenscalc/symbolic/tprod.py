"""Tensor product ``tprod`` (port of ``@Tcalculus/tprod.m``); its simplifications are in the module
``simplify``.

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

from .constructors import as_expression, zeros
from .node import Expression
from .simplify import simplified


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


def expand_factor(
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
        operands, labels, sums = expand_factor(operands, labels, sums, 0)
    if associate:
        while True:
            nested = [i for i, operand in enumerate(operands) if operand.kind == "tprod"]
            if not nested:
                break
            operands, labels, sums = expand_factor(operands, labels, sums, nested[0])
    return simplified("tprod", shape, sums, operands, labels)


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
