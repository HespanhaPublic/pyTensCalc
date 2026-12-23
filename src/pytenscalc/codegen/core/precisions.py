"""The precision of every value of a computation, from its default precision (that of its
variables) and its conversions (``tc.single``, ``tc.double``); the same rules on every backend, on
the nodes of the graph (Python) and on the scalar instructions (``c``); ``c-blocks`` applies them to
its storages (:mod:`~pytenscalc.codegen.backends.c.c_blocks`).

- A variable has the default precision.
- A conversion has the precision it names.
- A value computed from others is single when all of them are, constants aside, else double.
- A constant is single when every value computed from it is; one that none reads (an output) has the
  default precision.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .computation import Graph


def single_values(
    operands: Sequence[Sequence[int]],
    variables: Sequence[bool],
    conversions: Sequence[str | None],
    precision: str,
) -> np.ndarray:
    """Which values are in single precision (the module's rules).

    Args:
        operands (Sequence[Sequence[int]]): the values each value is computed from, earlier ones.
        variables (Sequence[bool]): whether each value is (an entry of) a variable.
        conversions (Sequence[str | None]): ``"single"`` or ``"double"`` for a conversion.
        precision (str): the default precision.

    Returns:
        np.ndarray: a boolean for each value; shape: (values,).
    """
    count = len(operands)
    single = np.zeros(count, dtype=bool)
    default = precision == "single"
    if not default and "single" not in conversions:
        return single
    constant = np.zeros(count, dtype=bool)
    for k in range(count):
        if conversions[k] is not None:
            single[k] = conversions[k] == "single"
        elif variables[k]:
            single[k] = default
        else:
            constant[k] = all(constant[i] for i in operands[k])
            single[k] = not constant[k] and all(single[i] or constant[i] for i in operands[k])
    by_single = np.zeros(count, dtype=bool)  # whether a single value is computed from it
    by_double = np.zeros(count, dtype=bool)
    for k in reversed(range(count)):
        if constant[k]:
            single[k] = not by_double[k] and (by_single[k] or default)
        for i in operands[k]:
            (by_single if single[k] else by_double)[i] = True
    return single


def conversion(kind: str, parameters: object) -> str | None:
    """``"single"`` or ``"double"`` for a node, or an instruction, that converts to that
    precision, else None."""
    if kind == "componentwise" and parameters[0] in ("single", "double"):  # type: ignore[index]
        return parameters[0]  # type: ignore[index]
    return None


def single_nodes(graph: Graph, precision: str) -> np.ndarray:
    """Which nodes of a graph are in single precision (:func:`single_values`).

    Args:
        graph (Graph): the graph.
        precision (str): the default precision.

    Returns:
        np.ndarray: a boolean for each node; shape: (nodes,).
    """
    return single_values(
        graph.operands,
        [node.kind == "variable" for node in graph.nodes],
        [conversion(node.kind, node.parameters) for node in graph.nodes],
        precision,
    )
