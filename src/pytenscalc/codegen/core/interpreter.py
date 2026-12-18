"""Reference interpreter of scalar instructions.

:func:`run_instructions` executes an instruction table
(:class:`~pytenscalc.codegen.core.scalarize.InstructionTable`) with numpy, one instruction at a
time, in order. It is the reference for the scalarized backends;
the instruction types are described in :mod:`pytenscalc.codegen.core.scalarize`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from ...symbolic.componentwise import function
from ...symbolic.node import Expression
from .scalarize import InstructionTable


def run_instructions(table: InstructionTable, values: Mapping[str | Expression, Any]) -> np.ndarray:
    """Execute the instructions one by one, in order.

    Args:
        table (InstructionTable): the instructions.
        values (Mapping[str | Expression, Any]): value of each variable, keyed by the variable or
            its name.

    Returns:
        np.ndarray: the value of each instruction; shape: (len(table),).
    """
    by_name: dict[str, np.ndarray] = {}
    for key, value in values.items():
        name = key.name if isinstance(key, Expression) else key
        by_name[name] = np.asarray(value, dtype=float).reshape(-1)
    result = np.zeros(len(table))  # shape: (len(table),)
    for k, (type_, parameters, operands) in enumerate(
        zip(table.types, table.parameters, table.operands)
    ):
        x = result[list(operands)]
        if type_ == "set":
            name, index = parameters
            value = by_name[name][index]
        elif type_ == "load":
            value = parameters
        elif type_ == "sum":
            value = np.dot(parameters, x)
        elif type_ == "sumprod":
            factors, terms = parameters
            value = np.sum(np.prod(x.reshape(terms, factors), axis=1))
        elif type_ == "div":
            with np.errstate(divide="ignore", invalid="ignore"):
                value = x[0] / x[1]
        elif type_ == "componentwise":
            name, function_parameters = parameters
            with np.errstate(all="ignore"):
                value = function(name).numpy_function(x[0], *function_parameters)
        elif type_ == "plus_sqr":
            value = np.sum(x**2)
        elif type_ == "min":
            value = np.min(x)
        elif type_ == "max":
            value = np.max(x)
        elif type_ == "min0":
            value = min(0.0, np.min(x))
        elif type_ == "max0":
            value = max(0.0, np.max(x))
        elif type_ == "abs":
            value = abs(x[0])
        elif type_ == "max_abs":
            value = np.max(np.abs(x))
        elif type_ == "all":
            value = float(np.all(x != 0))
        elif type_ == "any":
            value = float(np.any(x != 0))
        elif type_ == "clp":
            position, step = x[0::2], x[1::2]
            negative = step < 0
            value = np.min(-position[negative] / step[negative], initial=np.finfo(float).max)
        elif type_ == "plus_minus_dot":
            value = x[0] - np.dot(x[1::2], x[2::2])
        elif type_ == "minus_dot":
            value = -np.dot(x[0::2], x[1::2])
        elif type_ == "plus_minus_dot_div":
            with np.errstate(divide="ignore", invalid="ignore"):
                value = (x[0] - np.dot(x[2::2], x[3::2])) / x[1]
        elif type_ == "minus_dot_div":
            with np.errstate(divide="ignore", invalid="ignore"):
                value = -np.dot(x[1::2], x[2::2]) / x[0]
        elif type_ == "guard_pivot":
            bound = parameters * x[1]
            value = math.copysign(bound, x[0]) if abs(x[0]) < bound else x[0]
        else:
            raise NotImplementedError(f"instruction {type_}")
        result[k] = value
    return result
