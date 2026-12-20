"""Scalarized C code generation (phase 2.2, analogue of TensCalc's ``writeCfunctionpergroup.m``).

The C code has plain C ABI (no MATLAB headers), C99 and ``libm`` only. :func:`generate_c` writes
a ``.c`` file that computes the scalar instructions of a computation
(:mod:`pytenscalc.codegen.core.scalarize`), grouped by
:func:`pytenscalc.codegen.core.scalar_groups.scalar_groups`, and a ``.h`` file. Unlike TensCalc's
code, which keeps its state in global variables, every function takes a pointer to a state struct
``<prefix>_state`` with fixed sizes (``double m[...]``, the memory slots of the instructions'
values, reused within each dependency group, :func:`pytenscalc.codegen.core.scalar_groups.memory_slots`;
``int valid[...]``, one flag per dependency group; a buffer for the copies), so there is no
``malloc`` and any number of instances can coexist. The caller owns the state: a static variable, or one ``malloc`` through
``<prefix>_create``/``<prefix>_free``.

Exported functions (``<name>`` is the name of the declaration):

- ``size_t <prefix>_state_size(void)``, ``void <prefix>_init(<prefix>_state *s)`` (marks every
  group invalid), ``<prefix>_create`` and ``<prefix>_free``;
- ``void <prefix>_<set>(<prefix>_state *s, const double *value)``: stores the value (row-major) and
  invalidates the groups that depend on it;
- ``void <prefix>_<get>(<prefix>_state *s, double *out0, double *out1, ...)``: computes the invalid
  groups it needs and writes each expression, dense and row-major, to its output;
- ``void <prefix>_<copy>(<prefix>_state *s)``: computes the sources, then assigns them to the
  destinations.

:func:`compile_c` compiles the file with the system C compiler into a shared library and returns a
Python class with the interface of the Python backend's classes (``set_*``, ``get_*`` and copy
methods), which calls the library through :mod:`ctypes`.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ....symbolic.componentwise import function
from ....symbolic.node import Structure
from ....symbolic.structured import structured_value
from ...core.csparse import CSparse
from ...core.factorizations import FactorSparsity
from ...core.scalar_groups import ScalarGroups, memory_slots, scalar_groups
from ...core.scalarize import InstructionTable

# defaults of the arguments max_operands_per_function and max_operands_for_o1 of compile_c (and of
# the solvers' options c_max_operands_per_function and c_max_operands_for_o1)

# operands read per C function: long groups are split into functions of moderate size, which are
# not inlined (TC_NOINLINE): each is called once, so clang's -O1 inlined them back into one long
# basic block, and its instruction scheduler and selection take time superlinear in the block's
# length (sls_box_100_32: 110 s to compile, 32 s with noinline, 20 s with 300 operands instead of
# 2000; solves 0-5% slower at -O0, the same at -O1)
MAX_OPERANDS_PER_FUNCTION: int = 300

# above this number of operands, compile with -O0, which builds faster; up to 2.8 million operands,
# -O1 built 1.2-2.6 times slower (129 s at most, on mpc_quadcopter_1000) and solved 1.6-3.8 times
# faster (l1l2_1000 and 3000, mpc_quadcopter_1000, mpcmhe_dcmotor_600_400, the TensCalc paper's
# MPC-MHE at N = 398 and 1000); l1l2_10000 (about 8 million) already takes 19 minutes with -O0
MAX_OPERANDS_FOR_O1: int = 3_000_000

# default of the argument min_instructions_for_loop of compile_c (and of the solvers' option
# c_min_instructions_for_loop): runs of at least this number of consecutive instructions of a
# group, of the same type and parameters, whose target and operand slots advance by constant
# steps, are written as one loop (TensCalc's minInstructions4loop, writeCinstructionsC; its
# default, 100, misses the runs of 32 of sls_box_400_32: with 8, its machine code is 6.7 times
# smaller and its solve 23% faster, and no benchmark is slower)
MIN_INSTRUCTIONS_FOR_LOOP: int = 8


def _runs(
    instructions: list[int], table: InstructionTable, slot: Sequence[int], min_length: int
) -> list[list[int]]:
    """The instructions of a group, cut into runs: consecutive instructions of the same type and
    parameters whose target slot and the slot of each operand advance by constant steps (port of
    the run detection of TensCalc's ``writeCinstructionsC``). Runs shorter than ``min_length``
    (or every run, when ``min_length`` is 0) are cut into single instructions.

    Unlike TensCalc, which loops only ``sum``, ``sumprod`` and ``div`` instructions, any type can
    form a run, and parameters are compared by ``repr``, so that ``0.0`` and ``-0.0`` differ.
    ``slot`` is best a list (``slot.tolist()``): indexing a list of ints is faster than an array.
    """
    if min_length <= 0:
        return [[k] for k in instructions]
    types = table.types
    operands = table.operands
    parameters = table.parameters
    texts: dict[int, str] = {}  # repr of each parameters object, by id

    def text(k: int) -> str:
        value = parameters[k]
        key = id(value)
        if key not in texts:
            texts[key] = repr(value)
        return texts[key]

    def similar(a: int, b: int) -> bool:
        return (
            types[a] == types[b]
            and len(operands[a]) == len(operands[b])
            and (parameters[a] is parameters[b] or text(a) == text(b))
        )

    def slots(k: int) -> list[int]:
        return [slot[k], *[slot[i] for i in operands[k]]]

    def steps(a: list[int], b: list[int]) -> list[int]:
        return [y - x for x, y in zip(a, b)]

    runs: list[list[int]] = []
    start = 0
    count = len(instructions)
    while start < count:
        end = start + 1
        first = instructions[start]
        if end < count and similar(instructions[end], first):
            previous = slots(instructions[end])
            step = steps(slots(first), previous)
            end += 1
            while end < count and similar(instructions[end], first):
                current = slots(instructions[end])
                if steps(previous, current) != step:
                    break
                previous = current
                end += 1
        if end - start >= min_length:
            runs.append(instructions[start:end])
        else:
            runs.extend([k] for k in instructions[start:end])
        start = end
    return runs


def _split(
    runs: list[list[int]], operands: list[tuple[int, ...]], max_operands: int
) -> list[list[list[int]]]:
    """Consecutive parts of a group's runs with at most ``max_operands`` operands each (a run
    counts the operands of one instruction, its loop's body; a run with more operands gets a
    part of its own)."""
    parts: list[list[list[int]]] = [[]]
    count = 0
    for run in runs:
        size = len(operands[run[0]]) + 1
        if parts[-1] and count + size > max_operands:
            parts.append([])
            count = 0
        parts[-1].append(run)
        count += size
    return parts


def _number(value: float) -> str:
    """C literal of a double (round-trip exact)."""
    if math.isnan(value):
        return "NAN"
    if math.isinf(value):
        return "INFINITY" if value > 0 else "(-INFINITY)"
    return repr(float(value))


def _products(operands: list[str]) -> str:
    """``a*b+c*d+...`` from the operands of the pairs."""
    return "+".join(f"{a}*{b}" for a, b in zip(operands[0::2], operands[1::2]))


def instruction_statement(
    target_slot: int, type_: str, parameters: Any, operand_slots: list[int]
) -> str:
    """C statement computing one instruction into ``m[target_slot]``.

    Args:
        target_slot (int): memory slot of the instruction's value.
        type_ (str): its type.
        parameters (Any): its parameters.
        operand_slots (list[int]): memory slots of its operands (never ``target_slot``).

    Returns:
        str: the statement.
    """
    return _statement(f"m[{target_slot}]", type_, parameters, [f"m[{i}]" for i in operand_slots])


def _strided(first: int, step: int, array: str = "m", index: str = "i") -> str:
    """``m[first+i*step]``: the slot of the ``i``-th instruction of a run (or the entry of
    another ``array``, with another loop ``index``)."""
    if step == 0:
        return f"{array}[{first}]"
    sign = "+" if step > 0 else "-"
    if abs(step) == 1:
        return f"{array}[{first}{sign}{index}]"
    return f"{array}[{first}{sign}{index}*{abs(step)}]"


def _segments(
    rows: list[tuple[int, ...]] | np.ndarray, keys: list[Any] | None = None
) -> list[tuple[int, int]]:
    """Cut ``rows`` (a list of tuples or an array of shape (rows, width)) into maximal segments of consecutive rows with the same key whose entries
    advance by constant steps (greedy, as :func:`_runs`); returns ``(start, length)`` pairs.

    A segment that starts at row ``s`` takes row ``s + 1`` (when it has the same key) and then
    every next row that keeps the key and the step; the steps are compared with numpy, so the
    loop in Python runs once per segment, not once per row (millions for a large variable)."""
    count = len(rows)
    if count < 2:
        return [(0, 1)] if count else []
    array = np.asarray(rows, dtype=np.int64).reshape(count, -1)  # shape: (count, width)
    steps = array[1:] - array[:-1]  # shape: (count - 1, width)
    if keys is None:
        same_key = np.ones(count - 1, dtype=bool)  # shape: (count - 1,)
    else:
        key_array = np.asarray(keys)  # shape: (count,)
        same_key = key_array[1:] == key_array[:-1]  # shape: (count - 1,)
    # whether row j + 1 continues a segment that holds rows j - 1 and j; false at j = 0 and at
    # the end, so that every search below finds one
    keeps = np.zeros(count, dtype=bool)  # shape: (count,)
    keeps[1:-1] = same_key[1:] & np.all(steps[1:] == steps[:-1], axis=1)
    stops = np.flatnonzero(~keeps)  # shape: (number of stops,)
    segments = []
    start = 0
    while start < count:
        if start + 1 < count and same_key[start]:
            end = int(stops[np.searchsorted(stops, start + 1)]) + 1
        else:
            end = start + 1
        segments.append((start, end - start))
        start = end
    return segments


def _reduction_form(type_: str, parameters: Any) -> tuple | None:
    """How an instruction with many operands accumulates them, for :func:`_reduction`:
    ``(head, size, keys, init, first, step, finish)``, or ``None`` for types written in one
    statement. The operands are ``head`` leading ones and then terms of ``size`` operands each,
    with a key each (terms with different keys are not looped together); ``init`` is a statement
    before the terms or ``""``; ``first(key, x)`` and ``step(key, x)`` are the statements of the
    first and of the next terms on the accumulator ``a`` (``x`` the operands of the term);
    ``finish(head)`` is the instruction's value. The order of the operations is the one of
    :func:`_statement`, so the values do not change."""

    def plus(x: list[str]) -> str:
        return "*".join(x)

    if type_ == "sum":
        return (
            0,
            1,
            [1 if sign > 0 else -1 for sign in parameters],
            "",
            lambda key, x: f"a={'' if key > 0 else '-'}{x[0]};",
            lambda key, x: f"a{'+' if key > 0 else '-'}={x[0]};",
            lambda head: "a",
        )
    if type_ == "sumprod":
        factors, _ = parameters
        return (
            0,
            factors,
            None,
            "",
            lambda key, x: f"a={plus(x)};",
            lambda key, x: f"a+={plus(x)};",
            lambda head: "a",
        )
    if type_ == "plus_sqr":
        return (
            0,
            1,
            None,
            "",
            lambda key, x: f"a={x[0]}*{x[0]};",
            lambda key, x: f"a+={x[0]}*{x[0]};",
            lambda head: "a",
        )
    if type_ in ("min", "max", "min0", "max0"):
        c_function = "fmin" if type_.startswith("min") else "fmax"
        zero = type_.endswith("0")
        return (
            0,
            1,
            None,
            "",
            lambda key, x: f"a={x[0]};",
            lambda key, x: f"a={c_function}(a,{x[0]});",
            lambda head: f"{c_function}(a,0.0)" if zero else "a",
        )
    if type_ == "max_abs":
        return (
            0,
            1,
            None,
            "",
            lambda key, x: f"a=fabs({x[0]});",
            lambda key, x: f"a=fmax(a,fabs({x[0]}));",
            lambda head: "a",
        )
    if type_ == "clp":

        def clp_step(key: Any, x: list[str]) -> str:
            return f"if ({x[1]}<0 && -{x[0]}/{x[1]}<a) a=-{x[0]}/{x[1]};"

        return (0, 2, None, "a=DBL_MAX;", clp_step, clp_step, lambda head: "a")
    dot_finish = {
        "minus_dot": (0, lambda head: "-(a)"),
        "plus_minus_dot": (1, lambda head: f"{head[0]}-(a)"),
        "plus_minus_dot_div": (2, lambda head: f"({head[0]}-(a))/{head[1]}"),
        "minus_dot_div": (1, lambda head: f"-(a)/{head[0]}"),
    }
    if type_ in dot_finish:
        head, finish = dot_finish[type_]
        return (
            head,
            2,
            None,
            "",
            lambda key, x: f"a={x[0]}*{x[1]};",
            lambda key, x: f"a+={x[0]}*{x[1]};",
            finish,
        )
    return None


# the independent accumulators of a loop of a minimum, a maximum or a clp: with one, each point
# waits for the previous one (``a=fmin(a,x)`` is about 6 cycles on x86-64), with four the loop
# is about 3 times faster
REDUCTION_ACCUMULATORS = 4


def reduction_combine(type_: str) -> Callable[[str, str], str] | None:
    """How two partial results of a reduction of type ``type_`` combine, as a C expression of
    the two; ``None`` for reductions whose result would depend on the order of the points (the
    sums, whose rounding would change). A minimum or a maximum does not depend on the order,
    nor does ``fmin``'s handling of NaN, and ``clp`` is a minimum of quotients (never NaN)."""
    if type_ in ("min", "min0"):
        return lambda a, b: f"fmin({a},{b})"
    if type_ in ("max", "max0", "max_abs"):
        return lambda a, b: f"fmax({a},{b})"
    if type_ == "clp":
        return lambda a, b: f"({b}<{a}?{b}:{a})"
    return None


def split_reduction_loop(
    length: int,
    statement: Callable[[str, int], str],
    combine: Callable[[str, str], str],
    index: str,
    accumulator: str = "a",
) -> list[str]:
    """Lines of a loop of ``length`` points (``index`` from 0) that accumulate into the
    variable ``accumulator``, with :data:`REDUCTION_ACCUMULATORS` accumulators over interleaved
    points, each starting at the accumulator's value, combined pairwise at the end by
    ``combine``. ``statement(name, shift)`` is the C statement of the point ``index+shift`` on
    the accumulator ``name``."""
    count = REDUCTION_ACCUMULATORS
    names = [f"{accumulator}{n}" for n in range(count)]
    lines = [
        f"{{ double {','.join(f'{name}={accumulator}' for name in names)};",
        f"  ptrdiff_t {index}=0;",
        f"  for (; {index}<{length - count + 1}; {index}+={count}) {{",
    ]
    for shift, name in enumerate(names):
        lines += [f"    {line}" for line in statement(name, shift).split("\n")]
    lines.append("  }")
    # the rest, written even when empty, so that the code does not depend on the length
    lines.append(f"  for (; {index}<{length}; {index}++) {{")
    lines += [f"    {line}" for line in statement(names[0], 0).split("\n")]
    lines.append("  }")
    partial = names
    while len(partial) > 1:
        partial = [combine(partial[n], partial[n + 1]) for n in range(0, len(partial), 2)]
    lines.append(f"  {accumulator}={partial[0]}; }}")
    return lines


def _reduction(
    target_slot: int, type_: str, parameters: Any, operand_slots: list[int], min_length: int
) -> str | None:
    """C block computing an instruction with many operands, with a loop for each segment of at
    least ``min_length`` terms whose operands advance by constant steps, or ``None`` when there
    is no such segment (the instruction is then written by :func:`instruction_statement`).
    clang compiles a statement of thousands of operands slowly."""
    if min_length <= 0 or len(operand_slots) < 2 * min_length:
        return None
    form = _reduction_form(type_, parameters)
    if form is None:
        return None
    head, size, keys, init, first, step, finish = form
    terms = [tuple(operand_slots[j : j + size]) for j in range(head, len(operand_slots), size)]
    segments = _segments(terms[1:], None if keys is None else keys[1:])
    if all(length < min_length for _, length in segments):
        return None
    key = (lambda t: 1) if keys is None else (lambda t: keys[t])
    combine = reduction_combine(type_)
    lines = ["{", "    double a;"]
    if init:
        lines.append("    " + init)
    lines.append("    " + first(key(0), [f"m[{k}]" for k in terms[0]]))
    for start, length in segments:
        start += 1  # the first term is written above
        if length < min_length:
            for t in range(start, start + length):
                lines.append("    " + step(key(t), [f"m[{k}]" for k in terms[t]]))
            continue
        steps = [(a, b - a) for a, b in zip(terms[start], terms[start + 1])]
        if combine is not None and length >= 2 * REDUCTION_ACCUMULATORS:

            def shifted(
                name: str, shift: int, start: int = start, steps: list[tuple[int, int]] = steps
            ) -> str:
                places = [_strided(a + shift * d, d, index="j") for a, d in steps]
                # the statements of the forms name their accumulator ``a``
                return re.sub(r"\ba\b", name, step(key(start), places))

            loop = split_reduction_loop(length, shifted, combine, "j")
            lines += [f"    {line}" for line in loop]
            continue
        places = [_strided(a, d, index="j") for a, d in steps]
        lines.append(f"    for (ptrdiff_t j=0; j<{length}; j++) {step(key(start), places)}")
    value = finish([f"m[{k}]" for k in operand_slots[:head]])
    lines.append(f"    m[{target_slot}]={value};")
    lines.append("  }")
    return "\n".join(lines)


def _assignments(
    destination: str,
    source: str | None,
    pairs: list[tuple[int, int]] | np.ndarray,
    min_length: int,
) -> list[str]:
    """C statements ``destination[d]=source[s];`` for the pairs ``(d, s)`` in order (a list, or
    an array of shape (pairs, 2), which is faster for millions of pairs; ``0.0`` for
    ``source`` ``None``), with ``memcpy`` or a loop for each segment of at least ``min_length``
    pairs at constant steps (when ``min_length`` is positive)."""
    lines = []
    segments = _segments(pairs) if min_length > 0 else [(start, 1) for start in range(len(pairs))]
    for start, length in segments:
        if length < min_length or length == 1:
            for d, k in pairs[start : start + length]:
                value = "0.0" if source is None else f"{source}[{k}]"
                lines.append(f"  {destination}[{d}]={value};")
            continue
        (d0, k0), (d1, k1) = pairs[start], pairs[start + 1]
        if source is not None and d1 - d0 == 1 and k1 - k0 == 1:
            lines.append(f"  memcpy({destination}+{d0},{source}+{k0},{length}*sizeof(double));")
            continue
        value = "0.0" if source is None else _strided(k0, k1 - k0, source)
        lines.append(
            f"  for (ptrdiff_t i=0; i<{length}; i++) {_strided(d0, d1 - d0, destination)}={value};"
        )
    return lines


def _loop(run: list[int], table: InstructionTable, slot: np.ndarray) -> str:
    """C loop computing a run of instructions (see :func:`_runs`), in the same order."""
    first, second = run[0], run[1]
    slots = slot[[first, *table.operands[first]]]  # shape: (1 + operands,)
    steps = slot[[second, *table.operands[second]]] - slots  # shape: same as slots.shape
    places = [_strided(int(a), int(b)) for a, b in zip(slots, steps)]
    body = _statement(places[0], table.types[first], table.parameters[first], places[1:])
    body = body.replace("\n  ", "\n    ")
    return f"for (i=0; i<{len(run)}; i++) {{\n    {body}\n  }}"


def _statement(target: str, type_: str, parameters: Any, x: list[str]) -> str:
    """C statement computing one instruction into the lvalue ``target`` from the operands
    ``x`` (C expressions)."""
    if type_ == "load":
        return f"{target}={_number(parameters)};"
    if type_ == "sum":
        terms = "".join(
            ("+" if sign > 0 else "-") + operand for sign, operand in zip(parameters, x)
        )
        return f"{target}={terms.removeprefix('+') or '0'};"
    if type_ == "sumprod":
        factors, terms = parameters
        products = ["*".join(x[t * factors : (t + 1) * factors]) for t in range(terms)]
        return f"{target}={'+'.join(products)};"
    if type_ == "div":
        return f"{target}={x[0]}/{x[1]};"
    if type_ == "componentwise":
        name, function_parameters = parameters
        return f"{target}=({function(name).c_template(x[0], *function_parameters)});"
    if type_ == "plus_sqr":
        return f"{target}={'+'.join(f'{a}*{a}' for a in x)};"
    # reductions are written as one statement per operand: nested calls would exceed the
    # compiler's limit on nesting (256 in clang) for long reductions
    if type_ in ("min", "max", "min0", "max0"):
        c_function = "fmin" if type_.startswith("min") else "fmax"
        lines = [f"{target}={x[0]};"]
        for operand in x[1:] + (["0.0"] if type_.endswith("0") else []):
            lines.append(f"{target}={c_function}({target},{operand});")
        return "\n  ".join(lines)
    if type_ == "abs":
        return f"{target}=fabs({x[0]});"
    if type_ == "max_abs":
        lines = [f"{target}=fabs({x[0]});"]
        for operand in x[1:]:
            lines.append(f"{target}=fmax({target},fabs({operand}));")
        return "\n  ".join(lines)
    if type_ == "all":
        return f"{target}=({'&&'.join(f'{a}!=0' for a in x)})?1.0:0.0;"
    if type_ == "any":
        return f"{target}=({'||'.join(f'{a}!=0' for a in x)})?1.0:0.0;"
    if type_ == "clp":
        lines = [f"{target}=DBL_MAX;"]
        for position, step in zip(x[0::2], x[1::2]):
            lines.append(
                f"if ({step}<0 && -{position}/{step}<{target}) {target}=-{position}/{step};"
            )
        return "\n  ".join(lines)
    if type_ == "plus_minus_dot":
        return f"{target}={x[0]}-({_products(x[1:])});"
    if type_ == "minus_dot":
        return f"{target}=-({_products(x)});"
    if type_ == "plus_minus_dot_div":
        return f"{target}=({x[0]}-({_products(x[2:])}))/{x[1]};"
    if type_ == "minus_dot_div":
        return f"{target}=-({_products(x[1:])})/{x[0]};"
    if type_ == "guard_pivot":
        bound = f"{_number(parameters)}*{x[1]}"
        # a NaN pivot fails the test and stays NaN
        return f"{target}=(fabs({x[0]})<{bound})?copysign({bound},{x[0]}):{x[0]};"
    raise NotImplementedError(f"C code for instruction {type_}")


def _group_functions(
    groups: ScalarGroups,
    slot: np.ndarray,
    max_operands_per_function: int,
    min_instructions_for_loop: int,
) -> list[str]:
    """C functions computing each group (split in parts of at most ``max_operands_per_function``
    operands, with loops for the runs of at least ``min_instructions_for_loop`` instructions);
    ``slot`` is the memory slot of each instruction."""
    table: InstructionTable = groups.scalarization.table
    slot_list = slot.tolist()  # faster to index than the array
    functions = []
    for g, instructions in enumerate(groups.groups):
        runs = _runs(instructions, table, slot_list, min_instructions_for_loop)
        parts = _split(runs, table.operands, max_operands_per_function)
        for p, part in enumerate(parts):
            lines = [f"TC_NOINLINE static void group{g}_{p}(double *m)", "{"]
            if any(len(run) > 1 for run in part):
                lines.append("  ptrdiff_t i;")
            for run in part:
                if len(run) > 1:
                    lines.append("  " + _loop(run, table, slot))
                    continue
                k = run[0]
                operand_slots = [int(slot[i]) for i in table.operands[k]]
                block = _reduction(
                    int(slot[k]),
                    table.types[k],
                    table.parameters[k],
                    operand_slots,
                    min_instructions_for_loop,
                )
                if block is not None:
                    lines.append("  " + block)
                    continue
                statement = instruction_statement(
                    int(slot[k]),
                    table.types[k],
                    table.parameters[k],
                    [int(slot[i]) for i in table.operands[k]],
                )
                lines.append("  " + statement)
            lines.append("}")
            functions.append("\n".join(lines))
        calls = "".join(f"  group{g}_{p}(m);\n" for p in range(len(parts)))
        functions.append(f"static void group{g}(double *m)\n{{\n{calls}}}")
    return functions


def _compute(groups: ScalarGroups, output: str) -> list[str]:
    return [
        f"  if (!valid[{g}]) {{ group{g}(m); valid[{g}]=1; }}" for g in groups.output_groups[output]
    ]


def _invalidate(groups: ScalarGroups, names: set[str]) -> list[str]:
    return [f"  valid[{g}]=0;" for g, inputs in enumerate(groups.group_inputs) if inputs & names]


def _check_output(groups: ScalarGroups, expression) -> None:
    if isinstance(groups.sparsity(expression), FactorSparsity):
        raise TypeError(f"the C backend cannot return a factorization ({expression.kind})")


# first lines of the body of each exported function: the state's arrays
_STATE_LOCALS = "  double *m=s->m;\n  int *valid=s->valid;\n  (void)m;\n  (void)valid;"


def state_header(
    prefix: str,
    slot_count: int,
    group_count: int,
    buffer_size: int,
    prototypes: list[str],
    extra_header: str = "",
) -> str:
    """The ``.h`` file of a generated computation: the state struct and the prototypes (shared
    by the ``c`` and ``c-blocks`` backends, whose states have the same layout).

    Args:
        prefix (str): prefix of the C names.
        slot_count (int): number of doubles of ``m``.
        group_count (int): number of dependency groups (flags ``valid``).
        buffer_size (int): number of doubles of the buffer of the copies.
        prototypes (list[str]): declarations of the exported functions.
        extra_header (str): declarations appended.

    Returns:
        str: the header.
    """
    state = f"{prefix}_state"
    guard = f"{prefix.upper()}_H"
    header = [
        f"/* Generated by pytenscalc: computation {prefix}. */",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <stddef.h>",
        "",
        "/* exported functions: declared and defined with the same linkage (MSVC requires it) */",
        "#ifndef TC_EXPORT",
        "#if defined(_WIN32)",
        "#define TC_EXPORT __declspec(dllexport)",
        "#else",
        '#define TC_EXPORT __attribute__((visibility("default")))',
        "#endif",
        "#endif",
        "",
        f"/* State of one instance: allocate it statically, or with {prefix}_create; */",
        f"/* call {prefix}_init before using a static one. */",
        "typedef struct {",
        f"  double m[{max(slot_count, 1)}];  /* values of the instructions (memory slots) */",
        f"  int valid[{max(group_count, 1)}];  /* whether each group is up to date */",
        f"  double copy[{buffer_size}];  /* buffer of the copies */",
        f"}} {state};",
        "",
        *prototypes,
    ]
    if extra_header:
        header += ["", extra_header.rstrip("\n")]
    header += ["", f"#endif /* {guard} */", ""]
    return "\n".join(header)


def source_preamble(prefix: str) -> list[str]:
    """The first parts of the ``.c`` file of a generated computation (includes and macros).

    Args:
        prefix (str): prefix of the C names.

    Returns:
        list[str]: the parts, to be joined by blank lines.
    """
    return [
        "/* Generated by pytenscalc. */",
        "#include <float.h>",
        "#include <math.h>",
        "#include <stdlib.h>",
        "#include <string.h>",
        "",
        f'#include "{prefix}.h"',
        "",
        "#if defined(_MSC_VER)",
        "#define TC_NOINLINE __declspec(noinline)",
        "#elif defined(__GNUC__)",
        "#define TC_NOINLINE __attribute__((noinline))",
        "#else",
        "#define TC_NOINLINE",
        "#endif",
    ]


def lifecycle_functions(
    prefix: str, slot_count: int, group_count: int
) -> list[tuple[str, list[str]]]:
    """Signatures and bodies of ``<prefix>_state_size``, ``_init``, ``_create`` and ``_free``.

    Args:
        prefix (str): prefix of the C names.
        slot_count (int): number of doubles of ``m``.
        group_count (int): number of dependency groups.

    Returns:
        list[tuple[str, list[str]]]: the functions.
    """
    state = f"{prefix}_state"
    return [
        (f"size_t {prefix}_state_size(void)", [f"  return sizeof({state});"]),
        (
            f"void {prefix}_init({state} *s)",
            [
                "  int i;",
                f"  for (i=0; i<{slot_count}; i++) s->m[i]=NAN;",
                f"  for (i=0; i<{group_count}; i++) s->valid[i]=0;",
            ],
        ),
        (
            f"{state} *{prefix}_create(void)",
            [
                f"  {state} *s=({state} *)malloc(sizeof({state}));",
                f"  if (s) {prefix}_init(s);",
                "  return s;",
            ],
        ),
        (f"void {prefix}_free({state} *s)", ["  free(s);"]),
    ]


@dataclass
class CCode:
    """Generated C code of a computation.

    Attributes:
        source (str): the ``.c`` file.
        header (str): the ``.h`` file (the state struct and the prototypes).
        groups (ScalarGroups): the instructions and groups it computes.
        slot (np.ndarray): memory slot (index in ``m``) of each instruction, -1 for none;
            shape: (instructions,).
        slot_count (int): number of memory slots.
    """

    source: str
    header: str
    groups: ScalarGroups
    slot: np.ndarray
    slot_count: int

    @property
    def instruction_count(self) -> int:
        """int: number of scalar instructions."""
        return len(self.groups.scalarization.table)

    @property
    def operand_count(self) -> int:
        """int: number of operands read by the instructions of the groups."""
        table = self.groups.scalarization.table
        return sum(len(table.operands[k]) for group in self.groups.groups for k in group)

    @property
    def group_count(self) -> int:
        """int: number of dependency groups."""
        return len(self.groups.groups)


def generate_c(
    code: CSparse,
    prefix: str = "tc",
    extra_source: str = "",
    extra_header: str = "",
    max_operands_per_function: int = MAX_OPERANDS_PER_FUNCTION,
    min_instructions_for_loop: int = MIN_INSTRUCTIONS_FOR_LOOP,
    ldl_ordering: str = "minimum_degree",
    typical_inputs: Mapping[str, Any] | None = None,
) -> CCode:
    """C source and header of a computation.

    The header defines the state struct ``<prefix>_state`` and declares the functions; the
    source includes the header as ``"<prefix>.h"``.

    Args:
        code (CSparse): the declarations.
        prefix (str): prefix of the names of the struct and of the functions (a C identifier).
        extra_source (str): C code appended to the source (it may call the functions).
        extra_header (str): declarations appended to the header.
        max_operands_per_function (int): long groups are split into C functions that read at
            most this number of operands (a single instruction with more gets a function of its
            own). Smaller functions compile faster with ``-O1``.
        min_instructions_for_loop (int): runs of at least this number of consecutive
            instructions of a group, of the same type and parameters, whose target and operand
            slots advance by constant steps, are written as one ``for`` loop (TensCalc's
            ``minInstructions4loop``); so are the segments of at least this number of terms,
            at constant steps, of an instruction with many operands (a long sum), and of the
            entries of the sets, gets and copies (``memcpy`` when contiguous); 0 writes no
            loops. A loop computes the same operations in the same order, so the values do not
            change.
        ldl_ordering (str): the ordering of the LDL factorizations: ``"minimum_degree"``
            (SuperLU's), ``"grouped"`` (:func:`~pytenscalc.codegen.core.orderings.
            grouped_ordering`, whose factors repeat stage by stage) or ``"stages"`` (on this
            backend, the same as ``"minimum_degree"``; ``c-blocks`` factors on stages).
        typical_inputs (Mapping[str, Any] | None): values of the input variables at a typical
            instance, from which the pivot orders of the LU factorizations come
            (:func:`~pytenscalc.codegen.core.scalarize.scalarize`); default random values.

    Returns:
        CCode: the source, the header, and the instructions and groups.
    """
    if not prefix.isidentifier() or not prefix.isascii():
        raise ValueError(f"the prefix must be a C identifier (not {prefix!r})")
    groups = scalar_groups(code, ldl_ordering, typical_inputs)
    slot, count = memory_slots(groups)
    group_count = len(groups.groups)
    state = f"{prefix}_state"

    prototypes: list[str] = []
    definitions: list[str] = []

    def export(signature: str, body: list[str]) -> None:
        prototypes.append(f"TC_EXPORT {signature};")
        definitions.append(f"TC_EXPORT {signature}\n{{\n" + "\n".join(body) + "\n}")

    for signature, body in lifecycle_functions(prefix, count, group_count):
        export(signature, body)

    for declaration in code.sets:
        name = declaration.variable.name
        set_ids = groups.set_instructions[name]
        set_ids = np.where(set_ids >= 0, slot[set_ids], -1)  # slots
        body = [_STATE_LOCALS]
        used = set_ids >= 0
        if len(set_ids) and used.all() and np.all(np.diff(set_ids) == 1):
            body.append(f"  memcpy(m+{set_ids[0]},value,{len(set_ids)}*sizeof(double));")
        else:
            entries = np.flatnonzero(used)  # shape: (used entries,)
            pairs = np.column_stack([set_ids[entries], entries])  # shape: (used entries, 2)
            body += _assignments("m", "value", pairs, min_instructions_for_loop)
        body.append("  (void)value;")
        body += _invalidate(groups, {name})
        export(f"void {prefix}_{declaration.name}({state} *s, const double *value)", body)

    for declaration in code.gets:
        arguments = "".join(f", double *out{j}" for j in range(len(declaration.expressions)))
        body = [_STATE_LOCALS] + _compute(groups, declaration.name)
        for j, expression in enumerate(declaration.expressions):
            _check_output(groups, expression)
            sparsity = groups.sparsity(expression)
            size = math.prod(expression.shape)
            body.append(f"  memset(out{j},0,{size}*sizeof(double));")
            pairs = np.column_stack(
                [sparsity.indices, slot[sparsity.instructions]]
            )  # shape: (nnz, 2)
            body += _assignments(f"out{j}", "m", pairs, min_instructions_for_loop)
        export(f"void {prefix}_{declaration.name}({state} *s{arguments})", body)

    # the copies go through a buffer in the state, with the structural nonzeros of the sources
    buffer_size = 1
    for declaration in code.copies:
        body = [_STATE_LOCALS, "  double *t=s->copy;"] + _compute(groups, declaration.name)
        position = 0
        slots: list[dict[int, int]] = []  # per source: dense index -> slot in the buffer
        for source in declaration.sources:
            _check_output(groups, source)
            sparsity = groups.sparsity(source)
            positions: dict[int, int] = {}
            pairs = []
            for i, k in zip(sparsity.indices, sparsity.instructions):
                pairs.append((position, int(slot[k])))
                positions[int(i)] = position
                position += 1
            body += _assignments("t", "m", pairs, min_instructions_for_loop)
            slots.append(positions)
        buffer_size = max(buffer_size, position)
        for destination, positions in zip(declaration.destinations, slots):
            set_ids = groups.set_instructions[destination.name]
            # consecutive pieces of entries copied from the buffer or set to zero, in order
            pieces: list[tuple[bool, list[tuple[int, int]]]] = []
            for i, k in enumerate(set_ids):
                if k < 0:
                    continue
                copied = i in positions
                if not pieces or pieces[-1][0] != copied:
                    pieces.append((copied, []))
                pieces[-1][1].append((int(slot[k]), positions.get(i, 0)))
            for copied, pairs in pieces:
                source = "t" if copied else None
                body += _assignments("m", source, pairs, min_instructions_for_loop)
        body += _invalidate(groups, {d.name for d in declaration.destinations})
        export(f"void {prefix}_{declaration.name}({state} *s)", body)

    header = state_header(prefix, count, group_count, buffer_size, prototypes, extra_header)
    lines = source_preamble(prefix)
    lines += _group_functions(groups, slot, max_operands_per_function, min_instructions_for_loop)
    lines += definitions
    if extra_source:
        lines.append(extra_source.rstrip("\n"))
    return CCode("\n\n".join(lines) + "\n", header, groups, slot, count)


def _library_suffix() -> str:
    import sys

    if sys.platform == "darwin":
        return ".dylib"
    if sys.platform == "win32":
        return ".dll"
    return ".so"


def _is_msvc(compiler: str) -> bool:
    """Whether a compiler takes MSVC's options (``cl`` or ``clang-cl``) rather than gcc's.

    Args:
        compiler (str): the compiler's command or path.

    Returns:
        bool: true for MSVC's command line.
    """
    name = Path(compiler).name.lower().removesuffix(".exe")
    return name in ("cl", "clang-cl")


def _remove_old_libraries(folder: Path, classname: str, keep: Path) -> None:
    """Remove the libraries of earlier builds of a class from a folder, except ``keep``; one
    that cannot be removed (loaded on Windows) is left for a later build.

    Args:
        folder (Path): the folder.
        classname (str): the class name (a C identifier, so it has no ``-``).
        keep (Path): the library to keep.
    """
    suffix = _library_suffix()
    # with MSVC, each library comes with an import library (.lib) and an exports file (.exp)
    olds = [f for f in folder.glob(f"{classname}-*") if f.suffix in (suffix, ".lib", ".exp")]
    for old in [*olds, folder / f"{classname}{suffix}"]:
        if old.stem != keep.stem and old.exists():
            try:
                old.unlink()
            except OSError:
                pass


def compile_c(
    code: CSparse,
    classname: str,
    folder: str | Path | None = None,
    compiler: str = "cc",
    flags: tuple[str, ...] | None = None,
    extra_source: str = "",
    extra_header: str = "",
    extra_flags: tuple[str, ...] = (),
    max_operands_per_function: int = MAX_OPERANDS_PER_FUNCTION,
    max_operands_for_o1: int = MAX_OPERANDS_FOR_O1,
    min_instructions_for_loop: int = MIN_INSTRUCTIONS_FOR_LOOP,
    blocks: bool = False,
) -> type:
    """Generate the C code of a computation, compile it and load it (:func:`build_c`, then
    :func:`load_c`).

    Args:
        code (CSparse): the declarations.
        classname (str): name of the Python class, of the files and prefix of the C names.
        folder (str | Path | None): folder for the C files and the library; default a new
            temporary folder.
        compiler (str): the C compiler: one with gcc's options (``cc``, ``gcc``, ``clang``,
            MinGW's ``gcc``), or MSVC's ``cl`` or ``clang-cl``.
        flags (tuple[str, ...] | None): compiler flags; default ``-O1`` (``-O1 -funroll-loops``
            with ``blocks``, except for MSVC), or ``-O0`` (``-Od`` for MSVC) for computations with
            more than ``max_operands_for_o1`` operands (``-O1`` compiles slowly).
        extra_source (str): C code appended to the source (see :func:`generate_c`).
        extra_header (str): declarations appended to the header.
        extra_flags (tuple[str, ...]): compiler flags added to ``flags`` (e.g. ``-D`` macros).
        max_operands_per_function (int): see :func:`generate_c`.
        max_operands_for_o1 (int): largest number of operands compiled with ``-O1`` when
            ``flags`` is not given.
        min_instructions_for_loop (int): see :func:`generate_c`.
        blocks (bool): generate loop nests over blocks (the backend ``c-blocks``,
            :func:`~pytenscalc.codegen.backends.c.c_blocks.generate_c_blocks`) instead of
            scalar instructions.

    Returns:
        type: the class; ``classname()`` creates an instance with its own state.
    """
    folder = Path(folder) if folder is not None else Path(tempfile.mkdtemp(prefix="pytenscalc_"))
    build_c(
        code,
        classname,
        folder,
        compiler,
        flags,
        extra_source,
        extra_header,
        extra_flags,
        max_operands_per_function,
        max_operands_for_o1,
        min_instructions_for_loop,
        blocks,
    )
    return load_c(folder, classname)


def build_c(
    code: CSparse,
    classname: str,
    folder: str | Path,
    compiler: str = "cc",
    flags: tuple[str, ...] | None = None,
    extra_source: str = "",
    extra_header: str = "",
    extra_flags: tuple[str, ...] = (),
    max_operands_per_function: int = MAX_OPERANDS_PER_FUNCTION,
    max_operands_for_o1: int = MAX_OPERANDS_FOR_O1,
    min_instructions_for_loop: int = MIN_INSTRUCTIONS_FOR_LOOP,
    blocks: bool = False,
    ldl_ordering: str = "stages",
    typical_inputs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate the C code of a computation and compile it, without loading it.

    Writes ``<classname>.c``, ``<classname>.h``, the library and ``<classname>.json``, which
    names the library and describes its functions for :func:`load_c` (so that loading needs
    neither the declarations nor the generation). The library is
    ``<classname>-<hash>.<suffix>`` (``.so``, ``.dylib`` or ``.dll``), with a hash of its code and
    flags: code already compiled is not compiled again, and libraries of earlier builds are
    removed (on Windows, once they are no longer loaded).

    Args:
        code (CSparse): the declarations.
        classname (str): name of the Python class, of the files and prefix of the C names.
        folder (str | Path): folder for the files (created if needed).
        compiler (str): see :func:`compile_c`.
        flags (tuple[str, ...] | None): see :func:`compile_c`.
        extra_source (str): see :func:`compile_c`.
        extra_header (str): see :func:`compile_c`.
        extra_flags (tuple[str, ...]): see :func:`compile_c`.
        max_operands_per_function (int): see :func:`compile_c`.
        max_operands_for_o1 (int): see :func:`compile_c`.
        min_instructions_for_loop (int): see :func:`compile_c`.
        blocks (bool): see :func:`compile_c`.
        ldl_ordering (str): see :func:`generate_c` and
            :func:`~pytenscalc.codegen.backends.c.c_blocks.generate_c_blocks`.
        typical_inputs (Mapping[str, Any] | None): see :func:`generate_c` (ignored with
            ``blocks``, whose LU on stages pivots by its own thresholds).

    Returns:
        dict[str, Any]: the contents of ``<classname>.json``.
    """
    if blocks:
        from .c_blocks import generate_c_blocks

        generator = generate_c_blocks
    else:
        generator = generate_c
    generated = generator(
        code,
        classname,
        extra_source,
        extra_header,
        max_operands_per_function,
        min_instructions_for_loop,
        ldl_ordering,
        **({} if blocks else {"typical_inputs": typical_inputs}),
    )
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    c_file = folder / f"{classname}.c"
    header_file = folder / f"{classname}.h"
    c_file.write_text(generated.source)
    header_file.write_text(generated.header)
    operands = generated.operand_count
    msvc = _is_msvc(compiler)
    if flags is None:
        if operands <= max_operands_for_o1:
            # loop nests over blocks gain most of -O2's speed from unrolling, which -O1 leaves
            # out (measured on the benchmarks)
            flags = ("-O1", "-funroll-loops") if blocks and not msvc else ("-O1",)
        else:
            flags = ("-Od",) if msvc else ("-O0",)
    # the library's name holds a hash of its code and flags: a library loaded from a path is
    # never loaded again (dlopen and LoadLibrary return the loaded one), and Windows cannot
    # overwrite or delete a loaded DLL; so new code gets a new name, and the same code its
    # existing library
    digest = hashlib.sha256(
        "\0".join([generated.source, generated.header, compiler, *flags, *extra_flags]).encode()
    ).hexdigest()[:16]
    library_file = folder / f"{classname}-{digest}{_library_suffix()}"
    _remove_old_libraries(folder, classname, keep=library_file)
    if msvc:
        # cl reads options with - as with /; -LD builds a DLL, its objects go to the folder
        command = [
            compiler, "-nologo", *flags, *extra_flags, "-LD", f"-Fe{library_file}",
            f"-Fo{folder}{os.sep}", str(c_file),
        ]  # fmt: skip
    else:
        command = [
            compiler, *flags, *extra_flags, "-shared", "-fPIC", "-o", str(library_file),
            str(c_file), "-lm",
        ]  # fmt: skip
    if not library_file.exists():
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
        if completed.returncode != 0:
            raise RuntimeError(
                f"compilation failed: {' '.join(command)}\n{completed.stdout}{completed.stderr}"
            )
    interface = {
        "library": library_file.name,
        "sets": [
            {
                "name": d.name,
                "variable": d.variable.name,
                "shape": list(d.variable.shape),
                # the structured matrix whose free entries the variable holds
                "structure": (None if d.variable.structure is None else list(d.variable.structure)),
            }
            for d in code.sets
        ],
        "gets": [
            {"name": d.name, "shapes": [list(e.shape) for e in d.expressions]} for d in code.gets
        ],
        "copies": [d.name for d in code.copies],
        "groups": generated.group_count,
        "slots": generated.slot_count,
        "build": {
            "compiler": compiler,
            "flags": [*flags, *extra_flags],
            "instructions": generated.instruction_count,
            "operands": operands,
            "groups": generated.group_count,
            "slots": generated.slot_count,
        },
    }
    (folder / f"{classname}.json").write_text(json.dumps(interface, indent=1) + "\n")
    return interface


def load_c(folder: str | Path, classname: str) -> type:
    """Load a library written by :func:`build_c`.

    Args:
        folder (str | Path): its folder.
        classname (str): its class name.

    Returns:
        type: the class; ``classname()`` creates an instance with its own state.
    """
    folder = Path(folder)
    interface = json.loads((folder / f"{classname}.json").read_text())
    library = ctypes.CDLL(str(folder / interface["library"]))
    library[f"{classname}_state_size"].restype = ctypes.c_size_t
    build = dict(interface["build"])
    build["state_size"] = getattr(library, f"{classname}_state_size")()
    return _make_class(interface, library, classname, folder / f"{classname}.c", build)


class CComputation:
    """Base of the classes returned by :func:`compile_c`: the state of one instance.

    The state is the C struct ``<classname>_state``, in a numpy buffer owned by the instance.

    Attributes:
        build (dict[str, Any]): how the library was built: ``compiler``, ``flags``, numbers of
            ``instructions``, ``operands``, ``groups`` and memory ``slots``, and ``state_size``
            (bytes).
        _buffer (np.ndarray): memory of the state (8-byte aligned); shape: (words,).
        _pointer (ctypes.c_void_p): address of the state, passed to the C functions.
        _m (np.ndarray): view of the memory slots of the instructions' values (NaN until
            computed or set); shape: (slots,).
        _valid (np.ndarray): view of whether each group is up to date; shape: (groups,).
        _arguments (dict[str, tuple[list[np.ndarray], list[ctypes.c_void_p]]]): for each set and
            get, the instance's own buffers of the values passed to the C function, and their
            addresses (computed once, since a pointer costs microseconds to make at each call).
    """

    build: dict[str, Any]
    _buffer: np.ndarray
    _pointer: ctypes.c_void_p
    _m: np.ndarray
    _valid: np.ndarray
    _library: ctypes.CDLL
    _prefix: str
    _slot_count: int
    _group_count: int
    _argument_shapes: dict[str, list[tuple[int, ...]]]
    _arguments: dict[str, tuple[list[np.ndarray], list[ctypes.c_void_p]]]

    def __init__(self) -> None:
        self._arguments = {}
        for name, shapes in self._argument_shapes.items():
            buffers = [np.zeros(shape) for shape in shapes]  # shapes: those of the values
            self._arguments[name] = (buffers, [ctypes.c_void_p(b.ctypes.data) for b in buffers])
        size = getattr(self._library, f"{self._prefix}_state_size")()
        self._buffer = np.zeros(-(-size // 8))  # shape: (words,)
        self._pointer = ctypes.c_void_p(self._buffer.ctypes.data)
        getattr(self._library, f"{self._prefix}_init")(self._pointer)
        self._m = self._buffer[: self._slot_count]  # shape: (slots,)
        self._valid = np.frombuffer(
            self._buffer,
            dtype=np.intc,
            count=self._group_count,
            offset=8 * max(self._slot_count, 1),
        )  # shape: (groups,)


def _make_class(
    interface: dict[str, Any],
    library: ctypes.CDLL,
    classname: str,
    c_file: Path,
    build: dict[str, Any],
) -> type:
    """Python class calling the functions of the library, described by ``interface`` (see
    :func:`build_c`); ``build`` holds the compiler, its flags and the sizes of the code, as the
    class attribute ``build``."""
    library[f"{classname}_state_size"].restype = ctypes.c_size_t
    library[f"{classname}_init"].restype = None
    argument_shapes: dict[str, list[tuple[int, ...]]] = {}
    namespace: dict[str, Any] = {
        "_library": library,
        "_prefix": classname,
        "build": build,
        "_slot_count": interface["slots"],
        "_group_count": interface["groups"],
        "_argument_shapes": argument_shapes,
        "source_file": c_file,
        "__doc__": (
            f"Computation with {len(interface['sets'])} sets, {len(interface['gets'])} gets "
            f"and {len(interface['copies'])} copies ({interface['groups']} dependency groups), "
            "in C "
            f"({c_file})."
        ),
    }

    # The C functions take the state and the values by address (c_void_p objects, made once per
    # instance): a set copies the value into the instance's buffer, a get returns copies of its
    # buffers, so that a later get never overwrites an array the caller holds.
    for declaration in interface["sets"]:
        name = declaration["name"]
        variable = declaration["variable"]
        c_function = library[f"{classname}_{name}"]
        c_function.restype = None
        c_function.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
        shape = tuple(declaration["shape"])
        argument_shapes[name] = [shape]
        structure_list = declaration.get("structure")
        structure = (
            None
            if structure_list is None
            else Structure(tuple(structure_list[0]), tuple(structure_list[1]))
        )

        def set_value(
            self: CComputation,
            value: Any,
            c_function=c_function,
            shape=shape,
            name=name,
            variable=variable,
            structure=structure,
        ) -> None:
            if structure is not None:
                value = structured_value(variable, value, structure)
            value = np.asarray(value, dtype=float)
            if value.shape != shape:
                raise ValueError(f"{variable} must have shape {shape}, not {value.shape}")
            buffers, pointers = self._arguments[name]
            buffers[0][...] = value
            c_function(self._pointer, pointers[0])

        set_value.__name__ = name
        set_value.__doc__ = f"Set {variable}, shape {shape}."
        namespace[name] = set_value

    for declaration in interface["gets"]:
        name = declaration["name"]
        c_function = library[f"{classname}_{name}"]
        c_function.restype = None
        shapes = [tuple(shape) for shape in declaration["shapes"]]
        c_function.argtypes = (ctypes.c_void_p,) * (1 + len(shapes))
        argument_shapes[name] = shapes

        def get_values(self: CComputation, c_function=c_function, name=name) -> Any:
            buffers, pointers = self._arguments[name]
            c_function(self._pointer, *pointers)
            if len(buffers) == 1:
                return buffers[0].copy()
            return tuple(b.copy() for b in buffers)

        get_values.__name__ = name
        get_values.__doc__ = f"Values of {len(shapes)} expression(s)."
        namespace[name] = get_values

    for name in interface["copies"]:
        c_function = library[f"{classname}_{name}"]
        c_function.restype = None
        c_function.argtypes = (ctypes.c_void_p,)

        def copy_values(self: CComputation, c_function=c_function) -> None:
            c_function(self._pointer)

        copy_values.__name__ = name
        copy_values.__doc__ = "Copy the values of the sources to the destinations."
        namespace[name] = copy_values

    return type(classname, (CComputation,), namespace)
