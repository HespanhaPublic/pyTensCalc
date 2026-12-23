"""Dependency groups of scalar instructions (port of ``dependencyGroups.m``).

Instructions are de-duplicated across the nodes of a computation, so one instruction can serve
nodes of different vectorized groups (:meth:`Computation.graph`). The scalarized backends therefore
group the instructions themselves: instructions that depend on the same sets and are needed by the
same gets and copies form a group. After a set or a copy, only the groups that depend on it become
invalid, and a get or a copy computes only the invalid groups it needs.

Groups never form a cycle: along an operand, the sets an instruction depends on can only grow and
the outputs that need it can only shrink, so the instructions of a cycle would all have the same
signature, hence be in one group.
"""

from __future__ import annotations

import heapq
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .computation import Computation
from .graphs import DependencyGraph, dependency_groups
from .scalarization import Scalarization, Sparsity, scalarize


@dataclass
class ScalarGroups:
    """Instructions of a computation, split into dependency groups.

    Attributes:
        code (Computation): the declarations.
        scalarization (Scalarization): the instructions and the sparsity of each node.
        groups (list[list[int]]): instructions of each group (``set`` instructions are in none),
            in increasing order; the groups are in an order in which they can be computed.
        group_inputs (list[frozenset[str]]): variables each group depends on.
        output_groups (dict[str, list[int]]): groups needed by each get and copy, in order.
        set_instructions (dict[str, np.ndarray]): ``set`` instruction of each entry (row-major)
            of each variable; -1 for entries no instruction uses.
    """

    code: Computation
    scalarization: Scalarization
    groups: list[list[int]]
    group_inputs: list[frozenset[str]]
    output_groups: dict[str, list[int]]
    set_instructions: dict[str, np.ndarray]

    def sparsity(self, expression) -> Sparsity:
        """Sparsity of an expression of a get or a copy.

        Args:
            expression (Expression): the expression.

        Returns:
            Sparsity: its sparsity.
        """
        return self.scalarization.sparsity_of(expression)


def scalar_groups(
    code: Computation,
    ldl_ordering: str = "minimum_degree",
    typical_inputs: Mapping[str, Any] | None = None,
) -> ScalarGroups:
    """Scalarize a computation and group its instructions.

    Args:
        code (Computation): the declarations.
        ldl_ordering (str): the ordering of the ``ldl`` nodes (see
            :func:`~pytenscalc.codegen.core.scalarization.scalarize`).
        typical_inputs (Mapping[str, Any] | None): values of the input variables, for the pivot
            orders of the ``lu`` nodes (see :func:`~pytenscalc.codegen.core.scalarization.scalarize`).

    Returns:
        ScalarGroups: the instructions and their groups.
    """
    result = scalarize(code, ldl_ordering=ldl_ordering, typical_inputs=typical_inputs)
    table = result.table
    count = len(table)
    variables = code.input_variables()  # set or copied into
    set_names = [v.name for v in variables]
    bit_of = {name: k for k, name in enumerate(set_names)}

    set_instructions = {
        v.name: np.full(int(np.prod(v.shape, dtype=np.int64)), -1, np.int64) for v in variables
    }
    input_bits = [-1] * count
    for k, (type_, parameters) in enumerate(zip(table.types, table.parameters)):
        if type_ == "set":
            name, index = parameters
            input_bits[k] = bit_of[name]
            set_instructions[name][index] = k
    outputs = [(d.name, d.expressions) for d in code.gets]
    outputs += [(d.name, d.sources) for d in code.copies]
    output_instructions = [
        [int(k) for expression in expressions for k in result.sparsity_of(expression).instructions]
        for _, expressions in outputs
    ]
    found = dependency_groups(_InstructionGraph(table.operands, input_bits, output_instructions))
    group_inputs = [
        frozenset(name for bit, name in enumerate(set_names) if mask >> bit & 1)
        for mask in found.group_inputs
    ]
    output_groups = {name: groups for (name, _), groups in zip(outputs, found.output_groups)}
    groups = found.groups
    return ScalarGroups(code, result, groups, group_inputs, output_groups, set_instructions)


class _InstructionGraph(DependencyGraph):
    """The scalar instructions of a computation as a :class:`~.graphs.DependencyGraph`: each
    reads its operands (which have smaller numbers); the ``set`` instructions are the inputs and
    belong to no group."""

    operands: list[tuple[int, ...]]
    input_bits: list[int]
    outputs: list[list[int]]

    def __init__(
        self, operands: list[tuple[int, ...]], input_bits: list[int], outputs: list[list[int]]
    ) -> None:
        """Args:
        operands (list[tuple[int, ...]]): the operands of each instruction.
        input_bits (list[int]): for a ``set`` instruction, the number of its variable; -1 for
            the others.
        outputs (list[list[int]]): the instructions each output (get or copy) reads.
        """
        self.operands = operands
        self.input_bits = input_bits
        self.outputs = outputs

    @property
    def node_count(self) -> int:
        return len(self.operands)

    def reads(self, node: int) -> tuple[int, ...]:
        return self.operands[node]

    def input_seeds(self) -> list[tuple[int, int]]:
        return [(k, bit) for k, bit in enumerate(self.input_bits) if bit >= 0]

    def output_seeds(self) -> list[list[int]]:
        return self.outputs

    def is_member(self, node: int) -> bool:
        return self.input_bits[node] < 0


def memory_slots(
    groups: ScalarGroups,
    reuse: bool = True,
    across_groups: bool = True,
    only: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Memory slot of each instruction, reusing the slots of values local to a group (port of
    the flags ``findUnusedMemory``, ``reuseMemory``, ``reuseLocalMemory`` and ``compressMemory``
    of ``dependencyGroups.m``).

    Instructions in no group (and not ``set``) are never computed and get no slot. A value is
    local to its group when no instruction of another group reads it and no get or copy outputs
    it; it is dead once its group has run. The other values (``set`` instructions, outputs and
    values read by other groups) keep a slot of their own. Within a group, instructions run in
    increasing order, and each local value takes a free slot (one whose value was last read
    before it), or a new slot. An instruction never shares a slot with its own operands, so
    instructions that write their target several times (``min``, ``max``, ``max_abs``) are safe.

    - Within groups only (``across_groups`` False, TensCalc's ``reuseMemory``): the free slots
      are those of the group's earlier local values, the first fit taken; new slots are numbered
      in order of first use: the ``set`` instructions first, in increasing order (so a
      variable's entries stay contiguous), then the groups in order.
    - Across groups (TensCalc's ``reuseLocalMemory``): the groups never interleave, so the local
      values of all groups share one region of slots, all free when a group starts, placed after
      the other slots (contiguous, so that consecutive local values keep the constant steps of
      the loops over runs). A local value takes the slot after the previous local value's when
      it is free, else the first fit. A local value that follows a shared one in its group takes
      the next slot of the shared values instead, so that a run that mixes local and shared
      values keeps its constant steps.

    Args:
        groups (ScalarGroups): the instructions and their groups.
        reuse (bool): reuse the slots of local values; False gives each computed instruction a
            slot of its own (``across_groups`` is then ignored).
        across_groups (bool): share the slots of local values across groups (else only within
            each group).
        only (np.ndarray | None): the instructions that get a slot (the others' values go to
            another array); shape: (count,); default all.

    Returns:
        tuple[np.ndarray, int]: the slot of each instruction (-1 for none; shape: (count,)) and
            the number of slots.
    """
    table = groups.scalarization.table
    count = len(table)
    code = groups.code
    group_of = np.full(count, -1, dtype=np.int64)
    for g, instructions in enumerate(groups.groups):
        group_of[instructions] = g

    # values read by another group, or by a get or a copy, are not local
    shared = np.zeros(count, dtype=bool)
    for expressions in [d.expressions for d in code.gets] + [d.sources for d in code.copies]:
        for expression in expressions:
            shared[np.asarray(groups.sparsity(expression).instructions, dtype=np.int64)] = True
    last_reader = np.full(count, -1, dtype=np.int64)
    for g, instructions in enumerate(groups.groups):
        for k in instructions:
            for operand in table.operands[k]:
                if group_of[operand] != g:
                    shared[operand] = True
                last_reader[operand] = k  # instructions are visited in increasing order

    computed = [list(instructions) for instructions in groups.groups]
    if only is not None:
        computed = [[k for k in instructions if only[k]] for instructions in computed]
    slot = np.full(count, -1, dtype=np.int64)
    set_ids = [k for k in range(count) if table.types[k] == "set" and (only is None or only[k])]
    slot[set_ids] = np.arange(len(set_ids))
    slots = len(set_ids)
    if not reuse:
        for instructions in computed:
            slot[instructions] = np.arange(slots, slots + len(instructions))
            slots += len(instructions)
        return slot, slots
    if not across_groups:
        for instructions in computed:
            busy: list[tuple[int, int]] = []  # heap of (last reader, slot) of live local values
            free: list[int] = []  # heap of free slots of this group's local values
            for k in instructions:
                while busy and busy[0][0] < k:
                    heapq.heappush(free, heapq.heappop(busy)[1])
                if shared[k]:
                    slot[k] = slots
                    slots += 1
                    continue
                if free:
                    slot[k] = heapq.heappop(free)
                else:
                    slot[k] = slots
                    slots += 1
                heapq.heappush(busy, (int(last_reader[k]), int(slot[k])))
        return slot, slots
    # the local values take slots of their own region, numbered apart and placed after the
    # others, so that consecutive free slots are contiguous in memory (for the loops of runs)
    local_count = 0
    local = np.zeros(count, dtype=bool)
    for instructions in computed:
        busy: list[tuple[int, int]] = []  # heap of (last reader, local slot) of live values
        free = list(range(local_count))  # heap of free local slots: all, when a group starts
        is_free = set(free)  # the same slots (the heap may also hold taken ones, skipped)
        previous = -2  # the local slot of the previous local value
        after_shared = False  # whether the previous value of the group is shared
        for k in instructions:
            while busy and busy[0][0] < k:
                released = heapq.heappop(busy)[1]
                heapq.heappush(free, released)
                is_free.add(released)
            if shared[k] or after_shared:
                # a shared value, or a local one in a run with shared values: the next slot
                # of the others, so that the run keeps constant steps
                after_shared = bool(shared[k])
                slot[k] = slots
                slots += 1
                continue
            while free and free[0] not in is_free:
                heapq.heappop(free)
            if previous + 1 in is_free:  # the next slot: runs keep their constant steps
                chosen = previous + 1
            elif free:
                chosen = heapq.heappop(free)
            else:
                chosen = local_count
                local_count += 1
            is_free.discard(chosen)
            slot[k] = previous = chosen
            local[k] = True
            heapq.heappush(busy, (int(last_reader[k]), int(slot[k])))
    slot[local] += slots
    return slot, slots + local_count
