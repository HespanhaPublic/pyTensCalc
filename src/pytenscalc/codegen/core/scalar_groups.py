"""Dependency groups of scalar instructions (port of ``dependencyGroups.m``).

Instructions are de-duplicated across the nodes of a computation, so one instruction can serve
nodes of different vectorized groups (:meth:`CSparse.graph`). The scalarized backends therefore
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

from .csparse import CSparse
from .scalarize import Scalarization, Sparsity, scalarize


@dataclass
class ScalarGroups:
    """Instructions of a computation, split into dependency groups.

    Attributes:
        code (CSparse): the declarations.
        scalarization (Scalarization): the instructions and the sparsity of each node.
        groups (list[list[int]]): instructions of each group (``set`` instructions are in none),
            in increasing order; the groups are in an order in which they can be computed.
        group_inputs (list[frozenset[str]]): variables each group depends on.
        output_groups (dict[str, list[int]]): groups needed by each get and copy, in order.
        set_instructions (dict[str, np.ndarray]): ``set`` instruction of each entry (row-major)
            of each variable; -1 for entries no instruction uses.
    """

    code: CSparse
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
    code: CSparse,
    ldl_ordering: str = "minimum_degree",
    typical_inputs: Mapping[str, Any] | None = None,
) -> ScalarGroups:
    """Scalarize a computation and group its instructions.

    Args:
        code (CSparse): the declarations.
        ldl_ordering (str): the ordering of the ``ldl`` nodes (see
            :func:`~pytenscalc.codegen.core.scalarize.scalarize`).
        typical_inputs (Mapping[str, Any] | None): values of the input variables, for the pivot
            orders of the ``lu`` nodes (see :func:`~pytenscalc.codegen.core.scalarize.scalarize`).

    Returns:
        ScalarGroups: the instructions and their groups.
    """
    result = scalarize(code, ldl_ordering=ldl_ordering, typical_inputs=typical_inputs)
    table = result.table
    count = len(table)
    variables = code.input_variables()  # set or copied into
    set_names = [v.name for v in variables]
    set_bit = {name: 1 << k for k, name in enumerate(set_names)}

    # bit masks: input variables each instruction depends on
    inputs = [0] * count
    set_instructions = {
        v.name: np.full(int(np.prod(v.shape, dtype=np.int64)), -1, np.int64) for v in variables
    }
    for k, (type_, parameters, operands) in enumerate(
        zip(table.types, table.parameters, table.operands)
    ):
        if type_ == "set":
            name, index = parameters
            inputs[k] = set_bit[name]
            set_instructions[name][index] = k
        else:
            mask = 0
            for operand in operands:
                mask |= inputs[operand]
            inputs[k] = mask

    # bit masks: outputs (gets and copies) that need each instruction
    outputs = [(d.name, d.expressions) for d in code.gets]
    outputs += [(d.name, d.sources) for d in code.copies]
    needed = [0] * count
    for bit, (_, expressions) in enumerate(outputs):
        for expression in expressions:
            for k in result.sparsity_of(expression).instructions:
                needed[int(k)] |= 1 << bit
    for k in range(count - 1, -1, -1):  # operands have smaller ids
        if needed[k]:
            for operand in table.operands[k]:
                needed[operand] |= needed[k]

    signature_group: dict[tuple[int, int], int] = {}
    members: list[list[int]] = []
    for k in range(count):
        if table.types[k] == "set" or not needed[k]:
            continue
        group = signature_group.setdefault((inputs[k], needed[k]), len(members))
        if group == len(members):
            members.append([])
        members[group].append(k)
    group_of = np.full(count, -1, dtype=np.int64)
    for group, instructions in enumerate(members):
        group_of[instructions] = group

    order = _topological_order(members, group_of, table.operands)
    groups = [members[g] for g in order]
    signatures = {g: s for s, g in signature_group.items()}
    group_inputs = [
        frozenset(name for name in set_names if signatures[g][0] & set_bit[name]) for g in order
    ]
    output_groups = {
        name: [new for new, g in enumerate(order) if signatures[g][1] >> bit & 1]
        for bit, (name, _) in enumerate(outputs)
    }
    return ScalarGroups(code, result, groups, group_inputs, output_groups, set_instructions)


def _topological_order(
    members: list[list[int]], group_of: np.ndarray, operands: list[tuple[int, ...]]
) -> list[int]:
    """Order the groups so that each comes after the groups it uses (Kahn's algorithm, ties by
    first instruction)."""
    count = len(members)
    uses: list[set[int]] = [set() for _ in range(count)]
    for group, instructions in enumerate(members):
        for k in instructions:
            for operand in operands[k]:
                other = int(group_of[operand])
                if other >= 0 and other != group:
                    uses[group].add(other)
    users: list[list[int]] = [[] for _ in range(count)]
    for group, used in enumerate(uses):
        for other in used:
            users[other].append(group)
    waiting = [len(used) for used in uses]
    ready = [(members[g][0], g) for g in range(count) if waiting[g] == 0]
    heapq.heapify(ready)
    order: list[int] = []
    while ready:
        _, group = heapq.heappop(ready)
        order.append(group)
        for user in users[group]:
            waiting[user] -= 1
            if waiting[user] == 0:
                heapq.heappush(ready, (members[user][0], user))
    if len(order) != count:
        raise RuntimeError("internal error: cycle between dependency groups")
    return order


def memory_slots(groups: ScalarGroups) -> tuple[np.ndarray, int]:
    """Memory slot of each instruction, reusing the slots of values local to a group (port of
    the flags ``findUnusedMemory``, ``reuseMemory`` and ``compressMemory`` of
    ``dependencyGroups.m``).

    Instructions in no group (and not ``set``) are never computed and get no slot. A value is
    local to its group when no instruction of another group reads it and no get or copy outputs
    it; it is dead once its group has run. Within a group, instructions run in increasing order,
    and each local value takes the first free slot among those of the group's earlier local
    values whose last reader comes before it (first fit), or a new slot. An instruction never
    shares a slot with its own operands, so instructions that write their target several times
    (``min``, ``max``, ``max_abs``) are safe. The other values (``set`` instructions, outputs and
    values read by other groups) keep a slot of their own. Slots are numbered in order of first
    use: the ``set`` instructions first, in increasing order (so a variable's entries stay
    contiguous), then the groups in order.

    Args:
        groups (ScalarGroups): the instructions and their groups.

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

    slot = np.full(count, -1, dtype=np.int64)
    set_ids = [k for k in range(count) if table.types[k] == "set"]
    slot[set_ids] = np.arange(len(set_ids))
    slots = len(set_ids)
    for instructions in groups.groups:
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
