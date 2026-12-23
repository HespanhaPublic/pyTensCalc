"""The interface shared by the computation graphs of code generation, and the algorithms written
once on it.

pyTensCalc represents a computation at three levels: the graph of expression nodes
(:class:`~pytenscalc.codegen.core.computation.Graph`), the scalar instructions
(:mod:`~pytenscalc.codegen.core.scalar_grouping`) and the units of the block program
(:mod:`~pytenscalc.codegen.backends.c.c_blocks`). Each keeps its nodes in its own storage; what
they share is :class:`DependencyGraph`: numbered nodes, the locations each node writes and reads,
the inputs (sets and copies) that start at some locations, and the outputs (gets and copies) that
read others. On it, :func:`dependency_groups` splits the nodes into dependency groups (TensCalc's
``computeDependencyGroups``): the nodes that depend on the same inputs and are needed by the same
outputs, so that a group is computed only when one of its inputs changed and an output needs it.
:func:`reachable_order` lists the nodes an output needs, operands first, for any graph given by
the reads of its nodes (the expressions of a computation, the choice of an e-graph).
"""

from __future__ import annotations

import heapq
from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass


def reachable_order[Node: Hashable](
    roots: Iterable[Node], reads: Callable[[Node], Iterable[Node]]
) -> list[Node] | None:
    """The nodes reachable from the roots, each after the nodes it reads (a depth-first search,
    each node's reads in their order, then the node), or None when they form a cycle.

    Args:
        roots (Iterable[Node]): the nodes to start from, in order.
        reads (Callable[[Node], Iterable[Node]]): the nodes a node reads.

    Returns:
        list[Node] | None: the nodes, or None.
    """
    order: list[Node] = []
    state: dict[Node, bool] = {}  # False: on the path, True: done
    for root in roots:
        if root in state:
            continue
        state[root] = False
        stack: list[tuple[Node, Iterable[Node]]] = [(root, iter(reads(root)))]
        while stack:
            node, pending = stack[-1]
            for following in pending:
                done = state.get(following)
                if done is None:  # new: visit it before going on with this node's reads
                    state[following] = False
                    stack.append((following, iter(reads(following))))
                    break
                if not done:
                    return None  # on the path: an operand of itself
            else:  # every read done
                stack.pop()
                state[node] = True
                order.append(node)
    return order


class DependencyGraph(ABC):
    """A computation as numbered nodes that write and read locations.

    A node writes one location and reads others; a location is written by one node or more (the
    block level writes a storage from several units). By default, the locations are the nodes
    themselves, and each node reads its operands. Nodes are numbered so that, when
    :attr:`in_order` holds, every node comes after the writers of the locations it reads, and the
    masks of :func:`dependency_groups` take one pass; otherwise they are iterated to a fixed point.
    """

    in_order: bool = True

    @property
    @abstractmethod
    def node_count(self) -> int:
        """int: number of nodes."""

    @abstractmethod
    def reads(self, node: int) -> Iterable[int]:
        """The locations a node reads.

        Args:
            node (int): the node.

        Returns:
            Iterable[int]: the locations.
        """

    @abstractmethod
    def input_seeds(self) -> Iterable[tuple[int, int]]:
        """Where the inputs start: pairs of a location and the number of an input (its bit in the
        masks, the position of its name in :func:`dependency_groups`'s ``inputs``).

        Returns:
            Iterable[tuple[int, int]]: the pairs.
        """

    @abstractmethod
    def output_seeds(self) -> Sequence[Iterable[int]]:
        """The locations each output reads, in the order of :func:`dependency_groups`'s
        ``outputs``.

        Returns:
            Sequence[Iterable[int]]: the locations, by output.
        """

    @property
    def location_count(self) -> int:
        """int: number of locations (default: one per node)."""
        return self.node_count

    def location(self, node: int) -> int:
        """The location a node writes (default: the node itself).

        Args:
            node (int): the node.

        Returns:
            int: the location.
        """
        return node

    def is_member(self, node: int) -> bool:
        """Whether a node belongs to a group (default: all; the inputs themselves do not).

        Args:
            node (int): the node.

        Returns:
            bool: whether it does.
        """
        return True


@dataclass
class DependencyGroups:
    """The dependency groups of a :class:`DependencyGraph`.

    Attributes:
        groups (list[list[int]]): the nodes of each group, in increasing order; the groups are in
            an order in which they can be computed (each after the groups whose locations it
            reads), ties broken by their first node.
        group_inputs (list[int]): the inputs each group depends on, as a bit mask.
        output_groups (list[list[int]]): the groups each output needs, in order.
    """

    groups: list[list[int]]
    group_inputs: list[int]
    output_groups: list[list[int]]


def dependency_groups(graph: DependencyGraph) -> DependencyGroups:
    """Split the nodes of a graph into dependency groups: the nodes with the same inputs (those
    they depend on) and the same outputs (those that need them), each group after the groups it
    reads from.

    Args:
        graph (DependencyGraph): the graph.

    Returns:
        DependencyGroups: the groups.
    """
    count = graph.node_count
    location = [graph.location(k) for k in range(count)]
    reads = [list(graph.reads(k)) for k in range(count)]

    # bit masks: the inputs each location depends on
    inputs = [0] * graph.location_count
    for where, bit in graph.input_seeds():
        inputs[where] |= 1 << bit
    changed = True
    while changed:
        changed = False
        for k in range(count):
            mask = inputs[location[k]]
            for where in reads[k]:
                mask |= inputs[where]
            if mask != inputs[location[k]]:
                inputs[location[k]] = mask
                changed = True
        changed = changed and not graph.in_order

    # bit masks: the outputs that need each location
    needed = [0] * graph.location_count
    for bit, seeds in enumerate(graph.output_seeds()):
        for where in seeds:
            needed[where] |= 1 << bit
    changed = True
    while changed:
        changed = False
        for k in range(count - 1, -1, -1):
            mask = needed[location[k]]
            if not mask:
                continue
            for where in reads[k]:
                if needed[where] | mask != needed[where]:
                    needed[where] |= mask
                    changed = True
        changed = changed and not graph.in_order

    # the groups: the nodes of each signature
    signature_group: dict[tuple[int, int], int] = {}
    members: list[list[int]] = []
    group_of = [-1] * count
    for k in range(count):
        where = location[k]
        if not needed[where] or not graph.is_member(k):
            continue
        group = signature_group.setdefault((inputs[where], needed[where]), len(members))
        if group == len(members):
            members.append([])
        members[group].append(k)
        group_of[k] = group

    # the order: Kahn's algorithm, ties by first node; a group uses the groups that write the
    # locations its nodes read (and the other writers of the locations its nodes write)
    writers: dict[int, set[int]] = {}
    for k in range(count):
        if group_of[k] >= 0:
            writers.setdefault(location[k], set()).add(group_of[k])
    uses: list[set[int]] = [set() for _ in members]
    for k in range(count):
        group = group_of[k]
        if group < 0:
            continue
        for where in [*reads[k], location[k]]:
            for other in writers.get(where, ()):
                if other != group:
                    uses[group].add(other)
    users: list[list[int]] = [[] for _ in members]
    for group, used in enumerate(uses):
        for other in used:
            users[other].append(group)
    waiting = [len(used) for used in uses]
    ready = [(members[g][0], g) for g in range(len(members)) if waiting[g] == 0]
    heapq.heapify(ready)
    order: list[int] = []
    while ready:
        _, group = heapq.heappop(ready)
        order.append(group)
        for user in users[group]:
            waiting[user] -= 1
            if waiting[user] == 0:
                heapq.heappush(ready, (members[user][0], user))
    if len(order) != len(members):
        raise RuntimeError("internal error: cycle between dependency groups")

    signatures = {group: signature for signature, group in signature_group.items()}
    output_count = len(graph.output_seeds())
    return DependencyGroups(
        groups=[members[g] for g in order],
        group_inputs=[signatures[g][0] for g in order],
        output_groups=[
            [new for new, g in enumerate(order) if signatures[g][1] >> bit & 1]
            for bit in range(output_count)
        ],
    )
