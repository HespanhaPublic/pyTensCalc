"""The interface shared by the computation graphs (:mod:`pytenscalc.codegen.core.graphs`) and its
dependency groups, on small hand-made graphs: nodes in order and out of order, locations written by
several nodes, and nodes no output needs."""

from __future__ import annotations

import pytest

from pytenscalc.codegen.core.graphs import DependencyGraph, dependency_groups, reachable_order


class _Graph(DependencyGraph):
    """A graph given by lists: the locations each node reads, the location each writes, where
    each input starts, what each output reads, and the nodes that are inputs (no group)."""

    def __init__(
        self,
        reads: list[list[int]],
        inputs: list[tuple[int, int]],
        outputs: list[list[int]],
        locations: list[int] | None = None,
        not_members: tuple[int, ...] = (),
        in_order: bool = True,
    ) -> None:
        self._reads = reads
        self._inputs = inputs
        self._outputs = outputs
        self._locations = locations
        self._not_members = not_members
        self.in_order = in_order

    @property
    def node_count(self) -> int:
        return len(self._reads)

    def reads(self, node: int) -> list[int]:
        return self._reads[node]

    def input_seeds(self) -> list[tuple[int, int]]:
        return self._inputs

    def output_seeds(self) -> list[list[int]]:
        return self._outputs

    @property
    def location_count(self) -> int:
        return self.node_count if self._locations is None else max(self._locations) + 1

    def location(self, node: int) -> int:
        return node if self._locations is None else self._locations[node]

    def is_member(self, node: int) -> bool:
        return node not in self._not_members


def test_groups_by_inputs_and_outputs() -> None:
    """Inputs a (node 0) and b (node 1); 2 = f(a), 3 = g(b), 4 = h(2, 3); output 0 reads 2 and
    4, output 1 reads 3. Groups: {2} (input a, output 0), {3} (input b, outputs 0 and 1), {4}
    (inputs a and b, output 0); the inputs are in no group."""
    graph = _Graph(
        reads=[[], [], [0], [1], [2, 3]],
        inputs=[(0, 0), (1, 1)],
        outputs=[[2, 4], [3]],
        not_members=(0, 1),
    )
    found = dependency_groups(graph)
    assert found.groups == [[2], [3], [4]]
    assert found.group_inputs == [0b01, 0b10, 0b11]
    assert found.output_groups == [[0, 1, 2], [1]]


def test_same_signature_is_one_group() -> None:
    """Two chains from the same input to the same output share their group."""
    graph = _Graph(
        reads=[[], [0], [1], [0], [2, 3]],
        inputs=[(0, 0)],
        outputs=[[4]],
        not_members=(0,),
    )
    found = dependency_groups(graph)
    assert found.groups == [[1, 2, 3, 4]]


def test_unneeded_nodes_are_in_no_group() -> None:
    graph = _Graph(reads=[[], [0], [0]], inputs=[(0, 0)], outputs=[[1]], not_members=(0,))
    found = dependency_groups(graph)
    assert found.groups == [[1]]


def test_order_follows_the_reads_with_ties_by_first_node() -> None:
    """Node 1 (input a) and node 3 (input b) are both ready first: the one of smaller number
    comes first; node 4 reads both, and comes last."""
    graph = _Graph(
        reads=[[], [0], [], [2], [3, 1]],
        inputs=[(0, 0), (2, 1)],
        outputs=[[4]],
        not_members=(0, 2),
    )
    found = dependency_groups(graph)
    assert found.groups == [[1], [3], [4]]


@pytest.mark.parametrize("in_order", [True, False])
def test_locations_written_by_several_nodes(in_order: bool) -> None:
    """Nodes 1 and 2 both write location 5 (a storage filled in two parts, as at the block
    level), from inputs a and b; node 3 reads it. Out of order, node 3 is numbered before the
    writers, and the masks need the fixed point: the result is the same."""
    if in_order:
        reads, locations, reader, writers = [[], [0], [4], [5]], [0, 5, 5, 6], 3, (1, 2)
    else:
        reads, locations, reader, writers = [[], [5], [0], [4]], [0, 6, 5, 5], 1, (2, 3)
    reads = [*reads, []]
    locations = [*locations, 4]
    graph = _Graph(
        reads=reads,
        inputs=[(0, 0), (4, 1)],
        outputs=[[6]],
        locations=locations,
        not_members=(0, 4),
        in_order=in_order,
    )
    found = dependency_groups(graph)
    group_of = {k: g for g, members in enumerate(found.groups) for k in members}
    # both writers depend on a and b through the shared location, so they share a group
    assert group_of[writers[0]] == group_of[writers[1]]
    assert found.group_inputs[group_of[reader]] == 0b11
    assert group_of[writers[0]] < group_of[reader] or group_of[writers[0]] == group_of[reader]


def test_reachable_order() -> None:
    """Each node after the nodes it reads, reads in their order, each node once; nodes no root
    reaches are left out."""
    reads = {"a": ["b", "c"], "b": ["d"], "c": ["d", "b"], "d": [], "e": ["a"]}
    assert reachable_order(["a"], reads.__getitem__) == ["d", "b", "c", "a"]
    assert reachable_order(["c", "a"], reads.__getitem__) == ["d", "b", "c", "a"]


def test_reachable_order_finds_cycles() -> None:
    reads = {0: [1], 1: [2], 2: [0]}
    assert reachable_order([0], reads.__getitem__) is None
    assert reachable_order([0], {0: [0]}.__getitem__) is None
