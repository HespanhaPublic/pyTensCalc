"""E-graph of a computation: alternative forms of its expressions, and the choice among them.

The expressions of a computation already share their nodes by structural hash, which makes their
graph half an e-graph: each node computes one value. An e-graph adds *classes* of nodes that
compute the same value, so that rules can add alternative forms of a value without removing the
form it has, and an *extraction* then picks one node per class, by a cost, for code generation.

The e-graph lives only while :meth:`~pytenscalc.codegen.core.computation.Computation.graph` builds the
graph of a computation, after the derivatives: expressions stay immutable values compared by
structural hash, and the e-graph keeps no global state. Its rules are in
:mod:`~pytenscalc.codegen.core.rewrites`.

The parts, after the e-graphs of egg (Willsey et al., 2021) and their use for tensor graphs in
Tensat (Yang et al., 2021):

- a union-find of the classes and a table of the nodes by operation and classes of operands
  (hash-consing), so that a node is never stored twice;
- :meth:`EGraph.union`, which records that two classes compute the same value, and
  :meth:`EGraph.rebuild`, which then merges the classes of the nodes that have become identical
  (congruence closure);
- :meth:`EGraph.extract`, which picks a node per class reachable from the roots and minimizes the
  cost of the whole graph, each class counted once however many nodes use it: it starts from the
  original nodes and accepts the changes that the rules proposed (a change may switch several
  classes at once, which together save what none saves alone) when they lower that cost.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from ...symbolic.node import Expression, ExpressionKey
from ...symbolic.substitute import _rebuild
from .graphs import reachable_order

NodeKey = tuple  # (kind, shape, parameter key, operand parameter key, operand classes)


class ENode:
    """One way to compute the value of a class: an operation on the values of other classes.

    Attributes:
        index (int): the node's number, in the order nodes were added.
        prototype (Expression): an expression with the node's operation (its operands are those
            of the expression the node was added from, and are ignored).
        operands (list[int]): the classes of the operands.
        operation (tuple): the part of the key that does not depend on the operands (kind, shape,
            parameters and operand parameters), computed once.
    """

    index: int
    prototype: Expression
    operands: list[int]
    operation: tuple

    def __init__(self, index: int, prototype: Expression, operands: list[int]) -> None:
        self.index = index
        self.prototype = prototype
        self.operands = operands
        self.operation = (
            prototype.kind,
            prototype.shape,
            prototype._parameter_key,
            prototype._op_parameter_key,
        )

    def key(self, find: Callable[[int], int]) -> NodeKey:
        """The node's key in the table, with the canonical classes of its operands.

        Args:
            find (Callable[[int], int]): the canonical class of a class.

        Returns:
            NodeKey: the key.
        """
        return (*self.operation, tuple(find(c) for c in self.operands))


class EGraph:
    """Classes of nodes that compute the same value, built from expressions.

    Attributes:
        parents (list[int]): the union-find of the classes (a class is canonical when it is its
            own parent).
        classes (dict[int, list[ENode]]): the nodes of each canonical class, the first one the
            node the class was created with.
        table (dict[NodeKey, int]): the class of each node, by its key.
        nodes (list[ENode]): every node, by index.
        homes (list[int]): the class each node was added to, by index (its class is the
            canonical class of that one).
        expressions (dict[ExpressionKey, int]): the node each added expression became.
        representatives (dict[int, Expression]): an expression of each class's value, the first
            one added (canonical classes only after :meth:`rebuild`; use :meth:`representative`).
        matched (set[Any]): the matches the rules have applied, by the keys of their nodes, so
            that a later round skips them (a match whose classes have merged since has a new key,
            and is applied once more).
    """

    parents: list[int]
    classes: dict[int, list[ENode]]
    table: dict[NodeKey, int]
    nodes: list[ENode]
    homes: list[int]
    expressions: dict[ExpressionKey, int]
    representatives: dict[int, Expression]
    matched: set[Any]

    def __init__(self) -> None:
        self.parents = []
        self.classes = {}
        self.table = {}
        self.nodes = []
        self.homes = []
        self.expressions = {}
        self.representatives = {}
        self.matched = set()

    # ------------------------------------------------------------------
    # Classes and nodes
    # ------------------------------------------------------------------

    def find(self, c: int) -> int:
        """The canonical class of a class (with path halving).

        Args:
            c (int): a class.

        Returns:
            int: its canonical class.
        """
        parents = self.parents
        while parents[c] != c:
            parents[c] = parents[parents[c]]
            c = parents[c]
        return c

    def class_of(self, node: ENode) -> int:
        """The canonical class of a node.

        Args:
            node (ENode): the node.

        Returns:
            int: its class.
        """
        return self.find(self.homes[node.index])

    def representative(self, c: int) -> Expression:
        """An expression of the value of a class.

        Args:
            c (int): the class.

        Returns:
            Expression: the expression first added to it (or to a class merged into it).
        """
        return self.representatives[self.find(c)]

    def add_expression(self, expression: Expression) -> int:
        """Add an expression and its operands, sharing the nodes already in the e-graph.

        Args:
            expression (Expression): the expression.

        Returns:
            int: the class of its value.
        """
        expressions = self.expressions
        if expression.key in expressions:
            return self.class_of(self.nodes[expressions[expression.key]])
        stack: list[tuple[Expression, bool]] = [(expression, False)]
        while stack:
            node, expanded = stack.pop()
            if node.key in expressions:
                continue
            if expanded:
                operands = [self.class_of(self.nodes[expressions[op.key]]) for op in node.operands]
                expressions[node.key] = self._add(node, operands)
            else:
                stack.append((node, True))
                stack.extend((op, False) for op in node.operands if op.key not in expressions)
        return self.class_of(self.nodes[expressions[expression.key]])

    def _add(self, prototype: Expression, operands: list[int]) -> int:
        """Add a node unless the e-graph has it.

        Returns:
            int: the index of the node (the existing one, if any).
        """
        node = ENode(len(self.nodes), prototype, operands)
        key = node.key(self.find)
        c = self.table.get(key)
        if c is not None:
            c = self.find(c)
            for existing in self.classes[c]:
                if existing.key(self.find) == key:
                    return existing.index
        c = len(self.parents)
        self.parents.append(c)
        self.nodes.append(node)
        self.homes.append(c)
        self.classes[c] = [node]
        self.table[key] = c
        self.representatives[c] = prototype
        return node.index

    def node_of(self, expression: Expression) -> ENode:
        """The node an added expression became.

        Args:
            expression (Expression): an expression added with :meth:`add_expression`.

        Returns:
            ENode: its node.
        """
        return self.nodes[self.expressions[expression.key]]

    def lookup(self, expression: Expression, operands: Sequence[int]) -> int | None:
        """The class of a node with the operation of ``expression`` on given classes, if the
        e-graph has one.

        Args:
            expression (Expression): an expression with the node's operation.
            operands (Sequence[int]): the classes of the operands.

        Returns:
            int | None: the class, or None.
        """
        c = self.table.get(
            (
                expression.kind,
                expression.shape,
                expression._parameter_key,
                expression._op_parameter_key,
                tuple(self.find(o) for o in operands),
            )
        )
        return None if c is None else self.find(c)

    def union(self, a: int, b: int) -> int:
        """Record that two classes compute the same value; :meth:`rebuild` must follow before
        the table is used again.

        Args:
            a (int): a class.
            b (int): another class.

        Returns:
            int: the canonical class of both.
        """
        a, b = self.find(a), self.find(b)
        if a == b:
            return a
        if b < a:
            a, b = b, a  # the older class stays canonical, and keeps its first node first
        self.parents[b] = a
        self.classes[a].extend(self.classes.pop(b))
        self.representatives.pop(b, None)
        return a

    def rebuild(self) -> None:
        """Rebuild the table after unions, merging the classes of nodes that have become
        identical (congruence closure), until no two classes hold the same node."""
        while True:
            table: dict[NodeKey, int] = {}
            merges: list[tuple[int, int]] = []
            for c, nodes in self.classes.items():
                unique: list[ENode] = []
                seen: set[NodeKey] = set()
                for node in nodes:
                    node.operands = [self.find(o) for o in node.operands]
                    key = node.key(self.find)
                    other = table.get(key)
                    if other is not None and other != c:
                        merges.append((other, c))
                    if key not in seen:
                        seen.add(key)
                        unique.append(node)
                    table[key] = c
                nodes[:] = unique
            if not merges:
                self.table = table
                return
            for a, b in merges:
                self.union(a, b)

    # ------------------------------------------------------------------
    # Extraction
    # ------------------------------------------------------------------

    def extract(
        self,
        roots: Sequence[int],
        cost: Callable[[ENode], float],
        changes: Iterable[Sequence[ENode]],
        max_passes: int = 10,
        report: dict[str, Any] | None = None,
    ) -> tuple[list[Expression], list[ENode]]:
        """Pick a node per class and build the roots' expressions from them.

        The cost of a choice is the total cost of the classes reachable from the roots through
        the chosen nodes, each class counted once however many nodes use it (finding the
        cheapest choice is NP-hard with shared classes). The search is local:

        1. it starts from the cheaper of two choices: each class's first node (the original
           expression), and each class's node of least cost counting its operands as a tree
           (which finds chains of alternatives that pay only together, but counts shared operands
           once per use);
        2. it then tries the changes in turn, each a set of nodes to choose together (those the
           rules proposed, and each node of a class with alternatives alone), keeps a change when
           it lowers the cost, and tries them again until none is kept (at most
           ``max_passes`` times).

        Args:
            roots (Sequence[int]): the classes of the roots.
            cost (Callable[[ENode], float]): the cost of computing a node, its operands apart.
            changes (Iterable[Sequence[ENode]]): the sets of nodes to try.
            max_passes (int): the most passes over the changes.
            report (dict[str, Any] | None): when given, filled with the costs of the original
                expressions (``original_cost``), of the tree-greedy choice (``greedy_cost``) and of
                the extracted ones (``cost``), the choice the search started from (``start``:
                ``"original"`` or ``"greedy"``), its ``passes`` over the changes, the changes it
                kept (``kept``) and its ``seconds``.

        Returns:
            tuple[list[Expression], list[ENode]]: the roots' expressions, and the chosen nodes
            that are not the first of their class.
        """
        start = time.perf_counter()
        roots = [self.find(c) for c in roots]
        choice: dict[int, ENode] = {c: nodes[0] for c, nodes in self.classes.items()}
        same = {
            (c, node.key(self.find)): node for c, nodes in self.classes.items() for node in nodes
        }
        # a node of a change may have been dropped as a copy of another of its class
        changes = [
            [same[self.class_of(node), node.key(self.find)] for node in change]
            for change in changes
        ]
        changes += [[node] for nodes in self.classes.values() if len(nodes) > 1 for node in nodes]
        best = original_cost = self._total_cost(roots, choice, cost)
        greedy = self._greedy(cost)
        greedy_cost = total = self._total_cost(roots, greedy, cost)
        if total < best:
            choice, best = greedy, total
        started = "greedy" if choice is greedy else "original"
        kept = 0
        search = _Search(choice, roots, cost)
        improved = True
        passes = 0
        while improved and passes < max_passes:
            improved = False
            passes += 1
            for change in changes:
                classes = [self.class_of(node) for node in change]
                if all(choice[c] is node for c, node in zip(classes, change)):
                    continue
                if len(change) == 1 and not search.references.get(classes[0]):
                    continue  # an unreachable class: its choice costs nothing
                before = search.total
                previous: list[tuple[int, ENode]] = []
                for c, node in zip(classes, change):
                    if search.creates_cycle(c, node):
                        break
                    previous.append((c, choice[c]))
                    search.switch(c, node)
                else:
                    if search.total < before - 1e-9:
                        improved = True
                        kept += 1
                        continue
                for c, node in reversed(previous):
                    search.switch(c, node)
        built: dict[int, Expression] = {}
        chosen: list[ENode] = []
        for c in self._reachable(roots, choice):
            node = choice[c]
            if node is not self.classes[c][0]:
                chosen.append(node)
            operands = tuple(built[o] for o in node.operands)
            prototype = node.prototype
            if all(a is b for a, b in zip(operands, prototype.operands)):
                built[c] = prototype
            else:
                built[c] = _rebuild(prototype, operands)
        if report is not None:
            report.update(
                original_cost=original_cost,
                greedy_cost=greedy_cost,
                cost=search.total,
                start=started,
                passes=passes,
                kept=kept,
                seconds=time.perf_counter() - start,
            )
        return [built[c] for c in roots], chosen

    def _greedy(self, cost: Callable[[ENode], float]) -> dict[int, ENode]:
        """Each class's node of least cost with its operands counted as a tree (ties keep the
        first node), by relaxation until no cost falls."""
        tree: dict[int, float] = {c: float("inf") for c in self.classes}
        choice: dict[int, ENode] = {c: nodes[0] for c, nodes in self.classes.items()}
        changed = True
        while changed:
            changed = False
            for c, nodes in self.classes.items():
                for node in nodes:
                    total = cost(node) + sum(tree[o] for o in node.operands)
                    if total < tree[c]:
                        tree[c] = total
                        choice[c] = node
                        changed = True
        return choice

    def _reachable(self, roots: Sequence[int], choice: dict[int, ENode]) -> list[int] | None:
        """The classes reachable from the roots through the chosen nodes, operands first, or None
        when the choice has a cycle (:func:`~pytenscalc.codegen.core.graphs.reachable_order`)."""
        return reachable_order(roots, lambda c: choice[c].operands)

    def _total_cost(
        self, roots: Sequence[int], choice: dict[int, ENode], cost: Callable[[ENode], float]
    ) -> float:
        """The cost of the classes reachable from the roots, each counted once (infinite with a
        cycle)."""
        order = self._reachable(roots, choice)
        if order is None:
            return float("inf")
        return sum(cost(choice[c]) for c in order)


class _Search:
    """The choice of a node per class, with the reference counts of the classes reachable from
    the roots and their total cost, kept up to date as nodes are switched: a switch costs the part
    of the graph that it makes reachable or unreachable, not the whole graph.

    Attributes:
        choice (dict[int, ENode]): the node of each class (changed in place).
        references (dict[int, int]): for each reachable class, the chosen nodes and roots that use
            it.
        total (float): the cost of the reachable classes.
        cost (Callable[[ENode], float]): the cost of a node.
    """

    choice: dict[int, ENode]
    references: dict[int, int]
    total: float
    cost: Callable[[ENode], float]

    def __init__(
        self, choice: dict[int, ENode], roots: Sequence[int], cost: Callable[[ENode], float]
    ) -> None:
        self.choice = choice
        self.references = {}
        self.total = 0.0
        self.cost = cost
        for root in roots:
            self._add(root)

    def _add(self, c: int) -> None:
        """Count one more use of a class, and make its operands reachable when it becomes so."""
        stack = [c]
        while stack:
            c = stack.pop()
            count = self.references.get(c, 0) + 1
            self.references[c] = count
            if count == 1:
                node = self.choice[c]
                self.total += self.cost(node)
                stack.extend(node.operands)

    def _remove(self, c: int) -> None:
        """Count one use less of a class, and release its operands when it becomes unreachable."""
        stack = [c]
        while stack:
            c = stack.pop()
            count = self.references[c] - 1
            if count:
                self.references[c] = count
                continue
            del self.references[c]
            node = self.choice[c]
            self.total -= self.cost(node)
            stack.extend(node.operands)

    def creates_cycle(self, c: int, node: ENode) -> bool:
        """Whether choosing ``node`` for class ``c`` makes ``c`` an operand of itself."""
        seen: set[int] = set()
        stack = list(node.operands)
        while stack:
            o = stack.pop()
            if o == c:
                return True
            if o in seen:
                continue
            seen.add(o)
            stack.extend(self.choice[o].operands)
        return False

    def switch(self, c: int, node: ENode) -> None:
        """Choose ``node`` for class ``c`` (which must not create a cycle)."""
        old = self.choice[c]
        if not self.references.get(c):
            self.choice[c] = node
            return
        self.choice[c] = node
        self.total += self.cost(node) - self.cost(old)
        for o in node.operands:
            self._add(o)
        for o in old.operands:
            self._remove(o)
