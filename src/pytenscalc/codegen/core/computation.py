"""Declaration of computations and their dependency analysis (port of ``@csparse``, vectorized level).

A :class:`Computation` object collects

- *sets*: variables whose values are given by the user;
- *gets*: expressions whose values are returned to the user;
- *copies*: assignments of the values of expressions to variables (e.g. an iteration step).

The *input variables* are the variables that are set or copied into; every variable the gets and
copies use must be one. Each starts as NaN until its first set or copy.

:meth:`Computation.graph` then builds the *tensor graph* of the computation: the unique nodes needed,
each one operation on whole tensors (de-duplicated by structural key), divided into *dependency
groups* as ``dependencyGroups.m`` does: nodes that depend on the same inputs and are needed by the same outputs
form a group, so that after a set or a copy only the groups that depend on it are recomputed, and a
get only computes the groups it needs.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ...symbolic.constructors import as_expression
from ...symbolic.node import Expression, ExpressionKey
from .graphs import DependencyGraph, dependency_groups, reachable_order
from .rewrites import DEFAULT_ROUNDS, DEFAULT_RULES, rewrite
from .statistics import graph_statistics

PRECISIONS: tuple[str, ...] = ("double", "single")
"""The default precisions of a computation (:class:`Computation`)."""


@dataclass
class SetDeclaration:
    """A variable set by the user.

    Attributes:
        variable (Expression): the variable.
        name (str): name of the generated method.
    """

    variable: Expression
    name: str


@dataclass
class GetDeclaration:
    """Expressions returned to the user.

    Attributes:
        expressions (list[Expression]): the expressions.
        name (str): name of the generated method.
    """

    expressions: list[Expression]
    name: str


@dataclass
class CopyDeclaration:
    """Values of expressions copied to variables.

    Attributes:
        destinations (list[Expression]): the variables.
        sources (list[Expression]): expressions with the same shapes.
        name (str): name of the generated method.
    """

    destinations: list[Expression]
    sources: list[Expression]
    name: str


@dataclass
class Graph:
    """The tensor graph of a computation: its unique nodes, in topological order, with their
    dependency groups.

    Attributes:
        nodes (list[Expression]): unique nodes; operands come before the nodes that use them.
        index (dict[ExpressionKey, int]): position of each node in ``nodes``.
        operands (list[list[int]]): positions of the operands of each node.
        inputs (list[frozenset[str]]): names of the variables each node depends on.
        groups (list[list[int]]): nodes of each group (variables are in no group), in an order in
            which the groups can be computed.
        group_of (dict[int, int]): group of each computed node.
        group_inputs (list[frozenset[str]]): variables each group depends on.
        output_groups (dict[str, list[int]]): groups needed by each get or copy.
    """

    nodes: list[Expression]
    index: dict[ExpressionKey, int]
    operands: list[list[int]]
    inputs: list[frozenset[str]]
    groups: list[list[int]] = field(default_factory=list)
    group_of: dict[int, int] = field(default_factory=dict)
    group_inputs: list[frozenset[str]] = field(default_factory=list)
    output_groups: dict[str, list[int]] = field(default_factory=dict)


class Computation:
    """Collects the sets, gets and copies of a computation (TensCalc's ``csparse``).

    Args:
        precision (str): the default precision of the computation, ``"double"`` (64 bits) or
            ``"single"`` (32 bits): that of its variables, and so of every value computed from
            them. The conversions ``tc.single`` and ``tc.double`` overrule it for what is computed
            from their results. The sets and gets take and return double values either way.

    Attributes:
        precision (str): the default precision.
        sets (list[SetDeclaration]): declared sets.
        gets (list[GetDeclaration]): declared gets.
        copies (list[CopyDeclaration]): declared copies.
        rewrite_rules (tuple[str, ...]): the rules of :mod:`~pytenscalc.codegen.core.rewrites`
            (an e-graph of the computation's alternative forms) applied when the graph is built,
            by name; none for the expressions as declared.
        rewrite_rounds (int): the most rounds of those rules.
        rewrite_objective (str): what the extraction of the e-graph minimizes
            (:data:`~pytenscalc.codegen.core.rewrites.OBJECTIVES`).
        rewrite_report (dict[str, Any]): what the rules did when the graph was last built
            (:func:`~pytenscalc.codegen.core.rewrites.rewrite`'s ``report``; empty without
            rules).
        statistics (dict[str, Any]): statistics of the code generation, from when the graph was
            last built (:func:`~pytenscalc.codegen.core.statistics.graph_statistics`); the C
            backend adds those of its code (:mod:`~pytenscalc.codegen.core.statistics`).
    """

    precision: str
    sets: list[SetDeclaration]
    gets: list[GetDeclaration]
    copies: list[CopyDeclaration]
    rewrite_rules: tuple[str, ...]
    rewrite_rounds: int
    rewrite_objective: str
    rewrite_report: dict[str, Any]
    statistics: dict[str, Any]

    def __init__(self, precision: str = "double") -> None:
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS} (not {precision!r})")
        self.precision = precision
        self.sets = []
        self.gets = []
        self.copies = []
        self.rewrite_rules = DEFAULT_RULES
        self.rewrite_rounds = DEFAULT_ROUNDS
        self.rewrite_objective = "estimated_operations"
        self.rewrite_report = {}
        self.statistics = {}

    def _check_name(self, name: str) -> None:
        if not name.isidentifier():
            raise ValueError(f"{name!r} is not a valid method name")
        used = {d.name for d in self.sets} | {d.name for d in self.gets}
        used |= {d.name for d in self.copies}
        if name in used:
            raise ValueError(f"method {name!r} is already declared")

    def declare_set(self, variable: Expression, name: str | None = None) -> None:
        """Declare a variable whose value the user sets.

        Args:
            variable (Expression): the variable.
            name (str | None): name of the method; default ``set_<variable name>``.
        """
        if variable.kind != "variable":
            raise TypeError(f"only variables can be set (not {variable.kind})")
        if any(d.variable.name == variable.name for d in self.sets):
            raise ValueError(f"variable {variable.name} is already set")
        name = name or f"set_{variable.name}"
        self._check_name(name)
        self.sets.append(SetDeclaration(variable, name))

    def declare_get(self, expressions: Any, name: str) -> None:
        """Declare expressions whose values the user gets.

        Args:
            expressions (Any): one expression, or a sequence of them.
            name (str): name of the method, which returns one value per expression.
        """
        self._check_name(name)
        if isinstance(expressions, Expression) or not isinstance(expressions, Sequence):
            expressions = [expressions]
        self.gets.append(GetDeclaration([as_expression(e) for e in expressions], name))

    def declare_copy(self, destinations: Any, sources: Any, name: str) -> None:
        """Declare a copy of the values of expressions to variables.

        All sources are evaluated before any destination changes.

        A destination need not be declared as a set (TensCalc's ``declareCopy`` neither requires
        it); until its first copy, its value is NaN.

        Args:
            destinations (Any): a variable or a sequence of them.
            sources (Any): expressions with the shapes of the destinations.
            name (str): name of the method.
        """
        self._check_name(name)
        if isinstance(destinations, Expression):
            destinations = [destinations]
        if isinstance(sources, Expression) or not isinstance(sources, Sequence):
            sources = [sources]
        destinations = list(destinations)
        sources = [as_expression(s) for s in sources]
        if len(destinations) != len(sources):
            raise ValueError("declare_copy needs as many destinations as sources")
        for destination, source in zip(destinations, sources):
            if destination.kind != "variable":
                raise TypeError("copy destinations must be variables")
            if destination.shape != source.shape:
                raise ValueError(
                    f"copy to {destination.name}{destination.shape} from shape {source.shape}"
                )
        self.copies.append(CopyDeclaration(destinations, sources, name))

    def input_variables(self) -> list[Expression]:
        """The variables that are set or copied into, the sets first, each once.

        Returns:
            list[Expression]: the variables, in the order of their first declaration.

        Raises:
            ValueError: if a variable is set or copied into with two shapes.
        """
        variables: dict[str, Expression] = {}
        candidates = [d.variable for d in self.sets]
        candidates += [v for d in self.copies for v in d.destinations]
        for variable in candidates:
            previous = variables.setdefault(variable.name, variable)
            if previous.structure != variable.structure:
                raise ValueError(f"variable {variable.name} is declared with two structures")
            if previous.shape != variable.shape:
                raise ValueError(
                    f"variable {variable.name} is set or copied with shapes "
                    f"{previous.shape} and {variable.shape}"
                )
        return list(variables.values())

    # ------------------------------------------------------------------
    # Graph and dependency groups
    # ------------------------------------------------------------------

    def graph(self) -> Graph:
        """Build the tensor graph (the unique nodes) and its dependency groups.

        Returns:
            Graph: the tensor graph.
        """
        start = time.perf_counter()
        declared = [e for d in self.gets for e in d.expressions]
        declared += [e for d in self.copies for e in d.sources]
        self.rewrite_report = {}
        roots = (
            rewrite(
                declared,
                self.rewrite_rules,
                self.rewrite_rounds,
                report=self.rewrite_report,
                objective=self.rewrite_objective,
            )[0]
            if self.rewrite_rules
            else declared
        )
        keys = reachable_order(
            [root.key for root in roots],
            lambda key: [operand.key for operand in key.expression.operands],
        )
        assert keys is not None  # expressions have no cycles
        nodes: list[Expression] = [key.expression for key in keys]
        index: dict[ExpressionKey, int] = {key: k for k, key in enumerate(keys)}
        operands: list[list[int]] = [[index[op.key] for op in node.operands] for node in nodes]
        # the declared expressions find the nodes that replace them
        for expression, root in zip(declared, roots):
            index.setdefault(expression.key, index[root.key])

        input_names = {v.name: v for v in self.input_variables()}
        inputs: list[frozenset[str]] = []
        for k, node in enumerate(nodes):
            if node.kind == "variable":
                declared = input_names.get(node.name)
                if declared is None:
                    raise ValueError(f"variable {node.name} is used but never set or copied into")
                if declared.shape != node.shape:
                    raise ValueError(f"variable {node.name} is set or copied with another shape")
                if declared.structure != node.structure:
                    raise ValueError(
                        f"variable {node.name} is used and set with different structures"
                    )
                inputs.append(frozenset({node.name}))
            else:
                inputs.append(frozenset().union(*(inputs[i] for i in operands[k])))

        outputs: list[tuple[str, list[Expression]]] = [(d.name, d.expressions) for d in self.gets]
        outputs += [(d.name, d.sources) for d in self.copies]
        graph = Graph(nodes, index, operands, inputs)
        names = list(input_names)
        output_names = [name for name, _ in outputs]
        found = dependency_groups(
            _NodeGraph(
                nodes,
                operands,
                [names.index(node.name) if node.kind == "variable" else -1 for node in nodes],
                [[index[e.key] for e in expressions] for _, expressions in outputs],
            )
        )
        graph.groups = found.groups
        graph.group_inputs = [
            frozenset(name for bit, name in enumerate(names) if mask >> bit & 1)
            for mask in found.group_inputs
        ]
        graph.group_of = {k: g for g, members in enumerate(found.groups) for k in members}
        graph.output_groups = dict(zip(output_names, found.output_groups))
        self.statistics = {
            "graph": graph_statistics(graph, self.rewrite_report, time.perf_counter() - start)
        }
        return graph


class _NodeGraph(DependencyGraph):
    """The expression nodes of a computation as a :class:`~.graphs.DependencyGraph`: each node
    reads its operands; the variables are the inputs and belong to no group."""

    nodes: list[Expression]
    operands: list[list[int]]
    input_bits: list[int]
    outputs: list[list[int]]

    def __init__(
        self,
        nodes: list[Expression],
        operands: list[list[int]],
        input_bits: list[int],
        outputs: list[list[int]],
    ) -> None:
        """Args:
        nodes (list[Expression]): the nodes, in topological order.
        operands (list[list[int]]): the operands of each node.
        input_bits (list[int]): for a variable, the number of its input; -1 for other nodes.
        outputs (list[list[int]]): the nodes each output (get or copy) reads.
        """
        self.nodes = nodes
        self.operands = operands
        self.input_bits = input_bits
        self.outputs = outputs

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    def reads(self, node: int) -> list[int]:
        return self.operands[node]

    def input_seeds(self) -> list[tuple[int, int]]:
        return [(k, bit) for k, bit in enumerate(self.input_bits) if bit >= 0]

    def output_seeds(self) -> list[list[int]]:
        return self.outputs

    def is_member(self, node: int) -> bool:
        return self.input_bits[node] < 0
