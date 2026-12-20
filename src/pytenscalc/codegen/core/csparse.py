"""Declaration of computations and their dependency analysis (port of ``@csparse``, vectorized level).

A :class:`CSparse` object collects

- *sets*: variables whose values are given by the user;
- *gets*: expressions whose values are returned to the user;
- *copies*: assignments of the values of expressions to variables (e.g. an iteration step).

The *input variables* are the variables that are set or copied into; every variable the gets and
copies use must be one. Each starts as NaN until its first set or copy.

:meth:`CSparse.graph` then builds a table of the unique nodes needed (de-duplicated by structural
key; the table belongs to this object, there is no global table) and groups the nodes as
``dependencyGroups.m`` does: nodes that depend on the same inputs and are needed by the same outputs
form a group, so that after a set or a copy only the groups that depend on it are recomputed, and a
get only computes the groups it needs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ...symbolic.constructors import as_expression
from ...symbolic.node import Expression, ExpressionKey
from ...symbolic.slices import sink_slices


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
    """Unique nodes of a computation, in topological order, with their dependency groups.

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


class CSparse:
    """Collects the sets, gets and copies of a computation (TensCalc's ``csparse``).

    Attributes:
        sets (list[SetDeclaration]): declared sets.
        gets (list[GetDeclaration]): declared gets.
        copies (list[CopyDeclaration]): declared copies.
        sink_slices (bool): rewrite entry-by-entry functions of overlapping slices of one tensor
            as slices of one function (:func:`~pytenscalc.symbolic.slices.sink_slices`) when the
            graph is built.
    """

    sets: list[SetDeclaration]
    gets: list[GetDeclaration]
    copies: list[CopyDeclaration]
    sink_slices: bool

    def __init__(self) -> None:
        self.sets = []
        self.gets = []
        self.copies = []
        self.sink_slices = True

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
        """Build the table of unique nodes and the dependency groups.

        Returns:
            Graph: the graph.
        """
        declared = [e for d in self.gets for e in d.expressions]
        declared += [e for d in self.copies for e in d.sources]
        roots = sink_slices(declared)[0] if self.sink_slices else declared
        nodes: list[Expression] = []
        index: dict[ExpressionKey, int] = {}
        operands: list[list[int]] = []
        for root in roots:
            stack: list[tuple[Expression, bool]] = [(root, False)]
            while stack:
                node, expanded = stack.pop()
                key = node.key
                if key in index:
                    continue
                if expanded:
                    index[key] = len(nodes)
                    nodes.append(node)
                    operands.append([index[op.key] for op in node.operands])
                else:
                    stack.append((node, True))
                    stack.extend((op, False) for op in reversed(node.operands))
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

        # outputs (gets and copies) that need each node
        outputs: list[tuple[str, list[Expression]]] = [(d.name, d.expressions) for d in self.gets]
        outputs += [(d.name, d.sources) for d in self.copies]
        needed_by: list[set[str]] = [set() for _ in nodes]
        for name, expressions in outputs:
            stack_indices = [index[e.key] for e in expressions]
            seen: set[int] = set()
            while stack_indices:
                k = stack_indices.pop()
                if k in seen:
                    continue
                seen.add(k)
                needed_by[k].add(name)
                stack_indices.extend(operands[k])

        graph = Graph(nodes, index, operands, inputs)
        signature_group: dict[tuple[frozenset[str], frozenset[str]], int] = {}
        for k, node in enumerate(nodes):
            if node.kind == "variable":
                continue
            signature = (inputs[k], frozenset(needed_by[k]))
            group = signature_group.setdefault(signature, len(graph.groups))
            if group == len(graph.groups):
                graph.groups.append([])
                graph.group_inputs.append(inputs[k])
            graph.groups[group].append(k)
            graph.group_of[k] = group
        graph.groups, graph.group_inputs, graph.group_of = _sort_groups(graph)
        for name, _ in outputs:
            graph.output_groups[name] = sorted(
                {
                    graph.group_of[k]
                    for k, users in enumerate(needed_by)
                    if name in users and k in graph.group_of
                }
            )
        return graph


def _sort_groups(
    graph: Graph,
) -> tuple[list[list[int]], list[frozenset[str]], dict[int, int]]:
    """Order the groups topologically (a group comes after the groups it uses).

    Args:
        graph (Graph): graph with unsorted groups.

    Returns:
        tuple: groups, their inputs and the group of each node, renumbered.
    """
    count = len(graph.groups)
    uses: list[set[int]] = [set() for _ in range(count)]
    for group, members in enumerate(graph.groups):
        for k in members:
            for operand in graph.operands[k]:
                other = graph.group_of.get(operand)
                if other is not None and other != group:
                    uses[group].add(other)
    order: list[int] = []
    state = [0] * count  # 0: new, 1: visiting, 2: done
    for start in range(count):
        if state[start]:
            continue
        stack = [(start, iter(sorted(uses[start])))]
        state[start] = 1
        while stack:
            group, iterator = stack[-1]
            nxt = next(iterator, None)
            if nxt is None:
                stack.pop()
                state[group] = 2
                order.append(group)
            elif state[nxt] == 0:
                state[nxt] = 1
                stack.append((nxt, iter(sorted(uses[nxt]))))
            elif state[nxt] == 1:
                raise RuntimeError("internal error: cycle between dependency groups")
    renumber = {old: new for new, old in enumerate(order)}
    groups = [graph.groups[old] for old in order]
    group_inputs = [graph.group_inputs[old] for old in order]
    group_of = {k: renumber[g] for k, g in graph.group_of.items()}
    return groups, group_inputs, group_of
