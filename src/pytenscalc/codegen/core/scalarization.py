"""Sparsity patterns and scalar instructions (port of ``computeScalarInstructions.m`` and
``sparsity_*.m`` in ``@csparse``): from the tensor graph to the *scalar graph*, with one node per
number.

Each node of a :class:`~pytenscalc.codegen.core.computation.Graph` gets

- the *structural nonzeros* of its value, as sorted row-major linear indices
  (``numpy.ravel_multi_index`` order), and
- for each nonzero, the id of the scalar instruction that computes it.

Entries that are not listed are structurally zero. The instructions live in an
:class:`InstructionTable` that belongs to one computation: identical instructions are stored once, after the operands of
commutative instructions are put in a canonical order (``csparse.normalize``). Instruction ids are
in topological order: an instruction's operands always have smaller ids.

The instructions are executed by :func:`pytenscalc.codegen.core.interpreter.run_instructions`.

Instruction types and their parameters (operands are instruction ids):

======================== ====================== ====================================================
type                     parameters             value
======================== ====================== ====================================================
``set``                  (variable name, index) entry ``index`` (row-major) of a variable
``load``                 value                  a constant
``sum``                  signs                  ``sum(sign[k] * x[k])``
``sumprod``              (factors, terms)       ``sum`` over terms of the product of ``factors``
                                                operands (operands stored term by term)
``div``                  None                   ``x[0] / x[1]``
``componentwise``        (name, parameters)     registered function of ``x[0]``
``plus_sqr``             None                   ``sum(x[k] ** 2)``
``min``/``max``          None                   smallest/largest operand
``min0``/``max0``        None                   same, including a zero (structural zeros in the
                                                operands)
``abs``                  None                   ``abs(x[0])``
``max_abs``              None                   largest absolute value of the operands
``all``/``any``          None                   1.0 when all/any of the operands are nonzero, else
                                                0.0
``largest_step``         None                   operands are pairs ``(x, dx)``: the largest step
                                                ``a <= max float`` with ``x + a dx >= 0``
                                                (``min(-x/dx)`` over ``dx < 0``)
``plus_minus_dot``       None                   ``x[0] - sum(x[1+2k] * x[2+2k])``
``minus_dot``            None                   ``-sum(x[2k] * x[1+2k])``
``plus_minus_dot_div``   None                   ``(x[0] - sum(x[2+2k] * x[3+2k])) / x[1]``
``minus_dot_div``        None                   ``-sum(x[1+2k] * x[2+2k]) / x[0]``
``guard_pivot``          threshold ``c``        ``x[0]``, or ``c x[1]`` with the sign of ``x[0]``
                                                when ``|x[0]| < c x[1]`` (``x[1]``: largest
                                                ``|A|`` in the pivot's column)
``opaque``               None                   an entry whose computation is not scalarized
                                                (only with ``patterns_only``; cannot be run)
======================== ====================== ====================================================

``plus_minus_dot`` to ``guard_pivot`` come from the factorizations and the triangular solves
(:mod:`pytenscalc.codegen.core.factorizations`).

With ``patterns_only`` (:func:`scalarize`), for formats that compute some nodes without their
scalar instructions (:class:`pytenscalc.codegen.backends.python.formats.SparseFormat`), only the
patterns of those nodes are computed, and each of their nonzeros gets its own ``opaque``
instruction: the nodes whose operands have no structural zeros (computed densely), and the
factorizations and solves (factored at run time), whose patterns come from a symbolic
factorization that creates no instructions. The build then grows with the number of nonzeros,
not with the number of scalar operations.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ...symbolic.affine import expand_index, expand_subscripts
from ...symbolic.componentwise import function
from ...symbolic.constructors import constant_array
from ...symbolic.linalg import lu_thresholds
from ...symbolic.node import (
    FACTOR_PARTS,
    FACTORIZATION_KINDS,
    FACTORIZATION_USES,
    Expression,
    ExpressionKey,
)
from .computation import Computation, Graph

INSTRUCTION_TYPES: frozenset[str] = frozenset(
    {
        "set",
        "load",
        "sum",
        "sumprod",
        "div",
        "componentwise",
        "plus_sqr",
        "min",
        "max",
        "min0",
        "max0",
        "where",
        "abs",
        "max_abs",
        "all",
        "any",
        "largest_step",
        "plus_minus_dot",
        "minus_dot",
        "plus_minus_dot_div",
        "minus_dot_div",
        "guard_pivot",
        "opaque",
    }
)

# kinds whose value has no structural zeros when their operands have none
_DENSE_KINDS: frozenset[str] = frozenset(
    {"plus", "tprod", "rdivide", "componentwise", "min2", "max2", "where"}
)

# instructions whose operands can be sorted without changing the value
_SYMMETRIC_TYPES: frozenset[str] = frozenset(
    {"plus_sqr", "min", "max", "min0", "max0", "max_abs", "all", "any"}
)

# dot products: number of leading operands that stay in place, before the pairs
_DOT_TYPES: dict[str, int] = {
    "plus_minus_dot": 1,
    "minus_dot": 0,
    "plus_minus_dot_div": 2,
    "minus_dot_div": 1,
}

# factorizations, and the kinds that use them (codegen/core/factorizations.py)
_FACTORIZATION_KINDS: frozenset[str] = FACTORIZATION_KINDS | FACTORIZATION_USES | FACTOR_PARTS

# kinds whose value is that of their only operand
_ALIAS_KINDS: frozenset[str] = frozenset({"iszero", "ispositive", "ispositivedefinite", "as_dense"})


class InstructionTable:
    """Scalar instructions of one computation, without duplicates.

    Attributes:
        types (list[str]): type of each instruction.
        parameters (list[Any]): parameters of each instruction (hashable).
        operands (list[tuple[int, ...]]): operands (instruction ids) of each instruction.
        index (dict[tuple[str, Any, tuple[int, ...]], int]): id of each unique instruction.
        merge (bool): whether identical instructions are stored once (False only to measure
            what the merging saves).
    """

    types: list[str]
    parameters: list[Any]
    operands: list[tuple[int, ...]]
    index: dict[tuple[str, Any, tuple[int, ...]], int]
    merge: bool

    def __init__(self, merge: bool = True) -> None:
        self.types = []
        self.parameters = []
        self.operands = []
        self.index = {}
        self.merge = merge

    def __len__(self) -> int:
        return len(self.types)

    def add(
        self,
        type_: str,
        parameters: Any = None,
        operands: Iterable[int | np.integer] = (),
    ) -> int:
        """Add an instruction, or find an identical one.

        ``set`` instructions are never merged.

        Args:
            type_ (str): instruction type (one of :data:`INSTRUCTION_TYPES`).
            parameters (Any): its parameters (hashable).
            operands (Iterable[int | np.integer]): ids of its operands.

        Returns:
            int: the id of the instruction.
        """
        if type_ not in INSTRUCTION_TYPES:
            raise ValueError(f"unknown instruction type {type_!r}")
        operand_ids = tuple(int(k) for k in operands)
        if any(k < 0 or k >= len(self.types) for k in operand_ids):
            raise ValueError(f"instruction {type_} has an operand that does not exist yet")
        parameters, operand_ids = _normalize(type_, parameters, operand_ids)
        key = (type_, parameters, operand_ids)
        if type_ != "set" and self.merge:
            found = self.index.get(key)
            if found is not None:
                return found
        new = len(self.types)
        self.types.append(type_)
        self.parameters.append(parameters)
        self.operands.append(operand_ids)
        if type_ != "set":
            self.index[key] = new
        return new

    def add_sets(self, name: str, size: int) -> np.ndarray:
        """Add the ``set`` instructions of all the entries of a variable, in one call.

        Same as ``[self.add("set", (name, i)) for i in range(size)]``, without the cost of one
        call per entry (minutes for millions of entries).

        Args:
            name (str): name of the variable.
            size (int): number of its entries.

        Returns:
            np.ndarray: the ids of the instructions, of entries 0, 1, ...; shape: (size,).
        """
        start = len(self.types)
        self.types.extend(["set"] * size)
        self.parameters.extend((name, i) for i in range(size))
        self.operands.extend([()] * size)
        return np.arange(start, start + size, dtype=np.int64)  # shape: (size,)

    def add_opaque(self, size: int) -> np.ndarray:
        """Add ``size`` new ``opaque`` instructions (never merged), in one call.

        Args:
            size (int): number of instructions.

        Returns:
            np.ndarray: their ids; shape: (size,).
        """
        start = len(self.types)
        self.types.extend(["opaque"] * size)
        self.parameters.extend([None] * size)
        self.operands.extend([()] * size)
        return np.arange(start, start + size, dtype=np.int64)  # shape: (size,)

    def counts(self) -> dict[str, int]:
        """Number of instructions of each type.

        Returns:
            dict[str, int]: the counts.
        """
        result: dict[str, int] = {}
        for type_ in self.types:
            result[type_] = result.get(type_, 0) + 1
        return result


def _normalize(type_: str, parameters: Any, operands: tuple[int, ...]) -> tuple[Any, tuple]:
    """Canonical order of the operands of commutative instructions (``csparse.normalize``).

    Args:
        type_ (str): instruction type.
        parameters (Any): its parameters.
        operands (tuple[int, ...]): its operands.

    Returns:
        tuple[Any, tuple[int, ...]]: the parameters and operands, reordered.
    """
    if type_ in _SYMMETRIC_TYPES:
        return parameters, tuple(sorted(operands))
    if type_ == "sum":
        pairs = sorted(zip(operands, parameters))
        return tuple(sign for _, sign in pairs), tuple(k for k, _ in pairs)
    if type_ == "sumprod":
        factors, terms = parameters
        products = sorted(
            tuple(sorted(operands[t * factors : (t + 1) * factors])) for t in range(terms)
        )
        return parameters, tuple(k for product in products for k in product)
    if type_ == "largest_step":
        pairs = sorted(zip(operands[0::2], operands[1::2]))
        return parameters, tuple(k for pair in pairs for k in pair)
    if type_ in _DOT_TYPES:
        head = _DOT_TYPES[type_]
        rest = operands[head:]
        pairs = sorted(tuple(sorted(pair)) for pair in zip(rest[0::2], rest[1::2]))
        return parameters, operands[:head] + tuple(k for pair in pairs for k in pair)
    return parameters, operands


@dataclass
class Sparsity:
    """Structural nonzeros of a tensor and the instructions that compute them.

    Attributes:
        shape (tuple[int, ...]): shape of the tensor.
        indices (np.ndarray): sorted row-major linear indices of the nonzeros; shape: (nnz,).
        instructions (np.ndarray): instruction id of each nonzero; shape: same as indices.shape.
    """

    shape: tuple[int, ...]
    indices: np.ndarray
    instructions: np.ndarray

    @property
    def nnz(self) -> int:
        """int: number of structural nonzeros."""
        return len(self.indices)

    def subscripts(self) -> np.ndarray:
        """Subscripts of the nonzeros.

        Returns:
            np.ndarray: shape: (len(shape), nnz).
        """
        if not self.shape:
            return np.zeros((0, self.nnz), dtype=np.int64)
        return np.array(np.unravel_index(self.indices, self.shape), dtype=np.int64).reshape(
            len(self.shape), -1
        )

    def value(self, instruction_values: np.ndarray) -> np.ndarray:
        """Dense value of the tensor.

        Args:
            instruction_values (np.ndarray): value of each instruction, from
                :func:`run_instructions`.

        Returns:
            np.ndarray: the tensor; shape: self.shape.
        """
        result = np.zeros(self.shape)  # shape: self.shape
        result.flat[self.indices] = instruction_values[self.instructions]
        return result


def _sparsity(shape: tuple[int, ...], indices: Any, instructions: Any) -> Sparsity:
    """Sparsity with the nonzeros sorted by linear index.

    Args:
        shape (tuple[int, ...]): shape of the tensor.
        indices (Any): linear indices (distinct).
        instructions (Any): instruction of each index.

    Returns:
        Sparsity: the sparsity.
    """
    indices = np.asarray(indices, dtype=np.int64).reshape(-1)
    instructions = np.asarray(instructions, dtype=np.int64).reshape(-1)
    order = np.argsort(indices, kind="stable")
    return Sparsity(shape, indices[order], instructions[order])


def _ravel(subscripts: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Row-major linear indices of subscripts (works for scalars).

    Args:
        subscripts (np.ndarray): shape: (len(shape), n).
        shape (tuple[int, ...]): shape of the tensor.

    Returns:
        np.ndarray: shape: (n,).
    """
    if not shape:
        return np.zeros(subscripts.shape[1], dtype=np.int64)
    return np.asarray(np.ravel_multi_index(tuple(subscripts), shape), dtype=np.int64)


def _group_starts(keys: np.ndarray) -> np.ndarray:
    """Start of each run of equal values in a sorted array, followed by its length.

    Args:
        keys (np.ndarray): sorted values; shape: (n,).

    Returns:
        np.ndarray: shape: (number of runs + 1,).
    """
    if len(keys) == 0:
        return np.zeros(1, dtype=np.int64)
    starts = np.flatnonzero(np.diff(keys)) + 1
    return np.concatenate([[0], starts, [len(keys)]]).astype(np.int64)


def _join(rows: np.ndarray, sorted_keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pair each row with every entry of a sorted key array that has the row's key.

    Args:
        rows (np.ndarray): keys of the rows; shape: (n,).
        sorted_keys (np.ndarray): sorted keys of the entries; shape: (m,).

    Returns:
        tuple[np.ndarray, np.ndarray]: for each pair, the row and the position in
        ``sorted_keys``.
    """
    low = np.searchsorted(sorted_keys, rows, side="left")
    high = np.searchsorted(sorted_keys, rows, side="right")
    counts = high - low
    row_of_pair = np.repeat(np.arange(len(rows), dtype=np.int64), counts)
    first_pair = np.cumsum(counts) - counts
    position = low[row_of_pair] + np.arange(len(row_of_pair)) - first_pair[row_of_pair]
    return row_of_pair, position.astype(np.int64)


@dataclass
class Scalarization:
    """Scalar instructions of a computation.

    Attributes:
        graph (Graph): the vectorized graph.
        table (InstructionTable): the instructions.
        sparsities (list[Sparsity]): sparsity of each node of ``graph``.
        patterns_only (bool): whether some nodes have only their patterns (``opaque``
            instructions).
    """

    graph: Graph
    table: InstructionTable = field(default_factory=InstructionTable)
    sparsities: list[Sparsity] = field(default_factory=list)
    patterns_only: bool = False

    def sparsity_of(self, expression: Expression) -> Sparsity:
        """Sparsity of a node of the graph.

        Args:
            expression (Expression): a node of the graph.

        Returns:
            Sparsity: its sparsity.
        """
        return self.sparsities[self.graph.index[ExpressionKey(expression)]]


def scalarize(
    code: Computation | Graph,
    patterns_only: bool = False,
    ldl_ordering: str = "minimum_degree",
    typical_inputs: Mapping[str, Any] | None = None,
) -> Scalarization:
    """Compute the sparsity and the scalar instructions of every node.

    Args:
        code (Computation | Graph): a computation, or its graph.
        patterns_only (bool): compute only the patterns of the nodes whose operands have no
            structural zeros, of the factorizations and of the solves, with ``opaque``
            instructions (see the module's docstring); the instructions cannot then be run.
        ldl_ordering (str): the ordering of the ``ldl`` nodes (``"minimum_degree"`` or
            ``"grouped"``, see :mod:`~pytenscalc.codegen.core.factorizations`).
        typical_inputs (Mapping[str, Any] | None): values of the input variables at a typical
            instance: the pivot order of each ``lu`` node comes from its matrix there, instead of
            random values (an ``lu`` whose matrix needs a variable without a value keeps the
            random values).

    Returns:
        Scalarization: the instructions and the sparsity of each node.
    """
    graph = code.graph() if isinstance(code, Computation) else code
    result = Scalarization(graph, patterns_only=patterns_only)
    for k, node in enumerate(graph.nodes):
        operands = [result.sparsities[i] for i in graph.operands[k]]
        sparsity = (
            _pattern_node(node, operands, result.table, ldl_ordering) if patterns_only else None
        )
        if sparsity is None:
            sparsity = _scalarize_node(node, operands, result.table, ldl_ordering, typical_inputs)
        if sparsity.shape != node.shape:
            raise RuntimeError(f"internal error: sparsity of {node.kind} has the wrong shape")
        result.sparsities.append(sparsity)
    return result


def _pattern_node(
    node: Expression,
    args: list[Sparsity],
    table: InstructionTable,
    ldl_ordering: str = "minimum_degree",
) -> Sparsity | None:
    """Pattern of a node, with ``opaque`` instructions, or None for a node scalarized as usual.

    Args:
        node (Expression): the node.
        args (list[Sparsity]): sparsity of each operand.
        table (InstructionTable): table where instructions are added.
        ldl_ordering (str): the ordering of an ``ldl`` node.

    Returns:
        Sparsity | None: the sparsity of the node.
    """
    from . import factorizations

    kind = node.kind
    size = math.prod(node.shape)
    if (
        kind in _DENSE_KINDS
        and size > 0
        and args
        and all(0 < x.nnz == math.prod(x.shape) for x in args)
    ):
        return Sparsity(node.shape, np.arange(size, dtype=np.int64), table.add_opaque(size))
    if kind in ("ldl", "lu", "lu_sym"):
        return factorizations.factorize_pattern(kind, args[0], table, ldl_ordering)
    if kind in ("solve", "mrdivide", "inv", "traceinv", "det", "logdet"):
        if kind in ("inv", "traceinv", "det", "logdet") and not isinstance(
            args[0], factorizations.FactorSparsity
        ):
            return None  # raises the usual error
        if kind in ("det", "logdet", "traceinv"):
            return Sparsity((), np.zeros(1, dtype=np.int64), table.add_opaque(1))
        if kind == "inv":
            return factorizations.solve_pattern(
                args[0], factorizations.identity(args[0].n, table), table
            )
        if kind == "solve":
            a, b = args
        else:
            b, y = args
            a = _sparsity(
                y.shape[::-1], _ravel(y.subscripts()[::-1], y.shape[::-1]), y.instructions
            )
        if not isinstance(a, factorizations.FactorSparsity):
            a = factorizations.factorize_pattern("lu", a, table)
        rows = b.shape[0]
        b_matrix = Sparsity((rows, math.prod(b.shape) // rows), b.indices, b.instructions)
        x = factorizations.solve_pattern(a, b_matrix, table)
        return Sparsity(node.shape, x.indices, x.instructions)
    return None


def _scalarize_node(
    node: Expression,
    args: list[Sparsity],
    table: InstructionTable,
    ldl_ordering: str = "minimum_degree",
    typical_inputs: Mapping[str, Any] | None = None,
) -> Sparsity:
    """Sparsity and instructions of one node, given those of its operands.

    Args:
        node (Expression): the node.
        args (list[Sparsity]): sparsity of each operand.
        table (InstructionTable): table where instructions are added.
        ldl_ordering (str): the ordering of an ``ldl`` node.
        typical_inputs (Mapping[str, Any] | None): values of the input variables, for the pivot
            order of an ``lu`` node (:func:`scalarize`).

    Returns:
        Sparsity: the sparsity of the node.
    """
    kind = node.kind
    shape = node.shape
    size = math.prod(shape)
    if kind == "variable":
        instructions = table.add_sets(node.name, size)  # shape: (size,)
        return Sparsity(shape, np.arange(size, dtype=np.int64), instructions)
    if kind == "constant":
        values = constant_array(node).reshape(-1)
        indices = np.flatnonzero(values)
        return _sparsity(shape, indices, [table.add("load", float(values[i])) for i in indices])
    if kind == "zeros":
        return _sparsity(shape, [], [])
    if kind == "ones":
        one = table.add("load", 1.0)
        return _sparsity(shape, np.arange(size), np.full(size, one))
    if kind == "eye":
        half = math.prod(shape[: len(shape) // 2])
        one = table.add("load", 1.0)
        return _sparsity(shape, np.arange(half) * (half + 1), np.full(half, one))
    if kind in _ALIAS_KINDS:
        return Sparsity(shape, args[0].indices, args[0].instructions)
    if kind == "reshape":
        # row-major linear indices do not change
        return Sparsity(shape, args[0].indices, args[0].instructions)
    if kind == "ctranspose":
        subscripts = args[0].subscripts()[::-1]
        return _sparsity(shape, _ravel(subscripts, shape), args[0].instructions)
    if kind == "subsref":
        return _subsref(node, args[0])
    if kind == "vec2tensor":
        return _vec2tensor(node, args[0])
    if kind == "cat":
        return _cat(node, args)
    if kind == "plus":
        return _plus(node, args, table)
    if kind == "tprod":
        return _tprod(node, args, table)
    if kind == "rdivide":
        return _rdivide(node, args, table)
    if kind == "componentwise":
        return _componentwise(node, args[0], table)
    if kind == "sum_squares":
        if args[0].nnz == 0:
            return _sparsity(shape, [], [])
        return _sparsity(shape, [0], [table.add("plus_sqr", None, args[0].instructions)])
    if kind == "norminf":
        if args[0].nnz == 0:
            return _sparsity(shape, [], [])
        type_ = "abs" if args[0].nnz == 1 else "max_abs"
        return _sparsity(shape, [0], [table.add(type_, None, args[0].instructions)])
    if kind in ("min", "max", "all", "any"):
        return _reduce(node, args[0], table)
    if kind in ("min2", "max2"):
        return _min2_max2(node, args, table)
    if kind == "where":
        condition, x = args
        if condition.nnz == 0:  # a condition that is always 0
            return _sparsity(shape, [], []) if node.parameters else x
        c = int(condition.instructions[0])
        chosen = [table.add("where", node.parameters, (c, int(i))) for i in x.instructions]
        return _sparsity(shape, x.indices, chosen)
    if kind == "largest_step":
        return _clp(node, args, table)
    if kind in _FACTORIZATION_KINDS:
        return _factorization(node, args, table, ldl_ordering, typical_inputs)
    raise NotImplementedError(f"scalar instructions for {kind} are not implemented")


def _factorization(
    node: Expression,
    args: list[Sparsity],
    table: InstructionTable,
    ldl_ordering: str = "minimum_degree",
    typical_inputs: Mapping[str, Any] | None = None,
) -> Sparsity:
    """Factorizations, the solves and functions that use them
    (:mod:`pytenscalc.codegen.core.factorizations`).

    As in ``csparse.m``, ``inv(F)`` is ``F \\ eye`` and ``traceinv(F)`` its trace. A
    ``solve`` whose first operand is a matrix factorizes it with LU, and ``mrdivide(x, y)``
    solves ``y' z = x`` with the LU factorization of ``y'``.
    """
    from . import factorizations

    kind = node.kind
    if kind == "chol":
        raise NotImplementedError("scalar instructions for chol are not implemented (as TensCalc)")
    if kind in ("ldl", "lu", "lu_sym"):
        threshold = lu_thresholds(node)[0] if kind == "lu" else 0.0
        typical = None
        if kind == "lu" and typical_inputs is not None:
            from .interpreter import run_needed

            try:
                typical = run_needed(table, args[0].instructions, typical_inputs)
            except KeyError:  # a variable without a value: random values
                typical = None
        return factorizations.factorize(
            kind, args[0], table, threshold, ldl_ordering=ldl_ordering, typical_values=typical
        )
    if kind in ("solve", "mrdivide"):
        if kind == "solve":
            a, b = args
        else:
            b, y = args
            a = _sparsity(
                y.shape[::-1], _ravel(y.subscripts()[::-1], y.shape[::-1]), y.instructions
            )
        if not isinstance(a, factorizations.FactorSparsity):
            a = factorizations.factorize("lu", a, table)
        rows = b.shape[0]
        b_matrix = Sparsity((rows, math.prod(b.shape) // rows), b.indices, b.instructions)
        x = factorizations.solve(a, b_matrix, table)
        return Sparsity(node.shape, x.indices, x.instructions)
    factor = args[0]
    if not isinstance(factor, factorizations.FactorSparsity):
        raise TypeError(f"{kind} needs a factorization")
    if kind == "det":
        return factorizations.determinant(factor, table)
    if kind == "logdet":
        return factorizations.log_determinant(factor, table)
    if kind in ("inv", "traceinv"):
        inverse = factorizations.solve(factor, factorizations.identity(factor.n, table), table)
        if kind == "inv":
            return inverse
        return factorizations.trace(inverse, table)
    return factorizations.factor_part(kind, factor, table)


def _subsref(node: Expression, x: Sparsity) -> Sparsity:
    """Subtensor with given subscripts along each dimension (repetitions allowed)."""
    rows = np.arange(x.nnz, dtype=np.int64)  # nonzero of x behind each output entry
    output = np.zeros((len(node.shape), x.nnz), dtype=np.int64)
    subscripts_x = x.subscripts()
    for axis, kept in enumerate(node.parameters):
        kept = expand_index(kept)
        order = np.argsort(kept, kind="stable")  # output positions sorted by input subscript
        row_of_pair, position = _join(subscripts_x[axis, rows], kept[order])
        rows = rows[row_of_pair]
        output = output[:, row_of_pair]
        output[axis] = order[position]
    return _sparsity(node.shape, _ravel(output, node.shape), x.instructions[rows])


def _vec2tensor(node: Expression, x: Sparsity) -> Sparsity:
    """Expand one dimension into several, placing its entries at given subscripts."""
    axis, new_dims, subs = node.parameters
    subs = expand_subscripts(subs, len(new_dims))  # shape: (n, len(new dims))
    subscripts = x.subscripts()
    output = np.concatenate(
        [subscripts[:axis], subs[subscripts[axis]].T, subscripts[axis + 1 :]], axis=0
    )
    return _sparsity(node.shape, _ravel(output, node.shape), x.instructions)


def _cat(node: Expression, args: list[Sparsity]) -> Sparsity:
    """Concatenation along one dimension."""
    axis = node.parameters
    indices = []
    instructions = []
    offset = 0
    for x in args:
        subscripts = x.subscripts()
        subscripts[axis] += offset
        offset += x.shape[axis]
        indices.append(_ravel(subscripts, node.shape))
        instructions.append(x.instructions)
    return _sparsity(node.shape, np.concatenate(indices), np.concatenate(instructions))


def _union(args: list[Sparsity]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Union of the nonzeros of tensors of the same shape.

    Args:
        args (list[Sparsity]): the tensors.

    Returns:
        tuple[np.ndarray, list[np.ndarray]]: sorted indices of the union and, for each tensor,
        the instruction at each index of the union (-1 where structurally zero).
    """
    indices = np.unique(np.concatenate([x.indices for x in args] + [np.zeros(0, np.int64)]))
    columns = []
    for x in args:
        column = np.full(len(indices), -1, dtype=np.int64)
        column[np.searchsorted(indices, x.indices)] = x.instructions
        columns.append(column)
    return indices.astype(np.int64), columns


def _plus(node: Expression, args: list[Sparsity], table: InstructionTable) -> Sparsity:
    """Signed sum of tensors of the same shape (``sparsity_plus.m``)."""
    indices, columns = _union(args)
    signs = node.op_parameters
    instructions = np.empty(len(indices), dtype=np.int64)
    for j in range(len(indices)):
        terms = [(int(column[j]), sign) for column, sign in zip(columns, signs) if column[j] >= 0]
        if len(terms) == 1 and terms[0][1] > 0:
            instructions[j] = terms[0][0]
        else:
            operands = tuple(k for k, _ in terms)
            instructions[j] = table.add("sum", tuple(s for _, s in terms), operands)
    return Sparsity(node.shape, indices, instructions)


def _tprod(node: Expression, args: list[Sparsity], table: InstructionTable) -> Sparsity:
    """Tensor product with summations (``sparsity_tprod.m``).

    The nonzeros of the operands are joined on their shared labels, starting from the operand with
    fewest nonzeros. Each output nonzero then gets one ``sumprod`` instruction (or the operand's
    own instruction for a lone factor).
    """
    sum_sizes = node.parameters
    output_ndim = len(node.shape)
    # label -> size; outputs have labels 1, 2, ..., sums -1, -2, ...
    sizes = {k + 1: n for k, n in enumerate(node.shape)}
    sizes.update({-(k + 1): n for k, n in enumerate(sum_sizes)})

    # each operand as (labels, subscripts per label, instructions), with repeated labels removed
    factors = []
    for x, labels in zip(args, node.op_parameters):
        subscripts = x.subscripts()
        instructions = x.instructions
        labels = list(labels)
        unique_labels: list[int] = []
        rows: list[np.ndarray] = []
        keep = np.ones(x.nnz, dtype=bool)
        for axis, label in enumerate(labels):
            if label in unique_labels:  # repeated label: keep the diagonal
                keep &= subscripts[axis] == rows[unique_labels.index(label)]
            else:
                unique_labels.append(label)
                rows.append(subscripts[axis])
        factors.append(
            (unique_labels, [r[keep] for r in rows], instructions[keep]),
        )

    order = sorted(range(len(factors)), key=lambda i: len(factors[i][2]))
    covered: dict[int, np.ndarray] = {}  # label -> its subscript in each row of the join
    instruction_columns: list[np.ndarray | None] = [None] * len(factors)
    n_rows = 1
    for i in order:
        labels, subscripts, instructions = factors[i]
        shared = [label for label in labels if label in covered]
        shared_shape = tuple(sizes[label] for label in shared)
        if shared:
            row_keys = _ravel(np.array([covered[label] for label in shared]), shared_shape)
            entry_keys = _ravel(
                np.array([subscripts[labels.index(label)] for label in shared]), shared_shape
            )
        else:
            row_keys = np.zeros(n_rows, dtype=np.int64)
            entry_keys = np.zeros(len(instructions), dtype=np.int64)
        entry_order = np.argsort(entry_keys, kind="stable")
        row_of_pair, position = _join(row_keys, entry_keys[entry_order])
        entry = entry_order[position]
        covered = {label: values[row_of_pair] for label, values in covered.items()}
        instruction_columns = [
            None if column is None else column[row_of_pair] for column in instruction_columns
        ]
        for label, values in zip(labels, subscripts):
            if label not in covered:
                covered[label] = values[entry]
        instruction_columns[i] = instructions[entry]
        n_rows = len(row_of_pair)

    output_subscripts = np.array(
        [covered[k + 1] for k in range(output_ndim)], dtype=np.int64
    ).reshape(output_ndim, n_rows)
    output_keys = _ravel(output_subscripts, node.shape)
    products = np.array(instruction_columns, dtype=np.int64).reshape(len(factors), n_rows)
    row_order = np.argsort(output_keys, kind="stable")
    output_keys = output_keys[row_order]
    products = products[:, row_order]
    starts = _group_starts(output_keys)
    n_factors = len(factors)
    instructions = np.empty(len(starts) - 1, dtype=np.int64)
    for j in range(len(starts) - 1):
        terms = products[:, starts[j] : starts[j + 1]]  # shape: (factors, terms)
        if terms.shape == (1, 1):
            instructions[j] = terms[0, 0]
        else:
            operands = tuple(terms.T.reshape(-1))
            instructions[j] = table.add("sumprod", (n_factors, terms.shape[1]), operands)
    return Sparsity(node.shape, output_keys[starts[:-1]], instructions)


def _rdivide(node: Expression, args: list[Sparsity], table: InstructionTable) -> Sparsity:
    """Entry-by-entry division; the denominator must have no structural zeros."""
    numerator, denominator = args
    if denominator.nnz != math.prod(denominator.shape):
        raise ValueError("rdivide: the denominator has structural zeros (division by zero)")
    if not numerator.shape and denominator.shape:  # scalar / tensor
        if numerator.nnz == 0:
            return _sparsity(node.shape, [], [])
        pairs = [(numerator.instructions[0], d) for d in denominator.instructions]
        indices = denominator.indices
    elif not denominator.shape:  # tensor / scalar
        pairs = [(n, denominator.instructions[0]) for n in numerator.instructions]
        indices = numerator.indices
    else:
        positions = np.searchsorted(denominator.indices, numerator.indices)
        pairs = list(zip(numerator.instructions, denominator.instructions[positions]))
        indices = numerator.indices
    instructions = [table.add("div", None, pair) for pair in pairs]
    return _sparsity(node.shape, indices, instructions)


def _componentwise(node: Expression, x: Sparsity, table: InstructionTable) -> Sparsity:
    """Registered function applied to each entry (``sparsity_componentwise.m``)."""
    name, parameters = node.parameters
    with np.errstate(all="ignore"):
        zero_at_zero = function(name).numpy_function(np.zeros(()), *parameters) == 0
    if zero_at_zero:
        indices, operands = x.indices, x.instructions
    else:  # structural zeros become nonzeros: compute f(0)
        size = math.prod(node.shape)
        indices = np.arange(size, dtype=np.int64)
        operands = np.full(size, -1, dtype=np.int64)
        operands[x.indices] = x.instructions
        if np.any(operands < 0):
            operands[operands < 0] = table.add("load", 0.0)
    instructions = [table.add("componentwise", node.parameters, (k,)) for k in operands]
    return _sparsity(node.shape, indices, instructions)


def _reduce(node: Expression, x: Sparsity, table: InstructionTable) -> Sparsity:
    """min, max, all or any along some dimensions (``sparsity_min.m``, ``sparsity_max.m``)."""
    kind = node.kind
    axes = node.parameters
    kept_axes = [a for a in range(len(x.shape)) if a not in axes]
    reduced_size = math.prod(x.shape[a] for a in axes)
    subscripts = x.subscripts()
    keys = _ravel(subscripts[kept_axes], node.shape)
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    operands = x.instructions[order]
    starts = _group_starts(keys)
    indices = []
    instructions = []
    for j in range(len(starts) - 1):
        group = tuple(operands[starts[j] : starts[j + 1]])
        full = len(group) == reduced_size
        if kind == "all":
            if not full:
                continue  # a structural zero makes the result 0
            instruction = table.add("all", None, group)
        elif kind == "any":
            instruction = table.add("any", None, group)
        elif full and len(group) == 1:
            instruction = group[0]
        else:
            instruction = table.add(kind if full else kind + "0", None, group)
        indices.append(keys[starts[j]])
        instructions.append(instruction)
    return _sparsity(node.shape, indices, instructions)


def _min2_max2(node: Expression, args: list[Sparsity], table: InstructionTable) -> Sparsity:
    """Entry-by-entry minimum or maximum of two tensors (``sparsity_min2.m``)."""
    type_ = "min" if node.kind == "min2" else "max"
    indices, columns = _union(args)
    instructions = np.empty(len(indices), dtype=np.int64)
    for j in range(len(indices)):
        operands = tuple(int(column[j]) for column in columns if column[j] >= 0)
        full = len(operands) == len(columns)
        instructions[j] = table.add(type_ if full else type_ + "0", None, operands)
    return Sparsity(node.shape, indices, instructions)


def _clp(node: Expression, args: list[Sparsity], table: InstructionTable) -> Sparsity:
    """Largest step that keeps ``x + a dx >= 0`` (``sparsity_clp.m``).

    Pairs where ``dx`` is structurally zero impose no constraint. Where ``x`` is structurally zero
    and ``dx`` is not, ``x`` is loaded as 0 (TensCalc raises an error there).
    """
    x, dx = args
    positions = np.searchsorted(x.indices, dx.indices)
    positions = np.minimum(positions, max(x.nnz - 1, 0))
    operands: list[int] = []
    for position, index, step in zip(positions, dx.indices, dx.instructions):
        if x.nnz and x.indices[position] == index:
            operands += [int(x.instructions[position]), int(step)]
        else:
            operands += [table.add("load", 0.0), int(step)]
    return _sparsity(node.shape, [0], [table.add("largest_step", None, tuple(operands))])
