"""Value formats of the Python backend: how a generated class stores its values, and the code of
the operations on them.

The generated class (:func:`pytenscalc.codegen.backends.python.generate_python`) is the same for
every format: its sets, gets and copies, its ``_valid`` flags and one method per dependency group.
What depends on the storage is a :class:`ValueFormat`: the statement of each operation (the
factorizations and the solves with them included), the conversion of a dense value given to a set
into the stored value (``store``), and of a stored value into what a get returns (``output``).
Formats are named in :data:`VALUE_FORMATS`; each name is a value of the solvers' ``backend``
argument, so the solver tests run on all of them.
"""

from __future__ import annotations

import string
from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np

from ....symbolic.affine import expand_index, expand_subscripts
from ....symbolic.constructors import constant_array
from ....symbolic.node import FACTOR_PARTS, FACTORIZATION_KINDS, FACTORIZATION_USES, Expression
from ...core.computation import Computation, Graph

_LETTERS = string.ascii_letters


class ValueFormat(ABC):
    """Storage of the values of a generated Python class, and the code of the operations on them.

    A format is created for one computation, so it can analyze it first (for example to find the
    sparsity of each node). Each method returns Python source: an expression or a statement of a
    method of the generated class, where ``self`` is the instance. The generated module imports
    ``numpy as np`` and :mod:`pytenscalc.codegen.backends.python.runtime` as ``runtime``.

    Attributes:
        name (str): name of the format, a value of the solvers' ``backend`` argument.
        code (Computation): the declarations.
        graph (Graph): the vectorized graph of the computation.
        constants (list[str]): lines defining class-level constants of the generated class, added
            by :meth:`constant` and :meth:`data`.
        data_values (dict[str, Any]): values of the constants added by :meth:`data`, by name.
        imports (tuple[str, ...]): lines the generated module needs besides those of every format
            (it imports numpy as ``np`` and the Python backend's ``runtime``).
        jit_groups (bool): whether each dependency group is written as a pure function of the
            values it reads, jitted with ``jax.jit`` (the module must import ``functools`` and
            ``jax``), called by the group's method.
    """

    name: ClassVar[str]
    imports: ClassVar[tuple[str, ...]] = ()
    # whether each dependency group is a jitted pure function (JAX)
    jit_groups: ClassVar[bool] = False
    code: Computation
    graph: Graph
    constants: list[str]
    data_values: dict[str, Any]

    def __init__(self, code: Computation, graph: Graph) -> None:
        self.code = code
        self.graph = graph
        self.constants = []
        self.data_values = {}

    def constant(self, literal: str) -> str:
        """Define a class-level constant of the generated class.

        Args:
            literal (str): Python expression of its value, evaluated once, when the class is
                created.

        Returns:
            str: the expression that reads it in a method (``self._C<k>``).
        """
        name = f"_C{len(self.constants)}"
        self.constants.append(f"    {name} = {literal}")
        return f"self.{name}"

    def data(self, value: Any) -> str:
        """Define a class-level constant from a value computed at generation (index arrays, plans),
        kept out of the source: the module reads it from its global ``_DATA``, which
        :func:`pytenscalc.codegen.backends.python.compile_python` provides (and saves, pickled,
        next to a saved module).

        Args:
            value (Any): the value (picklable).

        Returns:
            str: the expression that reads it in a method (``self._D<k>``).
        """
        name = f"_D{len(self.data_values)}"
        self.data_values[name] = value
        self.constants.append(f"    {name} = _DATA[{name!r}]")
        return f"self.{name}"

    @staticmethod
    def rewrite(code: Computation) -> Computation:
        """The declarations whose graph the format computes, rewritten if the format needs it
        before the graph is built (the default keeps them).

        Args:
            code (Computation): the declarations.

        Returns:
            Computation: the declarations to generate.
        """
        return code

    @abstractmethod
    def statement(self, node: Expression, target: str, args: list[str]) -> str:
        """Statement computing one node of the graph, factorizations and solves included.

        Args:
            node (Expression): the node.
            target (str): where to assign its value (``self._v<k>``).
            args (list[str]): expressions of the stored values of its operands.

        Returns:
            str: the statement.
        """

    def convert(self, value: str) -> str:
        """Conversion of the argument of a set to a float array, before its shape is checked.

        Args:
            value (str): expression of the argument.

        Returns:
            str: the expression.
        """
        return f"np.asarray({value}, dtype=float)"

    @abstractmethod
    def initial(self, variable: Expression) -> str:
        """Stored value of a variable before its first set (NaN).

        Args:
            variable (Expression): the variable.

        Returns:
            str: the expression.
        """

    @abstractmethod
    def store(self, variable: Expression, value: str) -> str:
        """Stored value of a variable, from the value given to its set.

        Args:
            variable (Expression): the variable.
            value (str): expression of a dense float array of the variable's shape, which the
                caller may modify afterwards (so the stored value must not share its memory).

        Returns:
            str: the expression.
        """

    @abstractmethod
    def output(self, node: Expression, value: str) -> str:
        """What a get returns for a node: a new dense array of the node's shape, which the caller
        may modify, or a factorization.

        Args:
            node (Expression): the node.
            value (str): expression of its stored value.

        Returns:
            str: the expression.
        """

    def copy(self, source: Expression, destination: Expression, value: str) -> str:
        """Stored value of a variable that a copy assigns from the value of a node, which must not
        share memory with the node's value; by default through a dense array.

        Args:
            source (Expression): the node copied.
            destination (Expression): the variable assigned.
            value (str): expression of the stored value of the source.

        Returns:
            str: the expression.
        """
        return self.store(destination, self.output(source, value))


def _einsum_subscripts(node: Expression) -> str:
    def letter(label: int) -> str:
        return _LETTERS[label - 1] if label > 0 else _LETTERS[len(_LETTERS) // 2 - label - 1]

    inputs = ",".join("".join(letter(label) for label in labels) for labels in node.op_parameters)
    output = "".join(letter(k) for k in range(1, node.ndim + 1))
    return f"{inputs}->{output}"


def _array_literal(array: np.ndarray) -> str:
    return f"np.array({array.ravel().tolist()!r}, dtype=float).reshape({array.shape!r})"


class DenseFormat(ValueFormat):
    """Dense numpy arrays of the nodes' shapes, the reference format: ``np.einsum`` for ``tprod``,
    and the dense factorizations and solves of :mod:`pytenscalc.symbolic.evaluate`, whose
    factorization values are :class:`pytenscalc.symbolic.evaluate.Factorization`."""

    name: ClassVar[str] = "python"

    def statement(self, node: Expression, target: str, args: list[str]) -> str:
        kind = node.kind
        shape = node.shape
        if kind == "constant":
            return f"{target} = {self.constant(_array_literal(constant_array(node)))}"
        if kind == "zeros":
            return f"{target} = {self.constant(f'np.zeros({shape!r})')}"
        if kind == "ones":
            return f"{target} = {self.constant(f'np.ones({shape!r})')}"
        if kind == "eye":
            half = int(np.prod(shape[: len(shape) // 2], dtype=int))
            return f"{target} = {self.constant(f'np.eye({half}).reshape({shape!r})')}"
        if kind == "tprod":
            subscripts = _einsum_subscripts(node)
            return (
                f"{target} = np.einsum({subscripts!r}, {', '.join(args)}, optimize=True)"
                f".reshape({shape!r})"
            )
        if kind == "plus":
            terms = ""
            for k, (arg, sign) in enumerate(zip(args, node.op_parameters)):
                if k == 0:
                    terms = arg if sign > 0 else f"-{arg}"
                else:
                    terms += f" + {arg}" if sign > 0 else f" - {arg}"
            return f"{target} = {terms}"
        if kind == "subsref":
            index = (
                "np.ix_(" + ", ".join(repr(expand_index(s).tolist()) for s in node.parameters) + ")"
            )
            return f"{target} = {args[0]}[{self.constant(index)}]"
        if kind == "reshape":
            return f"{target} = {args[0]}.reshape({shape!r})"
        if kind == "cat":
            return f"{target} = np.concatenate([{', '.join(args)}], axis={node.parameters})"
        if kind == "as_dense":
            return f"{target} = {args[0]}"
        if kind == "ctranspose":
            return f"{target} = {args[0]}.T"
        if kind == "sum_squares":
            return f"{target} = np.sum(np.square({args[0]}))"
        if kind == "rdivide":
            return f"{target} = runtime.divide({args[0]}, {args[1]}, {shape!r})"
        if kind == "componentwise":
            name, parameters = node.parameters
            function = self.constant(f"staticmethod(runtime.componentwise_function({name!r}))")
            extra = "".join(f", {p!r}" for p in parameters)
            return f"{target} = {function}({args[0]}{extra})"
        # other operations (factorizations and solves included) go through the reference
        # implementation
        description = self.constant(
            f"runtime.Node({kind!r}, {shape!r}, {node.parameters!r}, {node.op_parameters!r})"
        )
        return f"{target} = runtime.apply({description}, {', '.join(args)})"

    def initial(self, variable: Expression) -> str:
        return f"np.full({variable.shape!r}, np.nan)"

    def store(self, variable: Expression, value: str) -> str:
        return f"{value}.copy()"

    def output(self, node: Expression, value: str) -> str:
        return f"runtime.output({value})"

    def copy(self, source: Expression, destination: Expression, value: str) -> str:
        return f"np.array({value}, dtype=float)"


# reductions whose instructions are grouped by their first operand (``starts``)
_REDUCTIONS = frozenset({"min", "max", "min0", "max0", "max_abs", "all", "any", "largest_step"})

# instructions the sparse format computes; the others (from the factorizations) make the node
# use the dense reference
_SPARSE_TYPES = _REDUCTIONS | {"sum", "sumprod", "plus_sqr", "div", "componentwise", "abs", "where"}


class SparseFormat(ValueFormat):
    """Fixed-pattern sparse format: the value of each node is
    the vector of its structural nonzeros, in the sorted row-major pattern found by scalarization
    (:mod:`pytenscalc.codegen.core.scalarization`), so no pattern is computed at run time.

    - An ordinary node is computed from its scalar instructions, batched by type into numpy index
      operations prepared at generation (:class:`runtime.NodePlan`): gathers, ``np.bincount`` for
      sums and the products of ``tprod``, ``reduceat`` for the reductions.
    - ``ldl`` is factored by QDLDL (``qdldl``, with its own ordering; refactoring keeps its
      ordering and symbolic analysis), unless ``ldl_l`` of the same factorization is computed: then
      by SuperLU without pivoting, with scalarization's ordering, so that ``L`` has its pattern.
      QDLDL may pivot on a zero diagonal entry before it is filled: once it fails, the
      factorization moves to SuperLU with scalarization's ordering, which pivots such an entry
      only after it is filled.
      ``lu`` and ``lu_sym`` use SciPy's ``splu`` (with pivoting), and the same ``ldl_l`` rule
      applies to ``lu_l`` and ``lu_u``. ``ldl_d`` is the ``D`` of the factorization used, so its
      entries depend on the ordering (its inertia does not).
    - A node with no structural zeros, whose operands have none either, is computed as in
      :class:`DenseFormat` (``np.einsum`` for ``tprod``): its nonzeros are its dense array,
      row-major, so no conversion is needed.
    - Anything else (``det``, ``logdet``, ``inv``, ``traceinv``, ``lu_d``, ``mrdivide``, and
      instructions of other types) is computed with the dense reference of
      :mod:`pytenscalc.symbolic.evaluate` and its nonzeros kept.

    Attributes:
        scalarization (Scalarization): the instructions and the sparsity of each node.
        fixed_factors (set[int]): factorization nodes whose factors are requested (``ldl_l``,
            ``lu_l``, ``lu_u``), factored with scalarization's ordering.
        dense_format (DenseFormat): writes the statements of the dense nodes.
    """

    name: ClassVar[str] = "python-sparse"
    scalarization: Any
    fixed_factors: set[int]
    dense_format: DenseFormat

    def __init__(self, code: Computation, graph: Graph) -> None:
        from ...core.scalarization import scalarize

        super().__init__(code, graph)
        self.scalarization = scalarize(graph, patterns_only=True)
        self.fixed_factors = {
            graph.operands[k][0]
            for k, node in enumerate(graph.nodes)
            if node.kind in ("ldl_l", "lu_l", "lu_u")
        }
        # writes the statements of dense nodes, with the same class-level constants
        self.dense_format = DenseFormat(code, graph)
        self.dense_format.constants = self.constants

    def _index(self, node: Expression) -> int:
        from ....symbolic.node import ExpressionKey

        return self.graph.index[ExpressionKey(node)]

    def statement(self, node: Expression, target: str, args: list[str]) -> str:
        from ...core.factorizations import FactorSparsity

        k = self._index(node)
        kind = node.kind
        sparsity = self.scalarization.sparsities[k]
        operands = [self.scalarization.sparsities[i] for i in self.graph.operands[k]]
        if kind in ("ldl", "lu", "lu_sym"):
            plan = self.data(self._factor_plan(kind, operands[0], sparsity, k))
            return f"{target} = runtime.factorize(self.__dict__.get({target[5:]!r}), {plan}, {args[0]})"
        if kind == "solve" and isinstance(operands[0], FactorSparsity):
            plan = self.data(self._solve_plan(operands[1], sparsity))
            return f"{target} = runtime.solve({args[0]}, {plan}, {args[1]})"
        if kind == "ldl_d" and isinstance(operands[0], FactorSparsity):
            return f"{target} = {args[0]}.diagonal()[{self.data(sparsity.indices)}]"
        if kind in ("ldl_l", "lu_l", "lu_u"):
            return f"{target} = {args[0]}.part({kind!r}, {self.data(sparsity.indices)})"
        if kind not in _FACTORIZATION_KINDS and all(
            x.nnz == int(np.prod(x.shape, dtype=np.int64)) for x in [sparsity, *operands]
        ):
            # no structural zeros: the nonzeros are the dense array, row-major
            dense_args = [f"{arg}.reshape({x.shape!r})" for arg, x in zip(args, operands)]
            statement = self.dense_format.statement(node, "value", dense_args)
            value = statement.removeprefix("value = ")
            return f"{target} = np.asarray({value}, dtype=float).reshape(-1)"
        plan = None if kind in _FACTORIZATION_KINDS else self._node_plan(k, operands, sparsity)
        if plan is None:
            return self._dense_statement(node, target, args, operands, sparsity)
        if plan.alias:
            return f"{target} = {args[0]}"
        return (
            f"{target} = runtime.evaluate_plan({self.data(plan)}{''.join(', ' + a for a in args)})"
        )

    def _dense_statement(self, node, target, args, operands, sparsity) -> str:
        """Statement computing a node with the dense reference, keeping its nonzeros."""
        dense_args = [
            f"runtime.dense_value({arg}, {self.data(x.indices)}, {x.shape!r})"
            for arg, x in zip(args, operands)
        ]
        description = self.constant(
            f"runtime.Node({node.kind!r}, {node.shape!r}, {node.parameters!r}, "
            f"{node.op_parameters!r})"
        )
        value = f"runtime.apply({description}, {', '.join(dense_args)})"
        return f"{target} = runtime.sparse_value({value}, {self.data(sparsity.indices)})"

    def _node_plan(self, k: int, operands: list, sparsity) -> Any:
        """Plan of an ordinary node, or None if one of its instructions is not supported."""
        from . import runtime

        table = self.scalarization.table
        position: dict[int, int] = {}
        offset = 0
        for x in operands:
            for j, instruction in enumerate(x.instructions):
                position.setdefault(int(instruction), offset + j)
            offset += x.nnz
        constants: list[float] = []

        def source(instruction: int) -> int | None:
            found = position.get(instruction)
            if found is None and table.types[instruction] == "load":
                found = position[instruction] = offset + len(constants)
                constants.append(float(table.parameters[instruction]))
            return found

        zero: list[int] = []

        def zero_source() -> int:
            if not zero:
                zero.append(offset + len(constants))
                constants.append(0.0)
            return zero[0]

        gather_outputs: list[int] = []
        gather_sources: list[int] = []
        computed: dict[tuple[str, Any], list[tuple[int, int]]] = {}
        for j, instruction in enumerate(sparsity.instructions):
            instruction = int(instruction)
            found = source(instruction)
            if found is not None:
                gather_outputs.append(j)
                gather_sources.append(found)
                continue
            type_ = table.types[instruction]
            if type_ not in _SPARSE_TYPES:
                return None
            if any(source(o) is None for o in table.operands[instruction]):
                return None
            parameter = None
            if type_ == "sumprod":
                parameter = table.parameters[instruction][0]
            elif type_ in ("componentwise", "where"):
                parameter = table.parameters[instruction]
            computed.setdefault((type_, parameter), []).append((j, instruction))

        groups = []
        for (type_, parameter), members in computed.items():
            outputs, sources, segments, starts, signs = [], [], [], [], []
            for m, (j, instruction) in enumerate(members):
                operand_sources = [position[o] for o in table.operands[instruction]]
                if type_ in ("min0", "max0"):
                    operand_sources.append(zero_source())
                outputs.append(j)
                starts.append(len(sources) // (2 if type_ == "largest_step" else 1))
                sources += operand_sources
                if type_ == "sumprod":
                    segments += [m] * table.parameters[instruction][1]
                elif type_ in ("sum", "plus_sqr"):
                    segments += [m] * len(operand_sources)
                if type_ == "sum":
                    signs += list(table.parameters[instruction])
            groups.append(
                runtime.InstructionGroup(
                    type_,
                    parameter,
                    np.array(outputs, dtype=np.int64),
                    np.array(sources, dtype=np.int64),
                    np.array(segments, dtype=np.int64),
                    np.array(starts, dtype=np.int64),
                    np.array(signs, dtype=float) if type_ == "sum" else None,
                )
            )
        operand_count = len(operands)
        alias = (
            operand_count == 1
            and not groups
            and not constants
            and len(gather_sources) == operands[0].nnz
            and gather_sources == list(range(operands[0].nnz))
        )
        all_gathered = not groups
        return runtime.NodePlan(
            size=sparsity.nnz,
            alias=alias,
            constants=np.array(constants, dtype=float),
            gather_outputs=None if all_gathered else np.array(gather_outputs, dtype=np.int64),
            gather_sources=np.array(gather_sources, dtype=np.int64),
            groups=groups,
        )

    def _factor_plan(self, kind: str, matrix, factor, k: int) -> Any:
        """Plan of a factorization: the stored entries (CSC) of the matrix, from its nonzeros."""
        from . import runtime

        n = matrix.shape[0]
        rows, columns = divmod(np.asarray(matrix.indices, dtype=np.int64), n)
        positions = np.arange(matrix.nnz, dtype=np.int64)
        fixed = k in self.fixed_factors
        upper = kind == "ldl" and not fixed
        if kind in ("ldl", "lu_sym"):
            lower = rows >= columns
            rows, columns, positions = rows[lower], columns[lower], positions[lower]
            if kind == "ldl":
                # every column of QDLDL's upper triangle needs its diagonal: explicit zeros
                missing = np.setdiff1d(np.arange(n), rows[rows == columns])
                rows = np.concatenate([rows, missing])
                columns = np.concatenate([columns, missing])
                positions = np.concatenate([positions, np.full(len(missing), matrix.nnz)])
            if not upper:  # both triangles
                strict = rows > columns
                rows, columns = (
                    np.concatenate([rows, columns[strict]]),
                    np.concatenate([columns, rows[strict]]),
                )
                positions = np.concatenate([positions, positions[strict]])
            else:  # the upper triangle: the lower one, transposed
                rows, columns = columns, rows
        order = np.lexsort((rows, columns))  # by column, then row
        rows, columns, positions = rows[order], columns[order], positions[order]
        indptr = np.searchsorted(columns, np.arange(n + 1)).astype(np.int64)
        if kind == "ldl":
            method = "fixed" if fixed else "qdldl"
        else:
            method = "fixed" if fixed else "splu"
        return runtime.FactorPlan(
            kind=kind,
            n=n,
            method=method,
            gather=positions,
            indices=rows,
            indptr=indptr,
            upper=upper,
            row_permutation=np.asarray(factor.row_permutation, dtype=np.int64),
            column_permutation=np.asarray(factor.column_permutation, dtype=np.int64),
        )

    def _solve_plan(self, right, solution) -> Any:
        from . import runtime

        n = right.shape[0]
        return runtime.SolvePlan(
            n=n,
            right_indices=np.asarray(right.indices, dtype=np.int64),
            right_size=int(np.prod(right.shape, dtype=np.int64)),
            indices=np.asarray(solution.indices, dtype=np.int64),
        )

    def initial(self, variable: Expression) -> str:
        return f"np.full({int(np.prod(variable.shape, dtype=np.int64))}, np.nan)"

    def store(self, variable: Expression, value: str) -> str:
        return f"{value}.reshape(-1).copy()"

    def output(self, node: Expression, value: str) -> str:
        from ...core.factorizations import FactorSparsity

        sparsity = self.scalarization.sparsity_of(node)
        if isinstance(sparsity, FactorSparsity):
            return f"{value}.dense()"
        indices = self.data(sparsity.indices)
        return f"runtime.dense_value({value}, {indices}, {node.shape!r})"

    def copy(self, source: Expression, destination: Expression, value: str) -> str:
        sparsity = self.scalarization.sparsity_of(source)
        size = int(np.prod(destination.shape, dtype=np.int64))
        return f"runtime.scatter({value}, {self.data(sparsity.indices)}, {size})"


# factorization nodes and the nodes that use them (the sparse format's special cases)
_FACTORIZATION_KINDS = FACTORIZATION_KINDS | FACTORIZATION_USES | FACTOR_PARTS


# kinds whose value is that of their only operand (the reference returns the operand)
_ALIAS_KINDS = frozenset({"iszero", "ispositive", "ispositivedefinite"})

# factorizations of the SciPy format
_SCIPY_FACTORIZATIONS = frozenset({"ldl", "lu", "lu_sym"})


class ScipyFormat(ValueFormat):
    """SciPy sparse format, the counterpart of TensCalc's
    ``class2optimizeCS``: whole-matrix operations, no scalarization, and SciPy's rules decide
    whether a value is sparse, as MATLAB's rules do in TensCalc's MATLAB backend.

    The storage of each node is decided at generation (:attr:`storage`), from the storage of its
    operands, since SciPy's result types depend only on the operand types:

    - ``"sparse"``: a ``scipy.sparse.csr_array``, always 2-D. Sparsity starts at 2-D ``zeros`` and
      ``eye``, 2-D ``vec2tensor`` (``diag`` of a vector), sparse constants (:func:`constant` given
      a SciPy sparse matrix) and ``ldl_l``; it propagates through sums of sparse terms, products
      (:func:`runtime.scipy_tprod`), ``subsref``, ``reshape``, ``cat``, transposes,
      componentwise functions that map 0 to 0, and division by a dense denominator.
    - ``"factor"``: a :class:`runtime.ScipyFactor` (``ldl`` by QDLDL, ``lu`` and ``lu_sym`` by
      ``splu``, whatever the storage of the matrix, as TensCalc's ``ldl(sparse(M))``).
    - ``"dense"``: a numpy array, as in :class:`DenseFormat`.

    A node whose operands are all dense, and whose value is dense, uses the statement of
    :class:`DenseFormat`; the others call the helpers of :mod:`runtime`, and operations without
    a sparse version go through the dense reference (:func:`runtime.dense_apply`).

    Attributes:
        storage (list[str]): storage of each node of the graph.
        dense_format (DenseFormat): writes the statements of the dense nodes.
    """

    name: ClassVar[str] = "python-scipy"
    storage: list[str]
    dense_format: DenseFormat

    def __init__(self, code: Computation, graph: Graph) -> None:
        super().__init__(code, graph)
        self.dense_format = DenseFormat(code, graph)
        self.dense_format.constants = self.constants
        self.storage = []
        for k, node in enumerate(graph.nodes):
            operands = [self.storage[i] for i in graph.operands[k]]
            self.storage.append(self._storage(node, operands))

    def _index(self, node: Expression) -> int:
        from ....symbolic.node import ExpressionKey

        return self.graph.index[ExpressionKey(node)]

    @staticmethod
    def rewrite(code: Computation) -> Computation:
        """Contract no tensor of more than 2 dimensions to a matrix, which this format would store
        dense (:func:`contractions.rewrite_contractions`)."""
        from .contractions import rewrite_contractions

        return rewrite_contractions(code)

    @staticmethod
    def _storage(node: Expression, operands: list[str]) -> str:
        """Storage of a node, from those of its operands."""
        from ....symbolic.node import is_sparse

        kind = node.kind
        if kind in _SCIPY_FACTORIZATIONS:
            return "factor"
        matrix = node.ndim == 2
        if kind in ("zeros", "eye"):
            return "sparse" if matrix else "dense"
        if kind == "constant":
            return "sparse" if is_sparse(node.parameters) else "dense"
        if kind == "vec2tensor":
            axis = node.parameters[0]
            return "sparse" if matrix and axis == 0 and node.operands[0].ndim == 1 else "dense"
        if kind == "ldl_l" and operands[0] == "factor":
            return "sparse"
        if "sparse" not in operands or not matrix:
            return "dense"
        if kind in _ALIAS_KINDS:
            return operands[0]
        if kind == "plus":
            return "sparse" if all(s == "sparse" for s in operands) else "dense"
        if kind in ("subsref", "reshape", "cat", "ctranspose"):
            return "sparse"
        if kind == "componentwise":
            return "sparse" if _keeps_zero(node) else "dense"
        if kind == "where":
            return operands[1]
        if kind == "rdivide":
            return "sparse" if operands[0] == "sparse" and operands[1] != "sparse" else "dense"
        if kind == "tprod":
            return _tprod_storage(node, operands)
        return "dense"

    def statement(self, node: Expression, target: str, args: list[str]) -> str:
        k = self._index(node)
        kind = node.kind
        shape = node.shape
        storage = self.storage[k]
        operands = [self.storage[i] for i in self.graph.operands[k]]
        if storage == "dense" and all(s == "dense" for s in operands):
            return self.dense_format.statement(node, target, args)
        joined = ", ".join(args)
        if kind in _SCIPY_FACTORIZATIONS:
            return (
                f"{target} = runtime.scipy_factorize(self.__dict__.get({target[5:]!r}), "
                f"{kind!r}, {joined})"
            )
        if kind == "zeros":
            return f"{target} = {self.constant(f'runtime.sparse_zeros({shape!r})')}"
        if kind == "eye":
            return f"{target} = {self.constant(f'runtime.sparse_eye({shape[0]})')}"
        if kind == "constant":
            return f"{target} = {self.data(node.parameters)}"
        if kind == "vec2tensor" and storage == "sparse":
            subscripts = expand_subscripts(node.parameters[2], 2)
            rows = self.data(subscripts[:, 0].copy())
            columns = self.data(subscripts[:, 1].copy())
            return f"{target} = runtime.sparse_vec2tensor({args[0]}, {rows}, {columns}, {shape!r})"
        if operands and operands[0] == "factor":
            if kind == "solve":
                return f"{target} = runtime.scipy_solve({joined}, {shape!r})"
            if kind == "ldl_d":
                return f"{target} = {args[0]}.diagonal()"
            if kind == "ldl_l":
                return f"{target} = {args[0]}.lower()"
        if kind in _ALIAS_KINDS:
            return f"{target} = {args[0]}"
        if kind == "plus":
            return f"{target} = runtime.scipy_plus({node.op_parameters!r}, {shape!r}, {joined})"
        if kind == "tprod":
            labels = tuple(tuple(int(k) for k in labels) for labels in node.op_parameters)
            return f"{target} = runtime.scipy_tprod({labels!r}, {shape!r}, {joined})"
        if kind == "subsref" and storage == "sparse":
            index = (
                "np.ix_(" + ", ".join(repr(expand_index(s).tolist()) for s in node.parameters) + ")"
            )
            return f"{target} = runtime.scipy_subsref({args[0]}, {self.constant(index)})"
        if kind == "reshape":
            return f"{target} = runtime.scipy_reshape({args[0]}, {shape!r})"
        if kind == "cat" and storage == "sparse":
            return f"{target} = runtime.scipy_cat({node.parameters}, {joined})"
        if kind == "ctranspose" and storage == "sparse":
            return f"{target} = {args[0]}.T.tocsr()"
        if kind == "as_dense":
            return f"{target} = runtime.densify({args[0]})"
        if kind == "componentwise":
            name, parameters = node.parameters
            function = self.constant(f"staticmethod(runtime.componentwise_function({name!r}))")
            extra = "".join(f", {p!r}" for p in parameters)
            keeps_zero = storage == "sparse"
            return (
                f"{target} = runtime.scipy_componentwise({function}, {keeps_zero}, "
                f"{args[0]}{extra})"
            )
        if kind == "rdivide":
            return f"{target} = runtime.scipy_divide({joined}, {shape!r})"
        if kind == "where" and storage == "sparse":
            return f"{target} = runtime.scipy_where({node.parameters}, {joined})"
        if kind == "sum_squares":
            return f"{target} = runtime.scipy_norm2({args[0]})"
        description = self.constant(
            f"runtime.Node({kind!r}, {shape!r}, {node.parameters!r}, {node.op_parameters!r})"
        )
        return f"{target} = runtime.dense_apply({description}, {joined})"

    def initial(self, variable: Expression) -> str:
        return f"np.full({variable.shape!r}, np.nan)"

    def store(self, variable: Expression, value: str) -> str:
        return f"{value}.copy()"

    def output(self, node: Expression, value: str) -> str:
        return f"runtime.scipy_output({value})"

    def copy(self, source: Expression, destination: Expression, value: str) -> str:
        return f"np.array(runtime.densify({value}), dtype=float)"


def _keeps_zero(node: Expression) -> bool:
    """Whether a componentwise function maps 0 to 0."""
    from ....symbolic.componentwise import function

    name, parameters = node.parameters
    with np.errstate(all="ignore"):
        value = function(name).numpy_function(np.zeros(1), *parameters)
    return bool(np.all(np.asarray(value) == 0))


def _tprod_storage(node: Expression, operands: list[str]) -> str:
    """Storage of a tprod's value, found by computing it with :func:`runtime.scipy_tprod` on
    operands of the same storage whose dimensions are all 1 (SciPy's result types depend only on
    the operand types)."""
    import scipy.sparse as sp

    from . import runtime

    args = [
        sp.csr_array(np.ones((1, 1))) if s == "sparse" else np.ones((1,) * operand.ndim)
        for s, operand in zip(operands, node.operands)
    ]
    labels = tuple(tuple(int(k) for k in labels) for labels in node.op_parameters)
    value = runtime.scipy_tprod(labels, (1,) * node.ndim, *args)
    return "sparse" if runtime.is_sparse(value) else "dense"


# the formats, by name (a value of the solvers' ``backend`` argument)
VALUE_FORMATS: dict[str, type[ValueFormat]] = {
    DenseFormat.name: DenseFormat,
    SparseFormat.name: SparseFormat,
    ScipyFormat.name: ScipyFormat,
}
