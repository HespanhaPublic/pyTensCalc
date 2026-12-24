"""Symbolic tensor-valued expressions (port of TensCalc's ``@Tcalculus`` class).

An :class:`Expression` is an immutable node of a directed acyclic graph of tensor operations, the
*expression graph*: each
node holds direct references to its operands. Structurally identical nodes are recognized by a deterministic structural hash
(:attr:`Expression.structural_hash`) and by :meth:`Expression.same_as`; dictionaries that need to
identify identical subexpressions use :attr:`Expression.key`.

Conventions:

- shapes are tuples, scalars have shape ``()`` (as ``[]`` in TensCalc);
- axes and subscripts are 0-based, as in numpy;
- ``reshape`` uses row-major (C) order, as in numpy;
- ``tprod`` keeps TensCalc's labels: positive labels ``1, 2, ...`` give the position of the
  dimension in the result, negative labels ``-1, -2, ...`` are summed over;
- ``*`` multiplies entry by entry (a scalar multiplies every entry), ``@`` is TensCalc's ``mtimes``;
- as in TensCalc, tensors of different shapes are never broadcast, except for scalars.
"""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Iterable, Iterator, Sequence
from typing import Any, NamedTuple

import numpy as np

Shape = tuple[int, ...]


class Structure(NamedTuple):
    """The structured matrix whose free entries a variable holds
    (:func:`~pytenscalc.symbolic.structured.structured`)."""

    #: the shape of the matrix
    shape: tuple[int, ...]
    #: for each entry of the matrix, in row-major order, the number of the free entry it holds, or
    #: -1 for a structural zero
    pattern: tuple[int, ...]


# Every kind of node, with what it computes: the one list a new kind joins (each node is checked
# against it). A new kind also needs a case in each layer that dispatches on kinds: the evaluator
# (``symbolic/evaluate.py``), the gradient (``symbolic/gradient.py``) when differentiable, the
# scalarization (``codegen/core/scalarization.py``), the blocks (``codegen/core/blocks.py``,
# ``codegen/core/block_instructions.py``), the Python formats and the JAX format; the test
# ``tests/codegen/test_kinds.py`` runs an example of each kind through every backend.
NODE_KINDS: dict[str, str] = {
    # leaves
    "variable": "a variable (parameters: its name, or a tuple: its name, structure and sign)",
    "constant": "a constant tensor (parameters: its values)",
    "zeros": "a tensor of zeros",
    "ones": "a tensor of ones",
    "eye": "an identity tensor",
    # sums and products
    "plus": "a signed sum of operands of the same shape (op_parameters: the signs)",
    "tprod": "a tensor product with summed labels (op_parameters: the labels of each operand)",
    "rdivide": "the entrywise quotient",
    "componentwise": "a registered function applied to each entry (parameters: name, parameters)",
    "min2": "the entrywise minimum of two tensors",
    "max2": "the entrywise maximum of two tensors",
    "where": "a tensor where a scalar condition is nonzero (or, with the parameter False, zero), else 0",
    # shaping
    "subsref": "a subtensor (parameters: the index of each axis)",
    "reshape": "the same entries in another shape",
    "vec2tensor": "a vector's entries placed at subscripts of a new tensor",
    "cat": "operands concatenated along an axis (parameters: the axis)",
    "ctranspose": "the transpose of a matrix",
    "as_dense": "its operand (TensCalc's full, dense storage)",
    # reductions
    "sum_squares": "the sum of squares",
    "norminf": "the largest absolute value",
    "min": "the minimum along axes (parameters: the axes)",
    "max": "the maximum along axes (parameters: the axes)",
    "all": "whether all entries along axes are nonzero (parameters: the axes)",
    "any": "whether an entry along axes is nonzero (parameters: the axes)",
    "largest_step": "the largest step along a direction that keeps a tensor positive",
    # constraints: the difference of their sides
    "iszero": "an equality constraint",
    "ispositive": "an inequality constraint",
    "ispositivedefinite": "a matrix inequality constraint",
    # factorizations, their uses and their parts
    "ldl": "the LDL factorization of a symmetric matrix (from its lower triangle)",
    "lu": "the LU factorization of a matrix",
    "lu_sym": "the LU factorization of a symmetric matrix (from its lower triangle)",
    "chol": "the Cholesky factorization of a symmetric positive definite matrix",
    "solve": "the solution of A z = b, for a factorization or matrix A",
    "mrdivide": "the solution of z A = b",
    "inv": "the inverse of a factorized matrix",
    "det": "the determinant of a factorized matrix",
    "logdet": "the log of the absolute determinant of a factorized matrix",
    "traceinv": "the trace of the inverse of a factorized matrix",
    "ldl_l": "the unit lower-triangular factor of an LDL factorization",
    "ldl_d": "the diagonal of an LDL factorization",
    "lu_l": "the row-permuted unit lower-triangular factor of an LU factorization",
    "lu_u": "the upper-triangular factor of an LU factorization",
    "lu_d": "the diagonal of the upper-triangular factor of an LU factorization",
}

# Kinds of factorization nodes, accepted by det, logdet, traceinv, inv and solve.
FACTORIZATION_KINDS: frozenset[str] = frozenset({"ldl", "lu", "lu_sym", "chol"})

# Kinds of the nodes that use a factorization: solves, inverses, determinants and traces.
FACTORIZATION_USES: frozenset[str] = frozenset(
    {"solve", "mrdivide", "inv", "det", "logdet", "traceinv"}
)

# Kinds of the nodes that read a part of a factorization (its factors and pivots).
FACTOR_PARTS: frozenset[str] = frozenset({"ldl_l", "ldl_d", "lu_l", "lu_u", "lu_d"})


def is_sparse(value: Any) -> bool:
    """Whether a value is a SciPy sparse matrix or array (without importing SciPy: such a value
    exists only once ``scipy.sparse`` is loaded).

    Args:
        value (Any): the value.

    Returns:
        bool: True for a SciPy sparse matrix or array.
    """
    module = sys.modules.get("scipy.sparse")
    return module is not None and module.issparse(value)


def _parameter_key(value: Any) -> Any:
    """Return a hashable, comparable and deterministic representation of a node's parameters.

    Args:
        value (Any): parameters of a node (numbers, strings, tuples, numpy arrays, SciPy sparse
            arrays or None).

    Returns:
        Any: nested tuples of numbers and strings.
    """
    if isinstance(value, np.ndarray):
        digest = hashlib.blake2b(np.ascontiguousarray(value).tobytes(), digest_size=16).hexdigest()
        return ("array", value.shape, str(value.dtype), digest)
    if is_sparse(value):
        # a sparse constant (CSR, canonical): its storage is part of the key
        hasher = hashlib.blake2b(digest_size=16)
        hasher.update(np.ascontiguousarray(value.data, dtype=float).tobytes())
        hasher.update(np.ascontiguousarray(value.indices, dtype=np.int64).tobytes())
        hasher.update(np.ascontiguousarray(value.indptr, dtype=np.int64).tobytes())
        return ("sparse", value.shape, hasher.hexdigest())
    if isinstance(value, (tuple, list)):
        return tuple(_parameter_key(item) for item in value)
    if isinstance(value, dict):
        return tuple((key, _parameter_key(value[key])) for key in sorted(value))
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def _stable_hash(*parts: Any) -> int:
    """Deterministic 64-bit hash of a tuple of numbers, strings and nested tuples.

    Python's built-in ``hash`` of strings changes between runs, which would make the order of
    operands, and therefore the generated code, change between runs.

    Args:
        *parts (Any): values whose ``repr`` is deterministic.

    Returns:
        int: the hash.
    """
    digest = hashlib.blake2b(repr(parts).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def _as_shape(args: tuple[Any, ...]) -> Shape:
    """Convert ``(n1, n2, ...)`` or ``((n1, n2, ...),)`` into a shape tuple.

    Args:
        args (tuple[Any, ...]): the arguments of a constructor such as :func:`zeros`.

    Returns:
        Shape: the shape.
    """
    if len(args) == 1 and isinstance(args[0], Iterable):
        args = tuple(args[0])
    shape = tuple(int(n) for n in args)
    if any(n < 0 for n in shape):
        raise ValueError(f"negative dimension in shape {shape}")
    return shape


class ExpressionKey:
    """Dictionary key that identifies structurally identical expressions.

    ``Expression.__eq__`` builds an equality constraint, so expressions cannot be dictionary keys
    themselves.
    """

    __slots__ = ("expression",)
    expression: Expression

    def __init__(self, expression: Expression) -> None:
        self.expression = expression

    def __hash__(self) -> int:
        return self.expression.structural_hash

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ExpressionKey) and self.expression.same_as(other.expression)


class Expression:
    """Immutable node of a graph of tensor-valued operations.

    Attributes:
        kind (str): type of operation, e.g. ``"variable"``, ``"constant"``, ``"tprod"``, ``"plus"``.
        shape (Shape): shape of the tensor; ``()`` for a scalar.
        parameters (Any): parameters of the operation (variable name, constant value, summation
            sizes of a tprod, subscripts of a subsref, ...).
        operands (tuple[Expression, ...]): the operands.
        op_parameters (tuple[Any, ...]): per-operand parameters (labels of a tprod, signs of a
            plus).
        structural_hash (int): deterministic hash of the whole subgraph.
        argument_nonneg (bool): whether the user declared the argument of a function nonnegative
            (``log(x, nonneg=True)``). It changes no value, so it is not part of the identity of the
            node.
        order_hash (int): hash of the whole subgraph without its sizes (kinds, numbers of
            dimensions, names, labels and signs). The operands of a product or a sum are sorted by
            it first, so that the same computation at two sizes has the same order, and hence the
            same code.
    """

    __slots__ = (
        "_gradient_cache",
        "_op_parameter_key",
        "_parameter_key",
        "_substitute_cache",
        "argument_nonneg",
        "kind",
        "op_parameters",
        "operands",
        "order_hash",
        "parameters",
        "shape",
        "structural_hash",
    )
    kind: str
    shape: Shape
    parameters: Any
    operands: tuple[Expression, ...]
    op_parameters: tuple[Any, ...]
    structural_hash: int
    order_hash: int
    argument_nonneg: bool
    _parameter_key: Any
    _op_parameter_key: Any
    _gradient_cache: dict[ExpressionKey, Expression]
    _substitute_cache: dict[tuple[ExpressionKey, ExpressionKey], Expression]

    # make numpy hand binary operations with arrays back to Expression's reflected operators
    __array_ufunc__ = None

    def __init__(
        self,
        kind: str,
        shape: Sequence[int],
        parameters: Any = None,
        operands: Sequence[Expression] = (),
        op_parameters: Sequence[Any] = (),
    ) -> None:
        """Create a node; users should call the constructors and operators instead.

        Args:
            kind (str): type of operation.
            shape (Sequence[int]): shape of the result.
            parameters (Any): parameters of the operation.
            operands (Sequence[Expression]): operands.
            op_parameters (Sequence[Any]): per-operand parameters.

        Raises:
            ValueError: for a kind not in ``NODE_KINDS``.
        """
        if kind not in NODE_KINDS:
            raise ValueError(f"unknown kind of node {kind!r}: add it to NODE_KINDS")
        self.kind = kind
        self.shape = tuple(int(n) for n in shape)
        self.parameters = parameters
        self.operands = tuple(operands)
        self.op_parameters = tuple(op_parameters)
        self._parameter_key = _parameter_key(parameters)
        self._op_parameter_key = _parameter_key(self.op_parameters)
        self.structural_hash = _stable_hash(
            kind,
            self.shape,
            self._parameter_key,
            tuple(operand.structural_hash for operand in self.operands),
            self._op_parameter_key,
        )
        self.order_hash = _stable_hash(
            kind,
            len(self.shape),
            self.name if kind == "variable" else "",
            tuple(operand.order_hash for operand in self.operands),
            self._op_parameter_key if kind in ("tprod", "plus") else "",
        )
        self.argument_nonneg = False
        self._gradient_cache = {}
        self._substitute_cache = {}

    # ------------------------------------------------------------------
    # Identity
    # ------------------------------------------------------------------

    @property
    def key(self) -> ExpressionKey:
        """ExpressionKey: key under which structurally identical expressions coincide."""
        return ExpressionKey(self)

    def same_as(self, other: Expression) -> bool:
        """Check whether two expressions are structurally identical.

        Args:
            other (Expression): the other expression.

        Returns:
            bool: True when both have the same graph.

        Each pair of nodes is compared once, however many paths lead to it (the pairs found
        equal are remembered during the call), and without recursion, so that graphs with much
        sharing or of great depth compare in time proportional to their numbers of nodes.
        """
        if self is other:
            return True
        if self.structural_hash != other.structural_hash:
            return False
        compared: set[tuple[int, int]] = set()  # ids of the pairs seen; all alive during the call
        stack: list[tuple[Expression, Expression]] = [(self, other)]
        while stack:
            a, b = stack.pop()
            if a is b:
                continue
            pair = (id(a), id(b))
            if pair in compared:
                continue
            if not (
                a.structural_hash == b.structural_hash
                and a.kind == b.kind
                and a.shape == b.shape
                and a._parameter_key == b._parameter_key
                and a._op_parameter_key == b._op_parameter_key
                and len(a.operands) == len(b.operands)
            ):
                return False
            compared.add(pair)  # a mismatch below ends the whole comparison
            stack.extend(zip(a.operands, b.operands))
        return True

    def __hash__(self) -> int:
        return self.structural_hash

    def __pedigree__(self) -> dict[str, Any]:
        """Description of the expression in the key of a cached solver (package ``pedigrees``):
        its structural hash, which identifies the whole graph, with its shape and a short
        readable form.

        Returns:
            dict[str, Any]: ``hash`` (16 hexadecimal digits), ``shape`` and ``text``.
        """
        text = repr(self)
        if len(text) > 200:
            text = text[:197] + "..."
        return {"hash": f"{self.structural_hash:016x}", "shape": list(self.shape), "text": text}

    def __bool__(self) -> bool:
        raise TypeError(
            "the truth value of a symbolic Expression is undefined "
            "(use same_as() to compare expressions)"
        )

    # ------------------------------------------------------------------
    # Sizes
    # ------------------------------------------------------------------

    @property
    def ndim(self) -> int:
        """int: number of dimensions (0 for a scalar)."""
        return len(self.shape)

    @property
    def size(self) -> int:
        """int: number of entries."""
        return int(np.prod(self.shape, dtype=int))

    @property
    def name(self) -> str:
        """str: name of a variable."""
        if self.kind != "variable":
            raise TypeError(f"only variables have names (not {self.kind})")
        parameters = self.parameters
        return parameters if isinstance(parameters, str) else parameters[0]

    @property
    def structure(self) -> Structure | None:
        """Structure | None: the structured matrix whose free entries a variable holds
        (:func:`~pytenscalc.symbolic.structured.structured`), or ``None`` for a plain variable."""
        if self.kind != "variable":
            raise TypeError(f"only variables have a structure (not {self.kind})")
        parameters = self.parameters
        if isinstance(parameters, str) or parameters[1] is None:
            return None
        return Structure(*parameters[1])

    @property
    def nonneg(self) -> bool:
        """bool: whether a variable was declared nonnegative (``variable(..., nonneg=True)``)."""
        if self.kind != "variable":
            raise TypeError(f"only variables are declared nonnegative (not {self.kind})")
        return len(self.parameters) == 3 if isinstance(self.parameters, tuple) else False

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        from .display import to_string

        return to_string(self, max_depth=3)

    def __str__(self) -> str:
        return self.__repr__()

    # ------------------------------------------------------------------
    # Operators
    # ------------------------------------------------------------------

    def __pos__(self) -> Expression:
        return self

    def __neg__(self) -> Expression:
        return _plus([(self, -1)], self.shape)

    def __add__(self, other: Any) -> Expression:
        return plus(self, other)

    def __radd__(self, other: Any) -> Expression:
        return plus(other, self)

    def __sub__(self, other: Any) -> Expression:
        return minus(self, other)

    def __rsub__(self, other: Any) -> Expression:
        return minus(other, self)

    def __mul__(self, other: Any) -> Expression:
        return times(self, other)

    def __rmul__(self, other: Any) -> Expression:
        return times(other, self)

    def __matmul__(self, other: Any) -> Expression:
        return mtimes(self, other)

    def __rmatmul__(self, other: Any) -> Expression:
        return mtimes(other, self)

    def __truediv__(self, other: Any) -> Expression:
        return rdivide(self, other)

    def __rtruediv__(self, other: Any) -> Expression:
        return rdivide(other, self)

    def __pow__(self, exponent: Any) -> Expression:
        return power(self, exponent)

    def __eq__(self, other: object) -> Expression:  # type: ignore[override]
        """``x == y``: the constraint that every entry of ``x - y`` is zero."""
        return _relational(self, other, "iszero")

    def __ne__(self, other: object) -> Expression:  # type: ignore[override]
        raise TypeError("!= constraints are not supported")

    def __ge__(self, other: Any) -> Expression:
        """``x >= y``: the constraint that every entry of ``x - y`` is nonnegative."""
        return _relational(self, other, "ispositive")

    def __gt__(self, other: Any) -> Expression:
        """``x > y``: for a numerical solver, the same constraint as ``x >= y``."""
        return _relational(self, other, "ispositive")

    def __le__(self, other: Any) -> Expression:
        """``x <= y``: the constraint that every entry of ``y - x`` is nonnegative."""
        return _relational(other, self, "ispositive")

    def __lt__(self, other: Any) -> Expression:
        """``x < y``: for a numerical solver, the same constraint as ``x <= y``."""
        return _relational(other, self, "ispositive")

    def __getitem__(self, index: Any) -> Expression:
        return getitem(self, index)

    def __iter__(self) -> Iterator[Expression]:
        """Iterate over the first dimension, as numpy; a scalar cannot be iterated."""
        if self.ndim == 0:
            raise TypeError("iteration over a scalar expression")
        return (self[i] for i in range(self.shape[0]))

    @property
    def T(self) -> Expression:
        """Expression: transpose of a matrix (no effect on scalars and vectors)."""
        return transpose(self)

    # ------------------------------------------------------------------
    # Methods that mirror the module-level functions
    # ------------------------------------------------------------------

    def reshape(self, *shape: Any) -> Expression:
        """See :func:`reshape`."""
        return reshape(self, _as_shape(shape))

    def sum(self, axis: int | Sequence[int] | None = None) -> Expression:
        """See :func:`tensor_sum`."""
        return tensor_sum(self, axis)

    def gradient(self, variable: Expression) -> Expression:
        """See :func:`pytenscalc.gradient`."""
        from .gradient import gradient

        return gradient(self, variable)

    def hessian(self, variable1: Expression, variable2: Expression | None = None) -> Expression:
        """See :func:`pytenscalc.hessian`."""
        from .gradient import hessian

        return hessian(self, variable1, variable2)

    def substitute(self, variable: Expression, value: Any) -> Expression:
        """See :func:`pytenscalc.substitute`."""
        from .substitute import substitute

        return substitute(self, variable, value)


# The operators of Expression call these functions, whose modules import Expression: import
# them once the class exists (pytenscalc.symbolic imports this module first).
from .arithmetic import _plus, minus, mtimes, plus, power, rdivide, tensor_sum, times
from .constraints import _relational
from .shaping import getitem, reshape, transpose
