"""Symbolic tensor-valued expressions (port of TensCalc's ``@Tcalculus`` class).

An :class:`Expression` is an immutable node of a directed acyclic graph of tensor operations. Unlike
the MATLAB class, there is no global table of expressions: each node holds direct references to its
operands. Structurally identical nodes are recognized by a deterministic structural hash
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


# Kinds of factorization nodes, accepted by det, logdet, traceinv, inv and mldivide.
FACTORIZATION_KINDS: frozenset[str] = frozenset({"ldl", "lu", "lu_sym", "chol"})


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
    """

    __slots__ = (
        "_gradient_cache",
        "_parameter_key",
        "_substitute_cache",
        "kind",
        "op_parameters",
        "operands",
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
    _parameter_key: Any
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
        """
        self.kind = kind
        self.shape = tuple(int(n) for n in shape)
        self.parameters = parameters
        self.operands = tuple(operands)
        self.op_parameters = tuple(op_parameters)
        self._parameter_key = _parameter_key(parameters)
        self.structural_hash = _stable_hash(
            kind,
            self.shape,
            self._parameter_key,
            tuple(operand.structural_hash for operand in self.operands),
            _parameter_key(self.op_parameters),
        )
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
        """
        if self is other:
            return True
        if self.structural_hash != other.structural_hash:
            return False
        return (
            self.kind == other.kind
            and self.shape == other.shape
            and self._parameter_key == other._parameter_key
            and _parameter_key(self.op_parameters) == _parameter_key(other.op_parameters)
            and len(self.operands) == len(other.operands)
            and all(a.same_as(b) for a, b in zip(self.operands, other.operands))
        )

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
        return None if isinstance(parameters, str) else Structure(*parameters[1])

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
