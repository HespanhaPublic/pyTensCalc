"""Numeric evaluation of expressions with numpy (reference interpreter).

This is the oracle for the tests of the symbolic layer and of the code generators: it evaluates the
graph directly, node by node, with dense numpy arrays.

``ldl_l`` and ``ldl_d`` are evaluated without pivoting; ``lu_l`` and ``lu_u`` with partial pivoting
(``scipy.linalg.lu``): ``lu_l`` is the row-permuted unit lower-triangular factor ``P' L``, so that
``A = lu_l @ lu_u``, as in TensCalc's MATLAB code. TensCalc's scalarized code chooses permutations
at code-generation time (``symamd``, ``lu(A,.01,'vector')``), so these factors may differ from
those of the scalarized backends by a permutation; solutions, determinants and inverses do not.
"""

from __future__ import annotations

import string
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .affine import expand_index, expand_subscripts
from .componentwise import function
from .constructors import constant_array
from .node import Expression, ExpressionKey

_LETTERS = string.ascii_letters


def real_type(*values: Any) -> np.dtype:
    """The floating type of the result of an operation on some values: that of their floating
    arrays (float32 when all are float32, the values of the solvers in single precision), else
    float64.

    Args:
        *values (Any): the values (arrays, sparse arrays, numbers or other objects).

    Returns:
        np.dtype: the type.
    """
    types = [
        value.dtype
        for value in values
        if isinstance(getattr(value, "dtype", None), np.dtype) and value.dtype.kind == "f"
    ]
    return np.result_type(*types) if types else np.dtype(np.float64)


@dataclass
class Factorization:
    """Numeric value of an ``ldl``/``lu``/``lu_sym``/``chol`` node: the factorized matrix.

    Attributes:
        kind (str): kind of factorization.
        matrix (np.ndarray): the matrix (for ldl and lu_sym, symmetric, from the lower triangle).
    """

    kind: str
    matrix: np.ndarray

    def solve(self, b: np.ndarray) -> np.ndarray:
        """Solve ``matrix @ z = b`` for ``b`` with any number of trailing dimensions."""
        n = self.matrix.shape[0]
        solution = np.linalg.solve(self.matrix, b.reshape(n, -1))
        return solution.reshape(b.shape)


def _ldl(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """LDL factorization without pivoting: ``matrix = L diag(d) L'``.

    Args:
        matrix (np.ndarray): symmetric matrix with nonzero leading principal minors.

    Returns:
        tuple[np.ndarray, np.ndarray]: unit lower-triangular ``L`` and diagonal ``d``.
    """
    n = matrix.shape[0]
    lower = np.eye(n, dtype=real_type(matrix))  # shape: (n, n)
    diagonal = np.zeros(n, dtype=real_type(matrix))  # shape: (n,)
    # left-looking: column j from the columns before it, one matrix-vector product per column
    for j in range(n):
        row_times_d = lower[j, :j] * diagonal[:j]  # shape: (j,)
        diagonal[j] = matrix[j, j] - lower[j, :j] @ row_times_d
        lower[j + 1 :, j] = (matrix[j + 1 :, j] - lower[j + 1 :, :j] @ row_times_d) / diagonal[j]
    return lower, diagonal


def _lu(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """LU factorization with partial pivoting: ``matrix = (P' L) U``.

    Args:
        matrix (np.ndarray): square matrix.

    Returns:
        tuple[np.ndarray, np.ndarray]: the row-permuted unit lower-triangular ``P' L`` and the
        upper-triangular ``U``.
    """
    import scipy.linalg

    permutation, lower, upper = scipy.linalg.lu(np.asarray(matrix, dtype=real_type(matrix)))
    return permutation @ lower, upper


def _einsum_subscripts(expression: Expression) -> str:
    """numpy einsum subscripts for a tprod node."""

    def letter(label: int) -> str:
        return _LETTERS[label - 1] if label > 0 else _LETTERS[len(_LETTERS) // 2 - label - 1]

    inputs = ",".join(
        "".join(letter(label) for label in labels) for labels in expression.op_parameters
    )
    output = "".join(letter(k) for k in range(1, expression.ndim + 1))
    return f"{inputs}->{output}"


def evaluate(
    expressions: Expression | Sequence[Expression],
    values: Mapping[str | Expression, Any] | None = None,
) -> Any:
    """Evaluate expressions numerically.

    Args:
        expressions (Expression | Sequence[Expression]): one expression or several.
        values (Mapping[str | Expression, Any] | None): value of each variable, keyed by the
            variable or its name.

    Returns:
        Any: a numpy array (or :class:`Factorization`) per expression, as a list when a sequence
        was given. Constraint nodes (``==``, ``>=``) evaluate to the difference of their sides.
    """
    by_name: dict[str, np.ndarray] = {}
    for key, value in (values or {}).items():
        name = key.name if isinstance(key, Expression) else key
        by_name[name] = np.asarray(value, dtype=float)
    memo: dict[ExpressionKey, Any] = {}
    if isinstance(expressions, Expression):
        return _evaluate(expressions, by_name, memo)
    return [_evaluate(e, by_name, memo) for e in expressions]


def _evaluate(
    expression: Expression, values: dict[str, np.ndarray], memo: dict[ExpressionKey, Any]
) -> Any:
    key = expression.key
    if key in memo:
        return memo[key]
    # evaluate the operands first, iteratively, to avoid deep recursion on long chains
    stack = [expression]
    while stack:
        node = stack[-1]
        pending = [op for op in node.operands if op.key not in memo]
        if pending:
            stack.extend(pending)
            continue
        stack.pop()
        if node.key not in memo:
            memo[node.key] = _evaluate_node(node, [memo[op.key] for op in node.operands], values)
    return memo[key]


def _evaluate_node(node: Expression, args: list[Any], values: dict[str, np.ndarray]) -> Any:
    kind = node.kind
    shape = node.shape
    if kind == "variable":
        name = node.name
        if name not in values:
            raise KeyError(f"no value for variable {name}")
        value = values[name]
        if node.structure is not None:
            from .structured import structured_value

            return structured_value(name, value, node.structure)
        if value.shape != shape:
            if value.size == int(np.prod(shape, dtype=int)) and value.ndim <= 1 and len(shape) <= 1:
                value = value.reshape(shape)
            else:
                raise ValueError(f"value of {name} has shape {value.shape}, not {shape}")
        return value
    if kind == "constant":
        return constant_array(node)  # type: ignore[arg-type]
    if kind == "zeros":
        return np.zeros(shape)
    if kind == "ones":
        return np.ones(shape)
    if kind == "eye":
        half = len(shape) // 2
        n = int(np.prod(shape[:half], dtype=int))
        return np.eye(n).reshape(shape)
    if kind == "tprod":
        product = np.einsum(_einsum_subscripts(node), *args, optimize=True)
        if not isinstance(product, np.ndarray | np.generic):
            # a full contraction of arrays of objects (symbols of another tool) gives the object
            # itself, without numpy's reshape
            array = np.empty((), dtype=object)
            array[()] = product
            product = array
        return product.reshape(shape)
    if kind == "plus":
        total = sum(sign * arg for sign, arg in zip(node.op_parameters, args))
        return total + np.zeros(shape, dtype=real_type(*args))
    if kind == "subsref":
        return args[0][np.ix_(*[expand_index(s) for s in node.parameters])]
    if kind == "reshape":
        return args[0].reshape(shape)
    if kind == "vec2tensor":
        axis, new_dims, subscripts = node.parameters
        result = np.zeros(shape, dtype=real_type(args[0]))
        subs = expand_subscripts(subscripts, len(new_dims))
        index = (slice(None),) * axis + tuple(subs.T)
        result[index] = args[0]
        return result
    if kind == "cat":
        return np.concatenate(args, axis=node.parameters)
    if kind == "as_dense":
        return args[0]
    if kind == "ctranspose":
        return args[0].T
    if kind == "componentwise":
        name, parameters = node.parameters
        return function(name).numpy_function(args[0], *parameters)
    if kind == "rdivide":
        with np.errstate(divide="ignore", invalid="ignore"):
            return args[0] / args[1] + np.zeros(shape, dtype=real_type(*args))
    if kind == "mrdivide":
        return np.linalg.solve(args[1].T, args[0].reshape(args[0].shape[0], -1)).reshape(shape)
    if kind in ("sum_squares",):
        return np.sum(args[0] ** 2)
    if kind == "norminf":
        return np.max(np.abs(args[0])) if args[0].size else np.zeros((), real_type(args[0]))
    if kind in ("min", "max", "all", "any"):
        reducer = {"min": np.min, "max": np.max, "all": np.all, "any": np.any}[kind]
        reduced = reducer(args[0], axis=tuple(node.parameters))
        return np.asarray(reduced, dtype=real_type(args[0]))
    if kind == "min2":
        return np.minimum(args[0], args[1])
    if kind == "max2":
        return np.maximum(args[0], args[1])
    if kind == "where":
        chosen = bool(args[0] != 0) == node.parameters
        return args[1] if chosen else np.zeros_like(args[1])
    if kind == "largest_step":
        x, dx = args
        negative = dx < 0
        if not np.any(negative):
            return np.array(np.finfo(real_type(x, dx)).max)
        return np.array(np.min(-x[negative] / dx[negative]))
    if kind in ("iszero", "ispositive", "ispositivedefinite"):
        return args[0]
    if kind in ("ldl", "lu_sym"):
        matrix = np.tril(args[0]) + np.tril(args[0], -1).T
        return Factorization(kind, matrix)
    if kind in ("lu", "chol"):
        return Factorization(kind, args[0])
    if kind == "solve":
        a, b = args
        factorization = a if isinstance(a, Factorization) else Factorization("lu", a)
        return factorization.solve(b)
    if kind == "inv":
        return np.linalg.inv(args[0].matrix)
    if kind == "det":
        return np.array(np.linalg.det(args[0].matrix))
    if kind == "logdet":
        return np.array(np.linalg.slogdet(args[0].matrix)[1])
    if kind == "traceinv":
        return np.array(np.trace(np.linalg.inv(args[0].matrix)))
    if kind in ("ldl_l", "ldl_d"):
        lower, diagonal = _ldl(args[0].matrix)
        return lower if kind == "ldl_l" else diagonal
    if kind in ("lu_l", "lu_u", "lu_d"):
        lower, upper = _lu(args[0].matrix)
        return {"lu_l": lower, "lu_u": upper, "lu_d": np.diag(upper)}[kind]
    raise NotImplementedError(f"evaluation of {kind} is not implemented")
