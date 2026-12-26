"""Symbolic derivatives (port of ``@Tcalculus/gradient.m`` and ``hessian``).

For ``f`` of shape ``(n1, ..., nN)`` and a variable ``x`` of shape ``(m1, ..., mM)``,
``gradient(f, x)`` has shape ``(n1, ..., nN, m1, ..., mM)`` with entry
``d f[i1, ..., iN] / d x[j1, ..., jM]``.

Gradients are cached on each expression (per variable) and, within one call, by structural key, so
structurally identical subexpressions are differentiated once.
"""

from __future__ import annotations

from .arithmetic import as_dense, where
from .componentwise import function
from .constructors import as_expression, eye, zeros
from .linalg import det, inv, solve
from .node import FACTORIZATION_KINDS, Expression, ExpressionKey
from .shaping import concatenate, reshape, subsref, vec2tensor
from .tprod import tprod

# kinds whose factorization operands are differentiated through the factorized matrix
_USES_FACTORIZATION: frozenset[str] = frozenset({"det", "logdet", "traceinv", "inv", "solve"})

# factorizations that read only the lower triangle of their matrix
_LOWER_TRIANGLE_KINDS: frozenset[str] = frozenset({"ldl", "lu_sym"})


def _lower_subscripts(n: int) -> list[int]:
    """Row-major position of ``(max(i, j), min(i, j))`` for each ``(i, j)`` of an ``n x n``
    matrix, in row-major order."""
    return [max(i, j) * n + min(i, j) for i in range(n) for j in range(n)]


def _mirror_lower(matrix_gradient: Expression) -> Expression:
    """Derivative of ``tril(A) + tril(A, -1)'`` from the derivative of ``A``.

    The factorizations in ``_LOWER_TRIANGLE_KINDS`` factor that matrix, whatever the upper triangle
    of ``A`` holds. Its derivative takes entry ``(i, j)`` of the derivative of ``A`` from
    ``(max(i, j), min(i, j))``: a permutation of subscripts, with no arithmetic, after which the
    derivatives of the upper triangle of ``A`` are no longer used.

    Args:
        matrix_gradient (Expression): the derivative of ``A``, of shape ``(n, n) + x.shape``.

    Returns:
        Expression: the derivative of the factored matrix, of the same shape.
    """
    shape = matrix_gradient.shape
    n = shape[0]
    trailing = shape[2:]
    rows = _lower_subscripts(n)
    flat = reshape(matrix_gradient, (n * n,) + trailing)
    mirrored = subsref(flat, (rows,) + tuple(range(m) for m in trailing))
    return reshape(mirrored, shape)


def gradient(f: object, x: Expression) -> Expression:
    """Gradient of a tensor-valued expression with respect to a tensor-valued variable.

    Args:
        f (object): the expression (numbers and arrays are constants).
        x (Expression): a variable.

    Returns:
        Expression: tensor of shape ``f.shape + x.shape``.
    """
    f = as_expression(f)
    if x.kind != "variable":
        raise TypeError(f"gradients can only be taken with respect to variables (not {x.kind})")
    return _gradient(f, x, {})


def hessian(f: object, x: Expression, y: Expression | None = None) -> Expression:
    """Second derivatives ``gradient(gradient(f, x), y)`` (``y`` defaults to ``x``).

    Args:
        f (object): the expression.
        x (Expression): first variable.
        y (Expression | None): second variable.

    Returns:
        Expression: tensor of shape ``f.shape + x.shape + y.shape``.
    """
    return gradient(gradient(f, x), x if y is None else y)


def _gradient(f: Expression, x: Expression, memo: dict[ExpressionKey, Expression]) -> Expression:
    """Recursive gradient, cached on the expression and in ``memo`` (by structural key).

    Args:
        f (Expression): the expression.
        x (Expression): the variable.
        memo (dict[ExpressionKey, Expression]): gradients computed in this call.

    Returns:
        Expression: the gradient.
    """
    x_key = x.key
    cached = f._gradient_cache.get(x_key)
    if cached is not None:
        return cached
    f_key = f.key
    cached = memo.get(f_key)
    if cached is not None:
        f._gradient_cache[x_key] = cached
        return cached

    result = _gradient_rule(f, x, memo)

    expected = f.shape + x.shape
    if result.shape != expected:
        raise RuntimeError(
            f"internal error: gradient of {f.kind} has shape {result.shape}, expected {expected}"
        )
    f._gradient_cache[x_key] = result
    memo[f_key] = result
    return result


def _gradient_rule(
    f: Expression, x: Expression, memo: dict[ExpressionKey, Expression]
) -> Expression:
    """Apply the differentiation rule of the top operation of ``f``."""
    kind = f.kind
    f_shape = f.shape
    x_shape = x.shape
    x_labels = tuple(range(len(f_shape) + 1, len(f_shape) + len(x_shape) + 1))

    if kind in ("zeros", "ones", "eye", "constant"):
        return zeros(f_shape + x_shape)
    if kind == "variable":
        if f.parameters == x.parameters and f.shape == x.shape:
            return eye(f_shape + x_shape)
        if f.name == x.name:
            raise ValueError(f"variable {x.name} appears with two shapes or structures")
        return zeros(f_shape + x_shape)

    operands = f.operands

    def grad(operand: Expression) -> Expression:
        if kind in _USES_FACTORIZATION and operand.kind in FACTORIZATION_KINDS:
            matrix_gradient = _gradient(operand.operands[0], x, memo)
            if operand.kind in _LOWER_TRIANGLE_KINDS:
                return _mirror_lower(matrix_gradient)
            return matrix_gradient
        return _gradient(operand, x, memo)

    if kind == "subsref":
        g = grad(operands[0])
        full_ranges = tuple(range(n) for n in x_shape)
        return subsref(g, tuple(f.parameters) + full_ranges)
    if kind == "reshape":
        return reshape(grad(operands[0]), f_shape + x_shape)
    if kind == "vec2tensor":
        axis, shape, subscripts = f.parameters
        return vec2tensor(grad(operands[0]), shape, subscripts, axis)
    if kind == "as_dense":
        return as_dense(grad(operands[0]))
    if kind == "cat":
        return concatenate([grad(operand) for operand in operands], axis=f.parameters)
    if kind == "plus":
        result: Expression | None = None
        for operand, sign in zip(operands, f.op_parameters):
            g = grad(operand)
            if result is None:
                result = g if sign > 0 else -g
            else:
                result = result + g if sign > 0 else result - g
        assert result is not None
        return result
    if kind == "tprod":
        result = None
        for i, operand in enumerate(operands):
            arguments: list[object] = [grad(operand), tuple(f.op_parameters[i]) + x_labels]
            for j, other in enumerate(operands):
                if j != i:
                    arguments += [other, f.op_parameters[j]]
            term = tprod(*arguments)
            result = term if result is None else result + term
        assert result is not None
        return result
    if kind == "where":
        g = grad(operands[1])
        return where(operands[0], g) if f.parameters else where(operands[0], zeros(g.shape), g)
    if kind == "ctranspose":
        return _gradient(tprod(operands[0], (2, 1)), x, memo)
    if kind == "sum_squares":
        operand = operands[0]
        sums = tuple(range(-1, -operand.ndim - 1, -1))
        return 2 * tprod(grad(operand), sums + tuple(range(1, len(x_shape) + 1)), operand, sums)
    if kind == "componentwise":
        name, parameters = f.parameters
        derivative = function(name).derivative
        if derivative is None:
            raise NotImplementedError(f"the derivative of {name} is not available")
        operand = operands[0]
        labels = tuple(range(1, operand.ndim + 1))
        return tprod(derivative(operand, *parameters), labels, grad(operand), labels + x_labels)
    # d logdet(A) = trace(inv(A) dA) = sum_ij inv(A)[j, i] dA[i, j]: the inverse and a sparse
    # contraction cost n^3 + n^2 nU, where solving with the whole dA (trace(solve(F, dA)),
    # TensCalc's rule) costs n^3 nU (fewer operands and faster Newton steps on the ellipsoid)
    if kind == "logdet":
        return tprod(inv(operands[0]), (-2, -1), grad(operands[0]), (-1, -2) + x_labels)
    if kind == "det":
        return det(operands[0]) * tprod(
            inv(operands[0]), (-2, -1), grad(operands[0]), (-1, -2) + x_labels
        )
    if kind == "traceinv":
        # d trace(inv(A)) = -trace(inv(A) inv(A) dA)
        inverse = inv(operands[0])
        square = tprod(inverse, (1, -1), inverse, (-1, 2))
        return -tprod(square, (-2, -1), grad(operands[0]), (-1, -2) + x_labels)
    if kind == "solve":
        a, b = operands
        sigma = len(f_shape)
        alpha = len(x_shape)
        trailing = tuple(range(sigma + 1, sigma + alpha + 1))
        return solve(
            a,
            grad(b)
            - tprod(grad(a), (1, -1) + trailing, solve(a, b), (-1,) + tuple(range(2, sigma + 1))),
        )
    if kind == "inv":
        factor = operands[0]
        alpha = len(x_shape)
        trailing = tuple(range(3, 3 + alpha))
        inverse = inv(factor)
        inner = tprod(inverse, (1, -1), grad(factor), (-1, 2) + trailing)
        return -tprod(inner, (1, -1) + trailing, inverse, (-1, 2))
    if kind == "mrdivide":
        raise NotImplementedError("gradient of mrdivide by a matrix is not implemented")
    if kind == "rdivide":
        a, b = operands
        ga = grad(a)
        gb = grad(b)
        # a / b**2 is written (a / b) / b: the square of a large b overflows, and infinity over
        # infinity is NaN; the quotient a / b is already computed
        if a.ndim == 0 and b.ndim == 0:
            k_labels = tuple(range(1, len(x_shape) + 1))
            return ga / b - tprod(a / b, (), gb, k_labels) / b
        if b.ndim == 0:
            i_labels = tuple(range(1, a.ndim + 1))
            k_labels = tuple(range(a.ndim + 1, a.ndim + len(x_shape) + 1))
            return ga / b - tprod(a / b, i_labels, gb, k_labels) / b
        i_labels = tuple(range(1, b.ndim + 1))
        k_labels = tuple(range(b.ndim + 1, b.ndim + len(x_shape) + 1))
        if a.ndim == 0:
            return tprod(ga, k_labels, 1 / b, i_labels) - tprod(
                gb, i_labels + k_labels, a / b / b, i_labels
            )
        return tprod(ga, i_labels + k_labels, 1 / b, i_labels) - tprod(
            a / b / b, i_labels, gb, i_labels + k_labels
        )
    raise NotImplementedError(f"gradient of {kind} is not implemented")
