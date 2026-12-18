"""Linear solves, traces, matrix powers and factorizations (LDL, LU, Cholesky) with
determinants and inverses."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .arithmetic import rdivide
from .constructors import as_expression, zeros
from .node import Expression


def mrdivide(x: Any, y: Any) -> Expression:
    """MATLAB's ``x / y`` (only the division by a scalar has a gradient)."""
    x = as_expression(x)
    y = as_expression(y)
    if y.ndim == 0:
        return rdivide(x, y)
    if y.ndim != 2 or y.shape[1] != x.shape[0]:
        raise ValueError(f"mrdivide: incompatible shapes {x.shape} and {y.shape}")
    if x.kind == "zeros":
        return zeros(x.shape)
    return Expression("mrdivide", x.shape, None, (x, y))


def mldivide(a: Any, b: Any) -> Expression:
    """MATLAB's ``a \\ b``: solve ``a @ z = b`` (``a`` a square matrix or a factorization).

    Args:
        a (Any): square matrix, or the result of :func:`ldl` or :func:`lu`.
        b (Any): tensor whose first dimension matches ``a``.

    Returns:
        Expression: tensor with the shape of ``b``.
    """
    a = as_expression(a)
    b = as_expression(b)
    if b.ndim == 0:
        return rdivide(b, a)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"mldivide: first argument must be a square matrix (not {a.shape})")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"mldivide: incompatible shapes {a.shape} and {b.shape}")
    if b.kind == "zeros":
        return zeros(b.shape)
    return Expression("mldivide", b.shape, None, (a, b))


def trace(x: Any) -> Expression:
    """Trace; for more dimensions, sum over the diagonal of the first two."""
    from .tprod import tprod

    x = as_expression(x)
    if x.ndim < 2 or x.shape[0] != x.shape[1]:
        raise ValueError(f"trace needs equal first two dimensions (not {x.shape})")
    return tprod(x, (-1, -1) + tuple(range(1, x.ndim - 1)))


def matrix_power(x: Any, exponent: int) -> Expression:
    """Matrix power for exponents 1, 2 and 3 (MATLAB's ``x^p``)."""
    x = as_expression(x)
    if exponent == 1:
        return x
    if exponent == 2:
        return x @ x
    if exponent == 3:
        return x @ x @ x
    raise ValueError("matrix_power only supports exponents 1, 2 and 3")


def _factor(x: Any, kind: str, parameters: Any = None) -> Expression:
    x = as_expression(x)
    if x.ndim != 2 or x.shape[0] != x.shape[1]:
        raise ValueError(f"{kind} needs a square matrix (not {x.shape})")
    return Expression(kind, x.shape, parameters, (x,))


def ldl(x: Any) -> Expression:
    """LDL factorization of a symmetric matrix (only its lower triangle is used).

    The result can only be passed to functions that take a factorization (:func:`mldivide`,
    :func:`inv`, :func:`det`, :func:`logdet`, :func:`traceinv`, :func:`ldl_l`, :func:`ldl_d`).
    """
    return _factor(x, "ldl")


def lu(
    x: Any, pivot_threshold: float = 0.0, stage_pivot_threshold: float | None = None
) -> Expression:
    """LU factorization of a square matrix (see :func:`ldl` for how to use the result).

    Args:
        x (Any): the matrix.
        pivot_threshold (float): in code whose pivots are fixed when it is generated (the C
            backend), each pivot smaller in absolute value than ``pivot_threshold`` times the
            largest absolute value in its column of ``x`` is replaced by that value, with its sign
            (static pivoting with perturbation, as SuperLU_DIST, which uses about ``1e-8``). The factors are then those of a perturbed matrix: refine the solutions
            (``z += mldivide(f, b - x @ z)``) to recover the accuracy. 0 (the default, as TensCalc)
            keeps every pivot. Backends that pivot at run time ignore it.
        stage_pivot_threshold (float | None): the same for the stage LU of ``c-blocks``
            (:mod:`~pytenscalc.codegen.core.stage_lu`), whose pivot order follows the stages;
            default ``pivot_threshold``.

    Returns:
        Expression: the factorization.
    """
    for name, value in (("pivot_threshold", pivot_threshold), ("stage", stage_pivot_threshold)):
        if value is not None and not value >= 0:
            raise ValueError(f"{name} must be >= 0 (not {value})")
    scalar = float(pivot_threshold)
    stage = scalar if stage_pivot_threshold is None else float(stage_pivot_threshold)
    # one value when both are the same (as before the stage threshold), else the pair
    parameters = (scalar or None) if stage == scalar else (scalar, stage)
    return _factor(x, "lu", parameters)


def lu_thresholds(node: Expression) -> tuple[float, float]:
    """The pivot thresholds of an :func:`lu` node: the scalar LU's and the stage LU's."""
    parameters = node.parameters
    if isinstance(parameters, tuple):
        return float(parameters[0]), float(parameters[1])
    value = float(parameters or 0.0)
    return value, value


def lu_sym(x: Any) -> Expression:
    """LU factorization of a symmetric matrix (only its lower triangle is used)."""
    return _factor(x, "lu_sym")


def chol(x: Any) -> Expression:
    """Cholesky factorization (node only; TensCalc does not generate code for it)."""
    return _factor(x, "chol")


def _check_kind(x: Expression, kinds: Iterable[str], function: str) -> None:
    kinds = tuple(kinds)
    if x.kind not in kinds:
        raise TypeError(f"{function} needs a factorization of kind {kinds} (not {x.kind})")


def ldl_l(x: Expression) -> Expression:
    """Unit lower-triangular factor (up to a permutation) of an :func:`ldl` factorization."""
    _check_kind(x, ("ldl",), "ldl_l")
    return Expression("ldl_l", x.shape, None, (x,))


def ldl_d(x: Expression) -> Expression:
    """Diagonal (as a vector) of an :func:`ldl` factorization."""
    _check_kind(x, ("ldl",), "ldl_d")
    return Expression("ldl_d", x.shape[:1], None, (x,))


def lu_l(x: Expression) -> Expression:
    """Unit lower-triangular factor, with its rows permuted, of an :func:`lu` factorization:
    ``A = lu_l(F) @ lu_u(F)``."""
    _check_kind(x, ("lu",), "lu_l")
    return Expression("lu_l", x.shape, None, (x,))


def lu_u(x: Expression) -> Expression:
    """Upper-triangular factor (up to a permutation of its columns) of an :func:`lu`
    factorization."""
    _check_kind(x, ("lu",), "lu_u")
    return Expression("lu_u", x.shape, None, (x,))


def lu_d(x: Expression) -> Expression:
    """Diagonal of the upper-triangular factor of an :func:`lu` factorization."""
    _check_kind(x, ("lu",), "lu_d")
    return Expression("lu_d", x.shape[:1], None, (x,))


def det(x: Expression) -> Expression:
    """Determinant of a factorized matrix."""
    _check_kind(x, ("ldl", "lu", "lu_sym"), "det")
    return Expression("det", (), None, (x,))


def logdet(x: Expression) -> Expression:
    """``log(|det(A)|)`` of a factorized matrix (derivatives assume ``det(A) > 0``)."""
    _check_kind(x, ("ldl", "lu", "lu_sym"), "logdet")
    return Expression("logdet", (), None, (x,))


def traceinv(x: Expression) -> Expression:
    """Trace of the inverse of a factorized matrix."""
    _check_kind(x, ("ldl", "lu", "lu_sym"), "traceinv")
    return Expression("traceinv", (), None, (x,))


def inv(x: Expression) -> Expression:
    """Inverse of a factorized matrix."""
    _check_kind(x, ("ldl", "lu", "lu_sym"), "inv")
    return Expression("inv", x.shape, None, (x,))
