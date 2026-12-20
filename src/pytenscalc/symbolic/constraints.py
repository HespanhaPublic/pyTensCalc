"""Constraints on expressions (``==``, ``>=``, ``<=`` and matrix inequalities)."""

from __future__ import annotations

from typing import Any

from .arithmetic import minus
from .node import Expression


def _relational(x: Any, y: Any, kind: str) -> Expression:
    difference = minus(x, y)
    return Expression(kind, difference.shape, None, (difference,))


def matrix_ge(x: Any, y: Any) -> Expression:
    """Constraint ``x - y`` positive definite: its symmetric part (TensCalc's ``mge``); only
    :func:`pytenscalc.solvers.optimize.optimize` accepts it."""
    return _relational(x, y, "ispositivedefinite")


def matrix_le(x: Any, y: Any) -> Expression:
    """Constraint ``y - x`` positive definite: its symmetric part (TensCalc's ``mle``); only
    :func:`pytenscalc.solvers.optimize.optimize` accepts it."""
    return _relational(y, x, "ispositivedefinite")
