"""Time-series helpers of TensCalc's ``lib/`` (``tsIntegral``, ``tsDerivative``,
``tsDerivative2``, ``tsCross``), for time series sampled with a constant sampling time.

A time series is a matrix with one time per column. Each function takes symbolic expressions (to
build a solver) or numpy arrays (to compute initial values, as the MATLAB examples do).
"""

from __future__ import annotations

import numpy as np

import pytenscalc as tc

Series = tc.Expression | np.ndarray


def _join_columns(first: Series, middle: Series, last: Series) -> Series:
    """The matrix with columns ``first``, ``middle``'s columns and ``last``.

    Args:
        first (Series): the first column, shape (n,).
        middle (Series): the middle columns, shape (n, N - 2).
        last (Series): the last column, shape (n,).

    Returns:
        Series: the matrix, shape (n, N).
    """
    if isinstance(first, np.ndarray) and isinstance(middle, np.ndarray):
        return np.column_stack([first, middle, last])
    return tc.concatenate([first, middle, last], axis=1)


def ts_integral(x: tc.Expression, ts: tc.Expression) -> tc.Expression:
    """Trapezoidal integral of a time series with a constant sampling time (TensCalc's
    ``tsIntegral`` with a scalar ``ts``).

    Args:
        x (tc.Expression): the values, one time per column (or one per entry of a vector).
        ts (tc.Expression): the sampling time, a scalar.

    Returns:
        tc.Expression: the integral, with the shape of ``x`` without its last dimension.
    """
    n = x.shape[-1]
    dt = tc.concatenate([0.5 * ts, ts * tc.ones(n - 2), 0.5 * ts])  # shape: (n,)
    return x @ dt


def ts_derivative(x: Series, ts: Series | float) -> Series:
    """Time derivative of a time series, taken piecewise quadratic (TensCalc's ``tsDerivative``
    with a scalar ``ts``): central differences inside, one-sided second-order differences at the
    ends.

    Args:
        x (Series): the values, shape (n, N), one time per column, N >= 3.
        ts (Series | float): the sampling time, a scalar.

    Returns:
        Series: the derivative, shape: same as x.shape.
    """
    first = (-1.5 * x[:, 0] + 2 * x[:, 1] - 0.5 * x[:, 2]) / ts  # shape: (n,)
    middle = (-0.5 / ts) * (x[:, :-2] - x[:, 2:])  # shape: (n, N - 2)
    last = (0.5 * x[:, -3] - 2 * x[:, -2] + 1.5 * x[:, -1]) / ts  # shape: (n,)
    return _join_columns(first, middle, last)


def ts_derivative2(x: Series, ts: Series | float) -> Series:
    """Second time derivative of a time series, taken piecewise quadratic (TensCalc's
    ``tsDerivative2`` with a scalar ``ts``): the second difference of the three nearest samples.

    Args:
        x (Series): the values, shape (n, N), one time per column, N >= 3.
        ts (Series | float): the sampling time, a scalar.

    Returns:
        Series: the second derivative, shape: same as x.shape.
    """
    inverse_ts2 = 1 / (ts * ts)
    first = x[:, 0] - 2 * x[:, 1] + x[:, 2]  # shape: (n,)
    middle = x[:, :-2] - 2 * x[:, 1:-1] + x[:, 2:]  # shape: (n, N - 2)
    last = x[:, -3] - 2 * x[:, -2] + x[:, -1]  # shape: (n,)
    return inverse_ts2 * _join_columns(first, middle, last)


def ts_cross(x1: Series, x2: Series) -> Series:
    """Cross product of two time series of 3-vectors, time by time (TensCalc's ``tsCross``).

    Args:
        x1 (Series): the first time series, shape (3, N).
        x2 (Series): the second time series, shape (3, N).

    Returns:
        Series: the cross products, shape (3, N).
    """
    return x1[[1, 2, 0], :] * x2[[2, 0, 1], :] - x1[[2, 0, 1], :] * x2[[1, 2, 0], :]
