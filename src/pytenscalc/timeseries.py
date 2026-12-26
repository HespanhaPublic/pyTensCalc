"""Time series: integrals, derivatives, products and discretized dynamics (TensCalc's ``ts*``
functions).

A time series is a matrix with one time per column: ``x[:, k]`` is the value at time ``t_k``. The
times are given by ``ts``: a scalar, the constant sampling time (``t_k = k * ts``), or a vector
with one time per column. The functions take symbolic expressions (to build a solver) and, except
:func:`ode`, numpy arrays (to compute initial values or check results).

The names are TensCalc's without the ``ts`` prefix (``tsIntegral`` is :func:`integral`), with
aliases for numpy's and SciPy's functions of the same meaning: :func:`trapezoid`, :func:`gradient`
and :func:`cumulative_trapezoid`. Note that ``tc.gradient`` (the symbolic derivative with respect
to a variable) is not :func:`gradient` of this module (the derivative in time, as numpy's
``gradient``).

Dynamics :math:`\\dot x = f(x, u)` become equality constraints in two ways: :func:`step` gives the
right-hand side of one step of an integration method, for a constraint written explicitly
(``x[:, 1:] == F(x[:, :-1], u, Ts)``), and :func:`ode` gives the constraints over a whole trajectory
(TensCalc's ``tsODE``). The methods are ``"forward_euler"`` (the default), ``"backward_euler"``,
``"mid_point"``, ``"trapezoidal"`` and ``"rk4"``; the inputs given to :func:`step`, and ``u_zoh``
of :func:`ode`, are held constant over each step (zero-order hold).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from .symbolic.constructors import as_expression, ones
from .symbolic.node import Expression
from .symbolic.shaping import concatenate, diag

Series = Expression | np.ndarray
Times = Expression | np.ndarray | float

METHODS: tuple[str, ...] = ("forward_euler", "backward_euler", "mid_point", "trapezoidal", "rk4")
IMPLICIT: tuple[str, ...] = ("backward_euler", "mid_point", "trapezoidal")


def _is_scalar(ts: Times) -> bool:
    """Whether ``ts`` is a scalar (a constant sampling time) rather than a vector of times."""
    return np.ndim(ts) == 0 if not isinstance(ts, Expression) else ts.shape == ()


def _time_vector(ts: Times, N: int) -> Series:
    """The vector of times ``ts``, once checked that it has shape ``(N,)``."""
    if not isinstance(ts, Expression | np.ndarray) or ts.shape != (N,):
        shape = getattr(ts, "shape", ())
        raise ValueError(f"the vector of times has shape {shape}, not ({N},)")
    return ts


def _is_numeric(*values: Any) -> bool:
    """Whether none of ``values`` is a symbolic expression."""
    return not any(isinstance(value, Expression) for value in values)


def _join_columns(first: Series, middle: Series, last: Series) -> Series:
    """The matrix with columns ``first``, ``middle``'s columns and ``last``.

    Args:
        first (Series): the first column, shape (n,).
        middle (Series): the middle columns, shape (n, N - 2).
        last (Series): the last column, shape (n,).

    Returns:
        Series: the matrix, shape (n, N).
    """
    if _is_numeric(first, middle, last):
        return np.column_stack([np.asarray(first), np.asarray(middle), np.asarray(last)])
    return concatenate([first, middle, last], axis=1)


def _scale_columns(x: Series, h: Times) -> Series:
    """Each column ``x[:, k]`` times ``h`` (a scalar) or ``h[k]`` (a vector).

    Args:
        x (Series): the matrix, shape (n, M).
        h (Times): a scalar, or a vector of shape (M,).

    Returns:
        Series: the scaled matrix, shape: same as x.shape.
    """
    if _is_scalar(h):
        return h * x
    if _is_numeric(x, h):
        return np.asarray(x) * np.asarray(h)[None, :]
    return x @ diag(as_expression(h))  # shape: (n, M)


def _steps(ts: Times, N: int) -> Times:
    """The lengths of the ``N - 1`` steps between ``N`` times: ``ts`` itself when it is a scalar."""
    if _is_scalar(ts):
        return ts
    times = _time_vector(ts, N)
    return times[1:] - times[:-1]


def integral(x: Series, ts: Times) -> Series:
    """Integral of a time series by the trapezoidal rule (TensCalc's ``tsIntegral``).

    Args:
        x (Series): the values, one time per column (or one per entry of a vector), shape (..., N).
        ts (Times): the sampling time (a scalar) or the times, shape (N,).

    Returns:
        Series: the integral, with the shape of ``x`` without its last dimension.
    """
    N = x.shape[-1]
    if _is_scalar(ts):
        if _is_numeric(x, ts):
            weights = np.full(N, float(np.asarray(ts)))  # shape: (N,)
            weights[[0, -1]] *= 0.5
        else:
            weights = concatenate([0.5 * ts, ts * ones(N - 2), 0.5 * ts])  # shape: (N,)
    else:
        times = _time_vector(ts, N)
        first = times[1:2] - times[0:1]  # shape: (1,)
        middle = times[2:] - times[:-2]  # shape: (N - 2,)
        last = times[-1:] - times[-2:-1]  # shape: (1,)
        if _is_numeric(x, ts):
            weights = 0.5 * np.concatenate(
                [np.asarray(first), np.asarray(middle), np.asarray(last)]
            )
        else:
            weights = 0.5 * concatenate([first, middle, last])
    return x @ weights


def derivative(x: Series, ts: Times) -> Series:
    """Time derivative of a time series taken piecewise quadratic (TensCalc's ``tsDerivative``):
    central differences inside, one-sided second-order differences at the ends.

    For dynamics with inputs held between samples, prefer :func:`step` or :func:`ode`: a
    constraint ``derivative(x, ts) == f(x, u)`` ignores the hold and often gives controls with
    high-frequency components (TensCalc's warning).

    Args:
        x (Series): the values, shape (n, N), one time per column, N >= 3.
        ts (Times): the sampling time (a scalar) or the times, shape (N,).

    Returns:
        Series: the derivative, shape: same as x.shape.
    """
    if _is_scalar(ts):
        first = (-1.5 * x[:, 0] + 2 * x[:, 1] - 0.5 * x[:, 2]) / ts  # shape: (n,)
        middle = (-0.5 / ts) * (x[:, :-2] - x[:, 2:])  # shape: (n, N - 2)
        last = (0.5 * x[:, -3] - 2 * x[:, -2] + 1.5 * x[:, -1]) / ts  # shape: (n,)
        return _join_columns(first, middle, last)
    # the derivative at t_k of the parabola through three neighboring samples, as TensCalc
    times = _time_vector(ts, x.shape[1])
    t0, t1, t2 = times[:-2], times[1:-1], times[2:]  # shape: (N - 2,) each
    # weights of x[k-1], x[k], x[k+1] for the derivative at the middle time t1
    middle = (
        _scale_columns(x[:, :-2], (t1 - t2) / ((t0 - t2) * (t0 - t1)))
        + _scale_columns(x[:, 1:-1], (t0 + t2 - 2 * t1) / ((t1 - t2) * (t0 - t1)))
        + _scale_columns(x[:, 2:], (t0 - t1) / ((t0 - t2) * (t2 - t1)))
    )  # shape: (n, N - 2)
    a, b, c = times[0], times[1], times[2]
    first = (
        (2 * a - b - c) / ((a - c) * (a - b)) * x[:, 0]
        + (c - a) / ((b - c) * (a - b)) * x[:, 1]
        + (a - b) / ((a - c) * (b - c)) * x[:, 2]
    )  # shape: (n,)
    a, b, c = times[-3], times[-2], times[-1]
    last = (
        (c - b) / ((a - b) * (a - c)) * x[:, -3]
        + (a - c) / ((a - b) * (b - c)) * x[:, -2]
        + (a + b - 2 * c) / ((a - c) * (c - b)) * x[:, -1]
    )  # shape: (n,)
    return _join_columns(first, middle, last)


def derivative2(x: Series, ts: Series | float) -> Series:
    """Second time derivative of a time series taken piecewise quadratic, with a constant sampling
    time (TensCalc's ``tsDerivative2`` with a scalar ``ts``): the second difference of the three
    nearest samples.

    Args:
        x (Series): the values, shape (n, N), one time per column, N >= 3.
        ts (Series | float): the sampling time, a scalar.

    Returns:
        Series: the second derivative, shape: same as x.shape.
    """
    if not _is_scalar(ts):
        raise NotImplementedError("derivative2 takes a constant sampling time (a scalar ts)")
    inverse_ts2 = 1 / (ts * ts)
    first = x[:, 0] - 2 * x[:, 1] + x[:, 2]  # shape: (n,)
    middle = x[:, :-2] - 2 * x[:, 1:-1] + x[:, 2:]  # shape: (n, N - 2)
    last = x[:, -3] - 2 * x[:, -2] + x[:, -1]  # shape: (n,)
    return inverse_ts2 * _join_columns(first, middle, last)


def dot(x1: Series, x2: Series) -> Series:
    """Dot products of two time series of vectors, time by time (TensCalc's ``tsDot``).

    Args:
        x1 (Series): the first time series, shape (n, N).
        x2 (Series): the second time series, shape (n, N).

    Returns:
        Series: the dot products, shape (N,).
    """
    if _is_numeric(x1, x2):
        return np.sum(np.asarray(x1) * np.asarray(x2), axis=0)
    product = x1 * x2  # shape: (n, N)
    return ones(x1.shape[0]) @ product


def cross(x1: Series, x2: Series) -> Series:
    """Cross products of two time series of 3-vectors, time by time (TensCalc's ``tsCross``).

    Args:
        x1 (Series): the first time series, shape (3, N).
        x2 (Series): the second time series, shape (3, N).

    Returns:
        Series: the cross products, shape (3, N).
    """
    return x1[[1, 2, 0], :] * x2[[2, 0, 1], :] - x1[[2, 0, 1], :] * x2[[1, 2, 0], :]


def _rows_times(row: Series, x: Series) -> Series:
    """Each column ``x[:, k]`` times ``row[k]``.

    Args:
        row (Series): shape (N,).
        x (Series): shape (n, N).

    Returns:
        Series: shape: same as x.shape.
    """
    if _is_numeric(row, x):
        return np.asarray(x) * np.asarray(row)[None, :]
    return x @ diag(as_expression(row))


def _stack_rows(first: Series, rest: Series) -> Series:
    """The matrix with the row ``first`` (shape (N,)) above ``rest`` (shape (3, N))."""
    if _is_numeric(first, rest):
        return np.vstack([np.asarray(first), np.asarray(rest)])
    return concatenate([first.reshape(1, first.shape[0]), rest], axis=0)


def _quaternion_parts(q: Series) -> tuple[Series | None, Series]:
    """The scalar part (``None`` for a pure quaternion, a 3-vector) and the vector part of ``q``."""
    if q.shape[0] == 4:
        return q[0, :], q[1:4, :]
    if q.shape[0] == 3:
        return None, q
    raise ValueError(f"a quaternion has 4 rows, or 3 for a pure one, not {q.shape[0]}")


def _full_quaternion_parts(q: Series) -> tuple[Series, Series]:
    """The scalar part and the vector part of ``q``, which must have 4 rows."""
    scalar, vector = _quaternion_parts(q)
    if scalar is None:
        raise ValueError("the first quaternion must have 4 rows")
    return scalar, vector


def _quaternion_product(p: Series, q: Series, conjugate_p: bool) -> Series:
    """The products ``p q`` (or ``p* q``) of two time series of quaternions."""
    p0, pv = _full_quaternion_parts(p)
    q0, qv = _quaternion_parts(q)
    if conjugate_p:
        pv = -pv
    if q0 is None:  # full times pure: (-pv . qv, p0 qv + pv x qv)
        return _stack_rows(-dot(pv, qv), _rows_times(p0, qv) + cross(pv, qv))
    scalar = p0 * q0 - dot(pv, qv)  # shape: (N,)
    vector = _rows_times(p0, qv) + _rows_times(q0, pv) + cross(pv, qv)  # shape: (3, N)
    return _stack_rows(scalar, vector)


def qdot(q1: Series, q2: Series) -> Series:
    """Products ``q1 q2`` of two time series of quaternions, time by time (TensCalc's
    ``tsQdot``). A quaternion is a column ``(q0, qv)`` of 4 entries; ``q2`` may have 3 rows, a pure
    quaternion ``(0, q2)``.

    Args:
        q1 (Series): the first quaternions, shape (4, N).
        q2 (Series): the second quaternions, shape (4, N) or (3, N).

    Returns:
        Series: the products, shape (4, N).
    """
    return _quaternion_product(q1, q2, conjugate_p=False)


def qdot_star(q1: Series, q2: Series) -> Series:
    """Products ``q1* q2`` of the conjugates of ``q1`` and ``q2``, time by time (TensCalc's
    ``tsQdotStar``).

    Args:
        q1 (Series): the first quaternions, shape (4, N).
        q2 (Series): the second quaternions, shape (4, N) or (3, N).

    Returns:
        Series: the products, shape (4, N).
    """
    return _quaternion_product(q1, q2, conjugate_p=True)


def rotation(q: Series, x: Series) -> Series:
    """Rotation of a time series of 3-vectors by unit quaternions, ``q x q*`` (TensCalc's
    ``tsRotation``): with ``q = (cos(theta / 2), omega sin(theta / 2))``, the rotation by the angle
    ``theta`` about the unit vector ``omega``, ``R x`` with ``R = expm(theta skew(omega))``.

    Args:
        q (Series): the unit quaternions, shape (4, N).
        x (Series): the vectors, shape (3, N).

    Returns:
        Series: the rotated vectors, shape (3, N).
    """
    q0, qv = _full_quaternion_parts(q)
    # q x = (-qv . x, q0 x + qv x x), then (q x) q* keeps the vector part
    minus_scalar = dot(qv, x)  # shape: (N,)
    vector = _rows_times(q0, x) + cross(qv, x)  # shape: (3, N)
    return _rows_times(minus_scalar, qv) + _rows_times(q0, vector) + cross(qv, vector)


def rotation_t(q: Series, x: Series) -> Series:
    """Rotation by the inverse of unit quaternions, ``q* x q``, that is ``R' x`` (TensCalc's
    ``tsRotationT``).

    Args:
        q (Series): the unit quaternions, shape (4, N).
        x (Series): the vectors, shape (3, N).

    Returns:
        Series: the rotated vectors, shape (3, N).
    """
    q0, qv = _full_quaternion_parts(q)
    scalar = dot(qv, x)  # shape: (N,)
    vector = _rows_times(q0, x) + cross(x, qv)  # shape: (3, N)
    return _rows_times(scalar, qv) + _rows_times(q0, vector) + cross(vector, qv)


def integrate(x: Series, x0: Series, ts: Times, method: str = "forward_euler") -> Series:
    """Running integral of a time series from an initial value (TensCalc's ``tsIntegrate``).

    The column ``k`` is ``x0`` plus the integral of ``x`` up to ``t_k``: by the forward Euler rule
    (TensCalc's default), ``x0 + sum_{j < k} h_j x[:, j]``, or by the trapezoidal rule,
    ``x0 + sum_{j < k} h_j (x[:, j] + x[:, j + 1]) / 2``, with ``h_j = t_{j+1} - t_j``. The sum
    is a product by a triangular matrix of ``N - 1`` by ``N - 1`` entries, so the computation grows
    as ``N^2``.

    Args:
        x (Series): the values, shape (n, N).
        x0 (Series): the initial value, shape (n,).
        ts (Times): the sampling time (a scalar) or the times, shape (N,).
        method (str): ``"forward_euler"`` or ``"trapezoidal"``.

    Returns:
        Series: the running integral, shape: same as x.shape.
    """
    n, N = x.shape
    h = _steps(ts, N)
    if method == "forward_euler":
        terms = _scale_columns(x[:, :-1], h)  # shape: (n, N - 1)
    elif method == "trapezoidal":
        terms = _scale_columns(0.5 * (x[:, :-1] + x[:, 1:]), h)  # shape: (n, N - 1)
    else:
        raise ValueError(f"unknown method {method!r}: 'forward_euler' or 'trapezoidal'")
    upper = np.triu(np.ones((N - 1, N - 1)))  # shape: (N - 1, N - 1): sums of the first terms
    if _is_numeric(x, x0, ts):
        x0 = np.asarray(x0, dtype=float)
        return np.column_stack([x0, x0[:, None] + np.asarray(terms) @ upper])
    x0 = as_expression(x0)
    upper = as_expression(upper)
    starts = x0.reshape(n, 1) @ ones(1, N - 1)  # shape: (n, N - 1)
    return concatenate([x0.reshape(n, 1), starts + terms @ upper], axis=1)


def _call(f: Callable[..., Series], x: Series, inputs: list[Series]) -> Series:
    """``f(x, *inputs)``."""
    return f(x, *inputs)


def step(f: Callable[..., Series], method: str = "forward_euler") -> Callable[..., Series]:
    """One step of an integration method for :math:`\\dot x = f(x, u)`, with ``u`` held over the
    step (zero-order hold): a function ``F(x, u, h, x_next=None)`` that gives the value at the end of
    the step, for an equality constraint written explicitly, as CasADi's ``simpleRK``:

    .. code-block:: python

       F = tc.timeseries.step(f, method="rk4")
       dynamics = [x[:, 1:] == F(x[:, :-1], u, Ts)]

    ``F`` works on many steps at once: ``x`` holds the states at the starts of the steps, one per
    column, ``u`` the inputs, ``h`` the step lengths (a scalar, or one per column). With an
    implicit method (``"backward_euler"``, ``"mid_point"``, ``"trapezoidal"``), the value depends on
    the states at the ends, given as ``x_next``: ``x[:, 1:] == F(x[:, :-1], u, Ts, x_next=x[:,
    1:])``.

    Args:
        f (Callable[..., Series]): the vector field, ``f(x, u)`` (or ``f(x)`` when ``u`` is
            ``None``), computed column by column: for states of shape (n, M) and inputs of shape
            (m, M), it returns shape (n, M).
        method (str): ``"forward_euler"`` (the default), ``"backward_euler"``, ``"mid_point"``
            (the implicit mid-point rule), ``"trapezoidal"`` or ``"rk4"`` (the classical
            Runge-Kutta method of order 4).

    Returns:
        Callable[..., Series]: ``F(x, u, h, x_next=None)``.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}: one of {', '.join(METHODS)}")

    def F(x: Series, u: Series | None, h: Times, x_next: Series | None = None) -> Series:
        inputs = [] if u is None else [u]
        if x_next is None:
            if method in IMPLICIT:
                raise ValueError(f"the method {method!r} is implicit: give x_next")
            x_next = x  # the explicit methods do not use it
        if method == "forward_euler":
            return x + _scale_columns(_call(f, x, inputs), h)
        if method == "backward_euler":
            return x + _scale_columns(_call(f, x_next, inputs), h)
        if method == "trapezoidal":
            average = 0.5 * (_call(f, x, inputs) + _call(f, x_next, inputs))
            return x + _scale_columns(average, h)
        if method == "mid_point":
            return x + _scale_columns(_call(f, 0.5 * (x + x_next), inputs), h)
        # rk4
        k1 = _call(f, x, inputs)
        k2 = _call(f, x + _scale_columns(k1, 0.5 * h), inputs)
        k3 = _call(f, x + _scale_columns(k2, 0.5 * h), inputs)
        k4 = _call(f, x + _scale_columns(k3, h), inputs)
        return x + _scale_columns(k1 + 2 * k2 + 2 * k3 + k4, h / 6)

    return F


def ode(
    x: Expression,
    f: Callable[..., Series],
    ts: Times,
    u_zoh: Expression | None = None,
    u_continuous: Expression | None = None,
    method: str = "forward_euler",
    with_time: bool = False,
) -> Expression:
    """Equality constraints that make a trajectory satisfy :math:`\\dot x = f(x, u, d, t)` at the
    sampling times (TensCalc's ``tsODE``).

    The input ``u_zoh`` is held constant between samples (zero-order hold) and ``u_continuous`` is
    taken continuous, as the samples of a signal; ``f`` takes the states, then the inputs given, in
    that order, then the times if ``with_time``: ``f(x, u)``, ``f(x, u, d)``, ``f(x, d)``, ``f(x,
    u, t)``... Each argument holds one time per column. Of the methods of :func:`step`, the implicit
    ones and ``"rk4"`` evaluate ``u_continuous`` at the end of a step (``"backward_euler"``,
    ``"trapezoidal"``), at its middle as the average of the samples (``"mid_point"``, ``"rk4"``),
    and the times likewise.

    Args:
        x (Expression): the states, shape (n, N), one time per column.
        f (Callable[..., Series]): the vector field, computed column by column.
        ts (Times): the sampling time (a scalar) or the times, shape (N,).
        u_zoh (Expression | None): the inputs held between samples, shape (m, N - 1) or (m, N)
            (the last column is then unused).
        u_continuous (Expression | None): the continuous inputs, shape (p, N).
        method (str): one of ``"forward_euler"`` (the default), ``"backward_euler"``,
            ``"mid_point"``, ``"trapezoidal"``, ``"rk4"``.
        with_time (bool): pass the times to ``f`` as its last argument, shape (N - 1,).

    Returns:
        Expression: the ``n (N - 1)`` equalities, ``x[:, 1:] == ...``.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}: one of {', '.join(METHODS)}")
    N = x.shape[1]
    h = _steps(ts, N)
    times: Series | None = None  # shape: (N,), when f takes the times
    if with_time and _is_scalar(ts):
        times = ts * as_expression(np.arange(N, dtype=float))
    elif with_time:
        times = _time_vector(ts, N)
    held = [] if u_zoh is None else [u_zoh[:, : N - 1]]
    if u_zoh is not None and u_zoh.shape[1] not in (N - 1, N):
        raise ValueError(f"u_zoh has {u_zoh.shape[1]} columns, not {N - 1} or {N}")
    if u_continuous is not None and u_continuous.shape[1] != N:
        raise ValueError(f"u_continuous has {u_continuous.shape[1]} columns, not {N}")

    def inputs_at(where: str) -> list[Series]:
        """The inputs of ``f`` at the start, middle or end of each step."""
        values: list[Series] = list(held)
        if u_continuous is not None:
            start, end = u_continuous[:, : N - 1], u_continuous[:, 1:]
            values.append({"start": start, "end": end, "middle": 0.5 * (start + end)}[where])
        if times is not None:
            start, end = times[: N - 1], times[1:]
            values.append({"start": start, "end": end, "middle": 0.5 * (start + end)}[where])
        return values

    start, end = x[:, : N - 1], x[:, 1:]
    if method == "forward_euler":
        right = start + _scale_columns(f(start, *inputs_at("start")), h)
    elif method == "backward_euler":
        right = start + _scale_columns(f(end, *inputs_at("end")), h)
    elif method == "trapezoidal":
        average = 0.5 * (f(start, *inputs_at("start")) + f(end, *inputs_at("end")))
        right = start + _scale_columns(average, h)
    elif method == "mid_point":
        right = start + _scale_columns(f(0.5 * (start + end), *inputs_at("middle")), h)
    else:  # rk4
        k1 = f(start, *inputs_at("start"))
        k2 = f(start + _scale_columns(k1, 0.5 * h), *inputs_at("middle"))
        k3 = f(start + _scale_columns(k2, 0.5 * h), *inputs_at("middle"))
        k4 = f(start + _scale_columns(k3, h), *inputs_at("end"))
        right = start + _scale_columns(k1 + 2 * k2 + 2 * k3 + k4, h / 6)
    return end == right


# numpy's and SciPy's names for the same operations
trapezoid = integral
gradient = derivative


def cumulative_trapezoid(x: Series, x0: Series, ts: Times) -> Series:
    """Running integral by the trapezoidal rule: :func:`integrate` with ``method="trapezoidal"``
    (SciPy's ``cumulative_trapezoid`` with ``initial=x0``).

    Args:
        x (Series): the values, shape (n, N).
        x0 (Series): the initial value, shape (n,).
        ts (Times): the sampling time (a scalar) or the times, shape (N,).

    Returns:
        Series: the running integral, shape: same as x.shape.
    """
    return integrate(x, x0, ts, method="trapezoidal")
