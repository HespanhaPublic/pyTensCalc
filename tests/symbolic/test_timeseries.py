"""The module of time series: values against numpy and SciPy, symbolic against numeric, gradients
by finite differences, the discretizations of ODEs (their order, step against ode), and the
dynamics of the MPC examples written by hand against the helpers."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.integrate
from helpers import check_gradient, random_values

import pytenscalc as tc

ts = tc.timeseries
RNG = np.random.default_rng(3)
N = 7
X = RNG.standard_normal((3, N))  # shape: (3, N)
Y = RNG.standard_normal((3, N))  # shape: (3, N)
TIMES = np.cumsum(RNG.uniform(0.5, 1.5, N))  # shape: (N,), increasing
TS = 0.3


def _unit_quaternions(rng: np.random.Generator, n: int) -> np.ndarray:
    q = rng.standard_normal((4, n))  # shape: (4, n)
    return q / np.linalg.norm(q, axis=0)


def _rotation_matrix(q: np.ndarray) -> np.ndarray:
    """The rotation matrix of a unit quaternion (q0, qv)."""
    q0, (a, b, c) = q[0], q[1:]
    return np.array(
        [
            [q0**2 + a**2 - b**2 - c**2, 2 * (a * b - q0 * c), 2 * (a * c + q0 * b)],
            [2 * (a * b + q0 * c), q0**2 - a**2 + b**2 - c**2, 2 * (b * c - q0 * a)],
            [2 * (a * c - q0 * b), 2 * (b * c + q0 * a), q0**2 - a**2 - b**2 + c**2],
        ]
    )


def _quaternion_product(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p0, pv, q0, qv = p[0], p[1:], q[0], q[1:]
    return np.concatenate([[p0 * q0 - pv @ qv], p0 * qv + q0 * pv + np.cross(pv, qv)])


def test_numeric_values_match_numpy_and_scipy() -> None:
    np.testing.assert_allclose(ts.integral(X, TS), np.trapezoid(X, dx=TS, axis=1))
    np.testing.assert_allclose(ts.integral(X, TIMES), np.trapezoid(X, TIMES, axis=1))
    np.testing.assert_allclose(ts.derivative(X, TS), np.gradient(X, TS, axis=1, edge_order=2))
    np.testing.assert_allclose(ts.derivative(X, TIMES), np.gradient(X, TIMES, axis=1, edge_order=2))
    second = (X[:, :-2] - 2 * X[:, 1:-1] + X[:, 2:]) / TS**2  # shape: (3, N - 2)
    expected = np.column_stack([second[:, 0], second, second[:, -1]])  # ends: nearest three
    np.testing.assert_allclose(ts.derivative2(X, TS), expected)
    np.testing.assert_allclose(ts.dot(X, Y), np.sum(X * Y, axis=0))
    np.testing.assert_allclose(ts.cross(X, Y), np.cross(X, Y, axis=0))
    x0 = RNG.standard_normal(3)
    np.testing.assert_allclose(
        ts.cumulative_trapezoid(X, x0, TIMES),
        x0[:, None] + scipy.integrate.cumulative_trapezoid(X, TIMES, axis=1, initial=0),
    )
    euler = x0[:, None] + np.concatenate([np.zeros((3, 1)), np.cumsum(X[:, :-1] * TS, 1)], 1)
    np.testing.assert_allclose(ts.integrate(X, x0, TS), euler)
    assert ts.trapezoid is ts.integral and ts.gradient is ts.derivative


def test_quaternions() -> None:
    q = _unit_quaternions(RNG, N)
    p = _unit_quaternions(RNG, N)
    for k in range(N):
        np.testing.assert_allclose(ts.qdot(q, p)[:, k], _quaternion_product(q[:, k], p[:, k]))
        conjugate = q[:, k] * np.array([1, -1, -1, -1])
        np.testing.assert_allclose(
            ts.qdot_star(q, p)[:, k], _quaternion_product(conjugate, p[:, k])
        )
        pure = np.concatenate([[0.0], X[:, k]])
        np.testing.assert_allclose(ts.qdot(q, X)[:, k], _quaternion_product(q[:, k], pure))
        R = _rotation_matrix(q[:, k])
        np.testing.assert_allclose(ts.rotation(q, X)[:, k], R @ X[:, k])
        np.testing.assert_allclose(ts.rotation_t(q, X)[:, k], R.T @ X[:, k])


x = tc.variable("x", 3, N)
y = tc.variable("y", 3, N)
q = tc.variable("q", 4, N)
x0 = tc.variable("x0", 3)
times = tc.variable("times", N)
Ts = tc.variable("Ts")
SYMBOLIC = {
    "integral": (lambda a: ts.integral(a["x"], a["Ts"]), "x"),
    "integral_times": (lambda a: ts.integral(a["x"], a["times"]), "x"),
    "derivative": (lambda a: ts.derivative(a["x"], a["Ts"]), "x"),
    "derivative_times": (lambda a: ts.derivative(a["x"], a["times"]), "times"),
    "derivative2": (lambda a: ts.derivative2(a["x"], a["Ts"]), "x"),
    "dot": (lambda a: ts.dot(a["x"], a["y"]), "x"),
    "cross": (lambda a: ts.cross(a["x"], a["y"]), "x"),
    "qdot": (lambda a: ts.qdot(a["q"], a["x"]), "q"),
    "qdot_star": (lambda a: ts.qdot_star(a["q"], a["q"]), "q"),
    "rotation": (lambda a: ts.rotation(a["q"], a["x"]), "q"),
    "rotation_t": (lambda a: ts.rotation_t(a["q"], a["x"]), "x"),
    "integrate": (lambda a: ts.integrate(a["x"], a["x0"], a["Ts"]), "x"),
    "integrate_times": (
        lambda a: ts.integrate(a["x"], a["x0"], a["times"], method="trapezoidal"),
        "times",
    ),
}


@pytest.mark.parametrize("name", sorted(SYMBOLIC))
def test_symbolic_matches_numeric_and_gradients(name: str) -> None:
    build, variable = SYMBOLIC[name]
    values = random_values([x, y, q, x0, Ts], seed=1)
    values["times"] = TIMES
    symbols = {"x": x, "y": y, "q": q, "x0": x0, "times": times, "Ts": Ts}
    expression = build(symbols)
    numeric = build(values)
    np.testing.assert_allclose(tc.evaluate(expression, values), numeric, atol=1e-12)
    check_gradient(expression, symbols[variable], values, second_order=False)


def _decay(z: tc.Expression | np.ndarray) -> tc.Expression | np.ndarray:
    return -z


@pytest.mark.parametrize(
    ("method", "order"),
    [("forward_euler", 1), ("backward_euler", 1), ("mid_point", 2), ("trapezoidal", 2), ("rk4", 4)],
)
def test_ode_order(method: str, order: int) -> None:
    """The residual of the exact solution of x' = -x is of order h^(order + 1) per step."""
    errors = []
    for steps in (20, 40):
        h = 1.0 / steps
        exact = np.exp(-h * np.arange(steps + 1))[None, :]  # shape: (1, steps + 1)
        z = tc.variable("z", 1, steps + 1)
        constraint = ts.ode(z, _decay, h, method=method)
        errors.append(np.max(np.abs(tc.evaluate(constraint, {"z": exact}))))
    assert np.log2(errors[0] / errors[1]) == pytest.approx(order + 1, abs=0.15)


@pytest.mark.parametrize("method", ts.METHODS)
def test_step_matches_ode(method: str) -> None:
    """ts.ode and the constraint written with ts.step give the same values, with a held input."""
    state = tc.variable("state", 2, N)
    u = tc.variable("u", 1, N - 1)

    def f(z: tc.Expression, v: tc.Expression) -> tc.Expression:
        return tc.vstack([z[1, :], -tc.sin(z[0, :]) + v[0, :]])

    F = ts.step(f, method)
    end = state[:, 1:] if method in ("backward_euler", "mid_point", "trapezoidal") else None
    explicit = state[:, 1:] == F(state[:, :-1], u, Ts, x_next=end)
    helper = ts.ode(state, f, Ts, u_zoh=u, method=method)
    values = random_values([state, u, Ts], seed=2)
    np.testing.assert_allclose(tc.evaluate(helper, values), tc.evaluate(explicit, values))


def test_ode_inputs_and_times() -> None:
    """A continuous input and the times reach f at the right points of each step."""
    z = tc.variable("z", 1, N)
    d = tc.variable("d", 1, N)
    values = random_values([z, d], seed=4)
    values["times"] = TIMES

    def f(state, signal, t):
        return state * signal + t.reshape(1, t.shape[0])

    constraint = ts.ode(z, f, times, u_continuous=d, method="trapezoidal", with_time=True)
    Z, D = values["z"], values["d"]
    h = np.diff(TIMES)
    right = Z[:, :-1] + h / 2 * (
        Z[:, :-1] * D[:, :-1] + TIMES[:-1] + Z[:, 1:] * D[:, 1:] + TIMES[1:]
    )
    np.testing.assert_allclose(tc.evaluate(constraint, values), Z[:, 1:] - right)


def test_implicit_step_needs_the_end() -> None:
    F = ts.step(_decay, "trapezoidal")
    with pytest.raises(ValueError, match="implicit"):
        F(x[:, :-1], None, Ts)


def test_examples_dynamics_by_hand_match_the_helpers() -> None:
    """The dynamics that the MPC examples write by hand give the constraint values of tc.timeseries
    (the docs show the line by hand first, the helpers as shortcuts)."""
    # examples/mpcmhe_unicycle.py: forward Euler with the speed and turning rate held
    n = 12
    state = tc.variable("state", 4, n)
    u = tc.variable("u", 1, n - 1)
    d = tc.variable("d", 1, n - 1)
    v = tc.variable("v")
    heading = state[2, :-1]
    by_hand = state[:, 1:] == state[:, :-1] + Ts * tc.vstack(
        [v * tc.cos(heading), v * tc.sin(heading), u, d]
    )

    def unicycle(z, inputs):
        return tc.vstack([v * tc.cos(z[2, :]), v * tc.sin(z[2, :]), inputs[0:1, :], inputs[1:2, :]])

    inputs = tc.vstack([u, d])
    helper = ts.ode(state, unicycle, Ts, u_zoh=inputs)
    values = random_values([state, u, d, v, Ts], seed=6)
    np.testing.assert_allclose(tc.evaluate(helper, values), tc.evaluate(by_hand, values))

    # examples/mpc_unicycle.py: trapezoidal with the turning rate and the target's velocity held
    pursuit = tc.variable("pursuit", 5, n)
    target = tc.variable("target", 2)
    trapezoidal_by_hand = pursuit[:, 1:] == pursuit[:, :-1] + Ts * tc.vstack(
        [
            v * (tc.cos(pursuit[2, :-1]) + tc.cos(pursuit[2, 1:])) / 2,
            v * (tc.sin(pursuit[2, :-1]) + tc.sin(pursuit[2, 1:])) / 2,
            u,
            tc.repmat(target, [1, n - 1]),
        ]
    )

    def pursuer(z, turn):
        columns = z.shape[1]
        return tc.vstack(
            [v * tc.cos(z[2, :]), v * tc.sin(z[2, :]), turn, tc.repmat(target, [1, columns])]
        )

    F = ts.step(pursuer, "trapezoidal")
    with_step = pursuit[:, 1:] == F(pursuit[:, :-1], u, Ts, x_next=pursuit[:, 1:])
    values = random_values([pursuit, u, target, v, Ts], seed=7)
    np.testing.assert_allclose(
        tc.evaluate(with_step, values), tc.evaluate(trapezoidal_by_hand, values), atol=1e-14
    )


def test_rotation_refuses_a_pure_quaternion():
    pure = np.ones((3, 5))
    for rotate in (ts.rotation, ts.rotation_t):
        with pytest.raises(ValueError, match="4 rows"):
            rotate(pure, np.ones((3, 5)))


def test_derivative_refuses_times_of_another_length():
    with pytest.raises(ValueError, match="vector of times"):
        ts.derivative(np.ones((2, 5)), np.arange(4.0))
