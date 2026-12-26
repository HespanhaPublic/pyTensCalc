"""Interior-point solver: ports of TensCalc's examples ``l1l2estimationCS.m``,
``robustRegressL1.m``, ``dist2convex.m``, ``mpc_dcmotor.m``, ``mpc_quadcopter.m`` and
``mpcmhe_dcmotor.m`` and
``mpcmhe_unicycle.m`` (reduced sizes), checked against SciPy and closed forms on both backends.
"""

from __future__ import annotations

import dataclasses
import functools
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.optimize
from test_optimize import BACKENDS

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
import cournot
import disturbance_attenuation
import helicopter_path
import mpc_dcmotor
import mpc_quadcopter
import mpcmhe_dcmotor
import mpcmhe_unicycle
import portfolio

import pytenscalc as tc


def _make_solver(backend: str, tmp_path, name: str, **kwargs) -> object:
    folder = tmp_path if backend.startswith("c") else None
    return tc.optimize(backend=backend, classname=name, folder=folder, **kwargs)()


def _huber(r: np.ndarray, w: float) -> np.ndarray:
    """``min_s (r - s)^2 + w |s|``, entry by entry."""
    return np.where(np.abs(r) <= w / 2, r**2, w * np.abs(r) - w**2 / 4)


class TestL1L2Estimation:
    """``l1l2estimationCS.m``: smoothing of measurements with outliers."""

    N = 40
    rng = np.random.default_rng(1)
    times = np.cumsum(np.ceil(rng.random(N)))
    measured = np.round(5 * np.sin(np.abs(times - 20) / 5) + rng.standard_normal(N))
    outliers = rng.random(N) < 0.1
    measured[outliers] = np.round(10 * rng.standard_normal(outliers.sum()))
    inverse_dt = 1 / np.diff(times)
    # second differences: acceleration = second @ position
    first = np.diff(np.eye(N), axis=0) * inverse_dt[:, None]
    second = np.diff(first, axis=0) * inverse_dt[:-1, None]

    measurement = tc.variable("measurement", N)
    dt1 = tc.variable("dt1", N - 1)
    weight2 = tc.variable("weight2acceleration")
    position = tc.variable("position", N)
    velocity = (position[1:] - position[:-1]) * dt1
    acceleration = (velocity[1:] - velocity[:-1]) * dt1[:-1]

    def _set_data(self, solver) -> None:
        solver.set_measurement(self.measured)
        solver.set_dt1(self.inverse_dt)
        solver.set_weight2acceleration(10.0)

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_l2(self, backend, tmp_path):
        cost = tc.sum_squares(self.measurement - self.position) + self.weight2 * tc.sum_squares(
            self.acceleration
        )
        solver = _make_solver(
            backend, tmp_path, "l2", objective=cost, variables=[self.position],
            parameters=[self.measurement, self.dt1, self.weight2],
            outputs={"position": self.position}, options=tc.OptimizeOptions(verbose_level=0),
        )  # fmt: skip
        self._set_data(solver)
        solver.set_position(np.zeros(self.N))
        assert solver.solve(mu0=0.1, max_iter=100).success
        reference = np.linalg.solve(
            np.eye(self.N) + 10 * self.second.T @ self.second, self.measured
        )
        np.testing.assert_allclose(solver.get_outputs()["position"], reference, atol=1e-7)

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_l1l2(self, backend, tmp_path):
        N = self.N
        weight1acceleration = tc.variable("weight1acceleration")
        weight1noise = tc.variable("weight1noise")
        noise1 = tc.variable("noise1", N)
        acceleration1 = tc.variable("acceleration1", N - 2)
        noise1abs = tc.variable("noise1abs", N)
        acceleration1abs = tc.variable("acceleration1abs", N - 2)
        cost = (
            tc.sum_squares(self.measurement - self.position - noise1)
            + self.weight2 * tc.sum_squares(self.acceleration - acceleration1)
            + weight1noise * tc.sum(noise1abs)
            + weight1acceleration * tc.sum(acceleration1abs)
        )
        solver = _make_solver(
            backend, tmp_path, "l1l2", objective=cost,
            variables=[self.position, noise1, acceleration1, noise1abs, acceleration1abs],
            constraints=[noise1 <= noise1abs, noise1 >= -noise1abs,
                         acceleration1 <= acceleration1abs, acceleration1 >= -acceleration1abs],
            parameters=[self.measurement, self.dt1, weight1acceleration, self.weight2,
                        weight1noise],
            outputs={"J": cost, "position": self.position},
            options=tc.OptimizeOptions(verbose_level=0, scale_cost=1, gap_tolerance=1e-3),
        )  # fmt: skip
        self._set_data(solver)
        solver.set_weight1acceleration(1.0)
        solver.set_weight1noise(1.0)
        rng = np.random.default_rng(2)
        solver.set_position(rng.random(N))
        solver.set_noise1(rng.random(N))
        solver.set_acceleration1(rng.random(N - 2))
        solver.set_noise1abs(np.full(N, 10.0))
        solver.set_acceleration1abs(np.full(N - 2, 10.0))
        assert solver.solve(mu0=1.0, max_iter=100).success

        # minimizing over the l1 variables leaves Huber functions of the position
        def reduced_cost(p: np.ndarray) -> float:
            noise = _huber(self.measured - p, 1.0).sum()
            return noise + 10 * _huber(self.second @ p, 1.0 / 10).sum()

        reference = scipy.optimize.minimize(
            reduced_cost, self.measured, method="BFGS", options={"gtol": 1e-10}
        )
        assert solver.get_outputs()["J"] == pytest.approx(reference.fun, rel=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_robust_regression_l1(backend, tmp_path):
    """``robustRegressL1.m``: square-root lasso, with slack variables for the absolute values."""
    m, n = 60, 5
    lambda_ = tc.variable("lambda")
    theta0 = tc.variable("theta0")
    theta = tc.variable("theta", n)
    abs_theta = tc.variable("absTheta", n)
    y = tc.variable("y", m)
    H = tc.variable("H", m, n)
    cost = tc.sqrt(tc.sum_squares(y - theta0 * tc.ones(m) - H @ theta)) + lambda_ * tc.sum(
        abs_theta
    )
    solver = _make_solver(
        backend, tmp_path, "lasso", objective=cost, variables=[theta0, theta, abs_theta],
        constraints=[abs_theta > theta, abs_theta > -theta], parameters=[lambda_, y, H],
        outputs={"theta": theta, "theta0": theta0, "J": cost},
        options=tc.OptimizeOptions(verbose_level=0, scale_cost=1),
    )  # fmt: skip
    rng = np.random.default_rng(3)
    true_theta = rng.standard_normal(n)
    true_theta[rng.random(n) < 0.5] = 0
    H0 = rng.standard_normal((m, n))
    y0 = rng.standard_normal() + H0 @ true_theta + 0.2 * rng.standard_normal(m)
    start = 0.01 * rng.standard_normal(n)
    solver.set_lambda(1.0)
    solver.set_y(y0)
    solver.set_H(H0)
    solver.set_theta0(np.mean(y0 - H0 @ start))
    solver.set_theta(start)
    solver.set_absTheta(np.abs(start) + 1)
    assert solver.solve(mu0=0.001, max_iter=100).success
    outputs = solver.get_outputs()

    # same problem in (theta0, theta, absTheta) with SLSQP
    def reference_cost(z: np.ndarray) -> float:
        return np.linalg.norm(y0 - z[0] - H0 @ z[1 : n + 1]) + z[n + 1 :].sum()

    reference = scipy.optimize.minimize(
        reference_cost,
        np.concatenate([[np.mean(y0)], np.zeros(n), np.ones(n)]),
        method="SLSQP",
        constraints=[
            {"type": "ineq", "fun": lambda z: z[n + 1 :] - z[1 : n + 1]},
            {"type": "ineq", "fun": lambda z: z[n + 1 :] + z[1 : n + 1]},
        ],
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    assert outputs["J"] == pytest.approx(reference.fun, rel=1e-5)
    np.testing.assert_allclose(outputs["theta"], reference.x[1 : n + 1], atol=1e-3)


@pytest.mark.parametrize("backend", BACKENDS)
def test_distance_to_convex_hull(backend, tmp_path):
    """``dist2convex.m``: distance from a point to the convex hull of others, as a quadratic
    program on the simplex."""
    N, d = 20, 4
    rng = np.random.default_rng(4)
    A0 = rng.standard_normal((d, N))
    b0 = rng.standard_normal(d)
    x = tc.variable("x", N)
    AA = tc.variable("AA", N, N)
    bA2 = tc.variable("bA2", N)
    cost = x @ AA @ x - bA2 @ x
    solver = _make_solver(
        backend, tmp_path, "dist2convex", objective=cost, variables=[x],
        constraints=[tc.sum(x) == 1, x >= 0], parameters=[AA, bA2], outputs={"J": cost, "x": x},
        options=tc.OptimizeOptions(verbose_level=0, regularization="fixed"),
    )  # fmt: skip
    solver.set_AA(A0.T @ A0)
    solver.set_bA2(2 * A0.T @ b0)
    solver.set_x(np.full(N, 1 / 2 / N))
    assert solver.solve(mu0=1.0, max_iter=30).success
    outputs = solver.get_outputs()
    solution = np.asarray(outputs["x"])
    assert outputs["J"] == pytest.approx(np.sum((A0 @ solution - b0) ** 2) - b0 @ b0)
    assert np.min(solution) >= 0 and np.sum(solution) == pytest.approx(1)
    # the cost is convex: on the simplex, it exceeds the smallest one by at most this gap
    gradient = 2 * A0.T @ (A0 @ solution - b0)
    assert gradient @ solution - np.min(gradient) < 1e-4


@pytest.mark.parametrize("backend", BACKENDS)
def test_matrix_game_as_linear_program(backend, tmp_path):
    """Value of the matrix game of ``TCgames.m`` (player 1 minimizes ``u' A d``), written as a
    linear program: the Hessian is zero, so the solver relies on ``initial_regularization``."""
    rows, columns = 12, 6
    A0 = np.random.default_rng(5).random((rows, columns))
    A = tc.variable("A", rows, columns)
    u = tc.variable("u", rows)
    v = tc.variable("v")
    solver = _make_solver(
        backend, tmp_path, "game", objective=v, variables=[u, v],
        constraints=[tc.sum(u) == 1, u >= 0, A.T @ u <= v * tc.ones(columns)], parameters=[A],
        outputs={"u": u, "v": v}, options=tc.OptimizeOptions(verbose_level=0),
    )  # fmt: skip
    solver.set_A(A0)
    solver.set_u(np.full(rows, 1 / rows))
    solver.set_v(A0.max() + 1)
    assert solver.solve(mu0=1.0, max_iter=100).success
    outputs = solver.get_outputs()
    reference = scipy.optimize.linprog(
        np.r_[np.zeros(rows), 1.0],
        A_ub=np.c_[A0.T, -np.ones(columns)],
        b_ub=np.zeros(columns),
        A_eq=np.r_[np.ones(rows), 0.0][None, :],
        b_eq=[1.0],
        bounds=[(0, None)] * rows + [(None, None)],
    )
    assert outputs["v"] == pytest.approx(reference.fun, abs=1e-4)
    assert np.max(A0.T @ outputs["u"]) == pytest.approx(reference.fun, abs=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_mpc_dcmotor(backend, tmp_path, monkeypatch):
    """``mpc_dcmotor.m`` (``examples/mpc_dcmotor.py``, horizon 8 instead of 30): the first solve of
    the MPC, a quadratic program with bounds on the states and controls, checked against SLSQP on
    the controls alone (the states follow from the forward-Euler dynamics)."""
    example = mpc_dcmotor
    # the comparisons below are closer than the default tolerance on the gap (1e-5) allows
    tight = functools.partial(tc.OptimizeOptions, gap_tolerance=1e-7)
    monkeypatch.setattr(tc, "OptimizeOptions", tight)
    horizon = 8
    solver_class = example.build_solver(
        tmp_path if backend.startswith("c") else None, backend, horizon, "mpc_dcmotor"
    )
    solver = solver_class()
    example.set_data(solver)
    x_warm, u_warm = example.cold_start(horizon)
    ref = example.reference_angle(example.SAMPLING_TIME * np.arange(horizon))  # shape: (horizon,)
    solver.set(ref=ref, xinit=example.X_INIT, u=u_warm, x=x_warm)
    assert solver.solve(mu0=example.MU0, max_iter=example.MAX_ITER).success
    outputs = solver.get_outputs()

    Ts = example.SAMPLING_TIME
    A = np.eye(2) + Ts * np.array([[0.0, 1.0], [0.0, example.POLE]])
    B = Ts * np.array([0.0, example.GAIN])
    weights = np.full(horizon, Ts)  # trapezoidal rule
    weights[[0, -1]] = Ts / 2

    def states(u: np.ndarray) -> np.ndarray:
        x = [example.X_INIT]
        for control in u:
            x.append(A @ x[-1] + B * control)
        return np.array(x).T  # shape: (2, horizon)

    def cost(u: np.ndarray) -> float:
        x = states(u)
        return weights @ (x[0] - ref) ** 2 + example.LAMBDA_U * weights[:-1] @ u**2

    def state_margins(u: np.ndarray) -> np.ndarray:
        x = states(u)[:, 1:]  # shape: (2, horizon - 1)
        return np.concatenate(
            [(x - example.MIN_X[:, None]).ravel(), (example.MAX_X[:, None] - x).ravel()]
        )

    reference = scipy.optimize.minimize(
        cost,
        np.zeros(horizon - 1),
        method="SLSQP",
        bounds=[(example.MIN_U[0], example.MAX_U[0])] * (horizon - 1),
        constraints=[{"type": "ineq", "fun": state_margins}],
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    assert reference.success
    assert outputs["J"] == pytest.approx(reference.fun, rel=1e-5)
    # the cost weighs u little, so the solver's tolerance (duality gap 5e-6) leaves u near its
    # bounds within 1e-2
    np.testing.assert_allclose(outputs["u"][0], reference.x, atol=2e-2)
    np.testing.assert_allclose(outputs["x"], states(reference.x), atol=1e-3)


@pytest.mark.parametrize("backend", BACKENDS)
def test_mpc_quadcopter(backend, tmp_path):
    """``mpc_quadcopter.m`` (``examples/mpc_quadcopter.py``, horizon 12 instead of 100): the first
    solve of the MPC, nonlinear through the thrust's magnitude, checked against SLSQP on the
    positions alone (the thrusts follow from the dynamics, the slacks from the thrusts)."""
    example = mpc_quadcopter
    horizon = 12
    solver_class = example.build_solver(
        tmp_path if backend.startswith("c") else None, backend, horizon, "mpc_quadcopter"
    )
    solver = solver_class()
    example.set_data(solver)
    p_start, u_start, positive2_start = example.cold_start(example.P_INIT, example.V_INIT, horizon)
    solver.set(
        pinit=example.P_INIT,
        vinit=example.V_INIT,
        p=p_start,
        u=u_start,
        positive2=positive2_start,
    )
    assert solver.solve(mu0=example.MU0, max_iter=example.MAX_ITER).success
    outputs = solver.get_outputs()

    Ts = example.SAMPLING_TIME
    weights = np.full(horizon, Ts)  # trapezoidal rule
    weights[[0, -1]] = Ts / 2

    def trajectory(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = z.reshape(3, horizon)
        v = tc.timeseries.derivative(p, Ts)  # shape: (3, horizon)
        a = tc.timeseries.derivative2(p, Ts)  # shape: (3, horizon)
        u = a + example.DRAG * v - example.GRAVITY[:, None]  # shape: (3, horizon)
        return p, v, u

    def cost(z: np.ndarray) -> float:
        p, v, u = trajectory(z)
        position_error = np.sum((p - example.P_DESIRED[:, None]) ** 2, axis=0)
        velocity_error = np.sum((v - example.V_DESIRED[:, None]) ** 2, axis=0)
        thrust = np.linalg.norm(u, axis=0)
        return weights @ (
            position_error + example.LAMBDA_V * velocity_error + example.LAMBDA_THRUST * thrust
        )

    def initial_conditions(z: np.ndarray) -> np.ndarray:
        p, v, _ = trajectory(z)
        return np.concatenate([p[:, 0] - example.P_INIT, v[:, 0] - example.V_INIT])

    def margins(z: np.ndarray) -> np.ndarray:
        p, _, u = trajectory(z)
        thrust = np.linalg.norm(u, axis=0)
        return np.concatenate(
            [thrust - example.MIN_THRUST, example.MAX_THRUST - thrust, -example.MIN_ALTITUDE - p[2]]
        )

    reference = scipy.optimize.minimize(
        cost,
        p_start.ravel(),
        method="SLSQP",
        constraints=[
            {"type": "eq", "fun": initial_conditions},
            {"type": "ineq", "fun": margins},
        ],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    # u, the second difference of p over Ts^2, scales the problem badly: SLSQP's line search stops
    # near the optimum (status 8), so check its point instead of its status
    assert reference.status in (0, 8)
    assert np.max(np.abs(initial_conditions(reference.x))) < 1e-8
    assert np.min(margins(reference.x)) > -1e-8
    p, _, u = trajectory(reference.x)
    assert outputs["J"] == pytest.approx(reference.fun, rel=1e-5)
    np.testing.assert_allclose(outputs["p"], p, atol=1e-4)
    # u is the second difference of p over Ts^2 = 4e-4: p's differences of 3e-5 grow 2500 times or
    # more, and how large they are, within the solver's tolerances, depends on its path
    np.testing.assert_allclose(outputs["u"], u, atol=2e-1)
    # an equality constraint, met to the solver's tolerance
    np.testing.assert_allclose(
        outputs["positive2"], example.MAX_THRUST - outputs["m_thrust"], atol=1e-4
    )


@pytest.mark.parametrize("formulation", ["equilibrium", "minmax"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_mpcmhe_dcmotor(backend, formulation, tmp_path):
    """``mpcmhe_dcmotor.m`` (``examples/mpcmhe_dcmotor.py``, horizons T = 10 and L = 20 instead of
    60 and 40): the first solve of the MPC-MHE, a saddle point with latent states, checked by
    each player's best response (L-BFGS-B with the bounds) to the other's equilibrium values;
    with the equilibrium solver (latent states) and with the min-max solver (states as the
    maximizer's variables), which must both pass.
    With L = 8, the past is too short to pin down the initial velocity: the maximizer's problem is
    not concave, and its best response is unbounded."""
    example = mpcmhe_dcmotor
    horizon, backward = 10, 20
    solver_class = example.build_solver(
        tmp_path if backend.startswith("c") else None,
        backend,
        horizon,
        backward,
        "mpcmhe_dcmotor",
        formulation=formulation,
    )
    solver = solver_class()
    example.set_data(solver)
    start = example.cold_start(np.random.RandomState(5489), horizon, backward)
    times = example.SAMPLING_TIME * np.arange(backward)  # shape: (backward,)
    u_past = 2 * np.sin(times)[None, :]  # shape: (1, backward)
    y_past = (0.2 + 0.3 * times + 0.01 * np.cos(7 * times))[None, :]  # shape: (1, backward)
    t = backward * example.SAMPLING_TIME
    result, outputs = example.solve(solver, start, u_past, y_past, t, horizon)
    assert result.success
    outputs = {name: np.asarray(value) for name, value in outputs.items()}  # JAX arrays too

    Ts = example.SAMPLING_TIME
    ref = example.reference_angle(t + Ts * np.arange(horizon))  # shape: (horizon,)

    def weights(n: int) -> np.ndarray:
        w = np.full(n, Ts)  # trapezoidal rule
        w[[0, -1]] = Ts / 2
        return w

    def cost(u_future: np.ndarray, x0: np.ndarray, d: np.ndarray) -> float:
        u = np.concatenate([u_past[0], u_future]) + d  # shape: (backward + horizon,)
        x = [x0]
        for v in u:
            x.append(x[-1] + Ts * np.array([x[-1][1], example.POLE * x[-1][1] + example.GAIN * v]))
        angle = np.array(x)[:, 0]  # shape: (backward + horizon + 1,)
        return (
            weights(horizon) @ (angle[-horizon:] - ref) ** 2
            + example.LAMBDA_U * weights(horizon) @ u_future**2
            - example.LAMBDA_D * weights(backward + horizon) @ d**2
            - example.LAMBDA_N * weights(backward) @ (angle[:backward] - y_past[0]) ** 2
        )

    u_star = outputs["uFuture"][0]  # shape: (horizon,)
    x0_star = outputs["x"][:, 0]  # shape: (2,)
    d_star = outputs["d"][0]  # shape: (backward + horizon,)
    assert outputs["J"] == pytest.approx(cost(u_star, x0_star, d_star), rel=1e-10)
    options = {"ftol": 1e-15, "gtol": 1e-12, "maxiter": 10000}
    best_u = scipy.optimize.minimize(
        lambda u: cost(u, x0_star, d_star),
        np.zeros(horizon),
        method="L-BFGS-B",
        bounds=[(-example.MAX_U[0], example.MAX_U[0])] * horizon,
        options=options,
    )
    best_d = scipy.optimize.minimize(
        lambda z: -cost(u_star, z[:2], z[2:]),
        np.zeros(2 + backward + horizon),
        method="L-BFGS-B",
        bounds=[(None, None)] * 2 + [(-example.MAX_D[0], example.MAX_D[0])] * (backward + horizon),
        options=options,
    )
    # with tolerances this tight and gradients by finite differences, L-BFGS-B may stop with an
    # abnormal line search (status 2) at the precision of the rounding, depending on the last bits
    # of its input; the values below check the optimum
    assert best_u.status in (0, 2) and best_d.status in (0, 2)
    # the interior point stops at a duality gap of about 1e-5
    assert outputs["J"] == pytest.approx(best_u.fun, abs=1e-5)
    assert outputs["J"] == pytest.approx(-best_d.fun, abs=1e-5)
    np.testing.assert_allclose(u_star, best_u.x, atol=1e-2)
    np.testing.assert_allclose(np.concatenate([x0_star, d_star]), best_d.x, atol=1e-3)


@pytest.mark.parametrize("formulation", ["equilibrium", "minmax"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_mpcmhe_unicycle(backend, formulation, tmp_path):
    """``mpcmhe_unicycle.m`` (``examples/mpcmhe_unicycle.py``, horizons T = 12 and L = 8 instead of
    80 and 30): the first solve of the MPC-MHE, a nonlinear saddle point with latent states,
    from two random starts, which must reach the same point; checked by the first-order conditions of
    the maximizer and, at the equilibrium, by the minimizer's local best response (SLSQP from a
    perturbed point);
    with the equilibrium solver (latent states) and with the min-max solver (states as the
    maximizer's variables), which must both pass. The equilibrium found is not a local saddle (the
    evader's cost has a direction of positive curvature), which the equilibrium solver does not
    check. The min-max solver finds another point, a local min-max: the minimizer's cost increases
    around it once the maximizer responds, although not with the maximizer's variables fixed."""
    example = mpcmhe_unicycle
    horizon, backward = 12, 8
    solver_class = example.build_solver(
        tmp_path if backend.startswith("c") else None,
        backend,
        horizon,
        backward,
        "mpcmhe_unicycle",
        formulation=formulation,
    )
    solver = solver_class()
    example.set_data(solver)
    Ts = example.SAMPLING_TIME
    x_now = np.array([0.0, 0.0, 0.0, 2 + backward * Ts, 2.0])
    times = Ts * np.arange(-backward, 0)  # shape: (backward,)
    # the pursuer stood still at the origin while the evader moved right at max_d
    y_past = np.vstack(
        [0 * times, 0 * times, x_now[3] + example.MAX_D * times, x_now[4] + 0 * times]
    )  # shape: (4, backward)
    u_past = np.zeros((1, backward))
    solutions = []
    for seed in (0, 1):
        start = example.cold_start(np.random.default_rng(seed), x_now, horizon, backward)
        result, outputs = example.solve(solver, start, u_past, y_past)
        assert result.success
        solutions.append({name: np.asarray(value) for name, value in outputs.items()})
    assert solutions[0]["J"] == pytest.approx(solutions[1]["J"], rel=1e-6)
    np.testing.assert_allclose(solutions[0]["uFuture"], solutions[1]["uFuture"], atol=1e-4)
    outputs = solutions[0]

    def weights(n: int) -> np.ndarray:
        w = np.full(n, Ts)  # trapezoidal rule
        w[[0, -1]] = Ts / 2
        return w

    def cost(u_future: np.ndarray, x0: np.ndarray, d: np.ndarray) -> float:
        u = np.concatenate([u_past[0], u_future])  # shape: (backward + horizon,)
        x = [x0]
        for u_t, d_t in zip(u, d.T):
            z = x[-1]
            rate = np.array([example.SPEED * np.cos(z[2]), example.SPEED * np.sin(z[2]), u_t, *d_t])
            x.append(z + Ts * rate)
        x = np.array(x).T  # shape: (5, backward + horizon + 1)
        error = x[0:2, -horizon:] - x[3:5, -horizon:]  # shape: (2, horizon)
        noise = x[[0, 1, 3, 4], :backward] - y_past  # shape: (4, backward)
        return (
            weights(horizon) @ np.sum(error**2, axis=0)
            + example.LAMBDA_U * weights(horizon) @ u_future**2
            - example.LAMBDA_D * weights(backward + horizon) @ np.sum(d**2, axis=0)
            - example.LAMBDA_N * weights(backward) @ np.sum(noise**2, axis=0)
        )

    u_star = outputs["uFuture"][0]  # shape: (horizon,)
    x0_star = outputs["x"][:, 0]  # shape: (5,)
    d_star = outputs["d"]  # shape: (2, backward + horizon)
    assert outputs["J"] == pytest.approx(cost(u_star, x0_star, d_star), rel=1e-8)
    slope = scipy.optimize.approx_fprime(u_star, lambda u: cost(u, x0_star, d_star), 1e-7)
    np.testing.assert_allclose(slope[np.abs(u_star) < example.MAX_U - 1e-3], 0, atol=1e-3)
    rng = np.random.default_rng(2)
    options = {"ftol": 1e-14, "maxiter": 1000}
    best_u = scipy.optimize.minimize(
        lambda u: cost(u, x0_star, d_star),
        u_star + 0.05 * rng.standard_normal(horizon),
        method="SLSQP",
        bounds=[(-example.MAX_U, example.MAX_U)] * horizon,
        options=options,
    )
    assert best_u.success
    if formulation == "equilibrium":
        # the interior point stops at a duality gap of about 1e-5
        assert outputs["J"] == pytest.approx(best_u.fun, abs=1e-5)
        np.testing.assert_allclose(u_star, best_u.x, atol=1e-2)

    # the maximizer's problem is not concave: the point of the equilibrium solver is a stationary
    # point of it, not a maximum (SLSQP climbs from it to a larger cost), with a smaller cost than
    # that of the min-max solver; check the gradient in x0, and in each
    # disturbance whose speed bound is inactive
    z_star = np.concatenate([x0_star, d_star.ravel()])  # shape: (5 + 2 (backward + horizon),)

    def evader_cost(z: np.ndarray) -> float:
        return cost(u_star, z[:5], z[5:].reshape(2, -1))

    gradient = scipy.optimize.approx_fprime(z_star, evader_cost, 1e-7)  # shape: same as z_star
    np.testing.assert_allclose(gradient[:5], 0, atol=1e-3)
    inactive = example.MAX_D**2 - np.sum(d_star**2, axis=0) > 1e-3  # shape: (backward + horizon,)
    # the bounds are all active at the min-max: the evader always moves at its largest speed
    assert (inactive.sum() > 0) == (formulation == "equilibrium")
    np.testing.assert_allclose(gradient[5:].reshape(2, -1)[:, inactive], 0, atol=1e-3)


def test_disturbance_attenuation_regions() -> None:
    """The paper's system (13): at x0 = 4 (XNL) the min-max solution of Algorithm 1; at x0 = 1
    (XL) no min-max solution of the first-order conditions, so the control is K x0."""
    da = disturbance_attenuation
    solver = da.build_solver(da.SYSTEM_13, backend="python", cache=False)()
    control, region, solution = da.control(solver, da.SYSTEM_13, 4.0)
    assert region == "XNL"
    np.testing.assert_allclose(solution.v, [0.8275043, 0.30504135], atol=1e-6)
    control, region, solution = da.control(solver, da.SYSTEM_13, 1.0)
    assert region == "XL"
    assert control == pytest.approx(da.SYSTEM_13.gain)


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
def test_disturbance_attenuation_on_c_blocks(tmp_path) -> None:
    """System (14) with N = 12 on c-blocks, whose stage LDL once failed to sort its border rows
    among the stage rows (TypeError); the same solution as the Python backend."""
    da = disturbance_attenuation
    system = dataclasses.replace(da.SYSTEM_14, N=12)
    solutions = [
        da.solve(da.build_solver(system, backend=backend, cache=False)(), system, 3.0)
        for backend in ("python", "c-blocks")
    ]
    assert all(solution.verified for solution in solutions)
    np.testing.assert_allclose(solutions[1].v, solutions[0].v, atol=1e-8)


@pytest.mark.parametrize("backend", BACKENDS)
def test_cournot(backend) -> None:
    """``cournot.py``: the closed form without active capacities, and no firm gains by changing its
    quantities alone when one is active (checked inside ``solve``)."""
    solver = cournot.build_solver(len(cournot.PRICE), backend, verbose_level=0)()
    outputs = cournot.solve(solver, 100.0, 100.0)
    for name, own, other in (
        ("q1", cournot.COST_1, cournot.COST_2),
        ("q2", cournot.COST_2, cournot.COST_1),
    ):
        known = (cournot.PRICE - 2 * own + other) / (3 * cournot.SLOPE)
        np.testing.assert_allclose(outputs[name], known, atol=1e-4)
    outputs = cournot.solve(solver, 3.0, 100.0)
    assert outputs["q1"].sum() == pytest.approx(3.0, abs=1e-4)


@pytest.mark.parametrize("backend", ["python", "c"])
def test_helicopter_path(backend) -> None:
    """``helicopter_path.py``: the constraints hold, every flight is at full speed, and the time is
    that of the energy used: each unit of flight needs ``DISCHARGE_RATE / CHARGE_RATE`` of charge,
    but for the full battery at the start, when the helicopter lands with an empty one."""
    k = 6
    centers, radii = helicopter_path.make_map(100)
    chains = helicopter_path.make_chains(centers, radii, k, 5)
    assert len(chains) == 5
    solver = helicopter_path.build_solver(k, backend, verbose_level=0)()
    solved = 0
    for chain in chains:
        solver.set(centers=centers[chain], radii=radii[chain])
        solver.set(**helicopter_path.start(centers[chain]))
        if not solver.solve(mu0=0.1).success:
            continue
        solved += 1
        outputs = solver.get_outputs()
        q, t = np.asarray(outputs["q"]), np.asarray(outputs["t"])
        assert np.all(np.linalg.norm(q - centers[chain], axis=1) <= radii[chain])
        lengths = np.linalg.norm(np.diff(q, axis=0), axis=1)
        np.testing.assert_array_less(lengths, helicopter_path.SPEED * t + 1e-6)
        charged = helicopter_path.DISCHARGE_RATE * np.sum(t) - 1 + outputs["arrive"][-1]
        expected = charged / helicopter_path.CHARGE_RATE + np.sum(t)
        assert outputs["duration"] == pytest.approx(expected, abs=1e-4)
    assert solved > 0


@pytest.mark.parametrize("backend", ["python-scipy", "c", "c-blocks"])
def test_helicopter_path_at_tight_tolerances(backend) -> None:
    """``helicopter_path.py``, taken as if it were not known to be convex, with tolerances of 1e-8:
    the rounding errors of the active inequalities are then larger than the multiple of the Hessian
    allowed at the exit, and must not make the solver refuse the solutions."""
    k, tight = 10, ("gradient_tolerance", "equalities_tolerance", "gap_tolerance")
    centers, radii = helicopter_path.make_map()
    solver = helicopter_path.build_solver(
        k, backend, verbose_level=0, convexity="ignore", **dict.fromkeys(tight, 1e-8)
    )()
    solved = 0
    chains = helicopter_path.make_chains(centers, radii, k, 60)
    for chain in chains:
        solver.set(centers=centers[chain], radii=radii[chain])
        solver.set(**helicopter_path.start(centers[chain]))
        result = solver.solve(mu0=0.1)
        assert result.reason != tc.ExitReason.WRONG_INERTIA
        solved += result.success
    assert solved >= 0.9 * len(chains)


@pytest.mark.parametrize("backend", BACKENDS)
def test_portfolio(backend) -> None:
    """``portfolio.py``: the cost against SciPy's SLSQP, with the limit of each part active."""
    n = 10
    returns, covariance = portfolio.make_data(n)
    solver = portfolio.build_solver(n, backend, verbose_level=0)()
    solver.set(r=returns, C=covariance, aversion=1.0, most=0.2, x=np.full(n, 1 / n))
    result = solver.solve()
    assert result.success
    outputs = solver.get_outputs()
    reference = scipy.optimize.minimize(
        lambda x: x @ covariance @ x - returns @ x,
        np.full(n, 1 / n),
        method="SLSQP",
        bounds=[(0, 0.2)] * n,
        constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}],
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    assert outputs["x"].max() == pytest.approx(0.2, abs=1e-3)
    assert outputs["variance"] - outputs["expected"] == pytest.approx(reference.fun, abs=1e-4)
