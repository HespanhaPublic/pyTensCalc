"""Port of TensCalc's example ``examples/mpcmhe/mpcmhe_unicycle.m``: MPC-MHE output feedback for a
unicycle pursuer trying to catch a velocity-controlled evader.

The pursuer, a unicycle with a constant speed ``v`` and turning rate ``u``, and the evader, with
velocity ``d``::

    dot x1 = v cos x3,  dot x2 = v sin x3,  dot x3 = u,  dot x4 = d1,  dot x5 = d2

where ``(x1, x2)`` is the pursuer's position, ``x3`` its heading and ``(x4, x5)`` the evader's
position. Only the positions are measured, with noise: the pursuer estimates the state over a
backward horizon of ``L`` samples (moving-horizon estimation) while it plans its turning rate over
a forward horizon of ``T`` samples (MPC), as one saddle-point problem::

    min_uFuture max_{x(-L), d}  int_0^T |(x1, x2) - (x4, x5)|^2 dt + lambda_u int_0^T uFuture^2 dt
                                - lambda_d int_{-L}^T |d|^2 dt - lambda_n int_{-L}^0 |n|^2 dt

(trapezoidal rule), subject to ``uFuture^2 <= max_u^2`` (the minimizer's constraints) and
``|d|^2 <= max_d^2`` (the maximizer's); the past turning rates ``uPast`` and measurements ``yPast``
are parameters, the noise is ``n = (x1, x2, x4, x5) - yPast`` over the past, and the states
``x(-L+1), ..., x(T)`` are latent variables defined by the dynamics discretized by forward Euler.
The cosine and sine of the heading make the problem nonlinear.

As in the MATLAB example, the solver is generated in C (``cmex2equilibriumLatentCS``), but it
factors the normal equations of the Newton system with LDL (``factorization="normal_equations"``) instead of the Newton
matrix with LU: TensCalc's C code, whose LU pivots are fixed when it is generated, fails at the
first iteration, and the example asks to recreate the solver with pivots chosen from the Newton
matrix it saved; pytenscalc's C code picks its LU pivots from random values, and its directions
are then too inaccurate to converge. The first
``L`` steps apply a zero turning rate while the evader moves at ``(max_d, 0)``; at each of them, a
random starting point near the evader is drawn, and the last one starts the first solve. Each solve
is then warm-started from the shifted solution, moved away from the bounds. The evader moves with
the disturbance the maximizer chose for time 0. When a solve fails, the last solution, shifted by
one sample, is used. The controls drive the continuous-time model for one sampling time
(``scipy.integrate.solve_ivp`` with ``RK23``, MATLAB's ``ode23``); the measurement is the positions
at the start of that interval plus a random noise. The script prints a summary; with ``--plot``,
it also saves the MATLAB example's figures, after the last step: the last MPC-MHE solution, the
closed loop's trajectories and inputs, and the solver's statistics (``examples/plotting.py``).

The random starting points and noises come from ``numpy`` (MATLAB's ``randn`` cannot be
reproduced). When the reference file written by ``benchmarks/mpcmhe_unicycle_tenscalc.m`` is given,
the closed loop uses its first starting point and its noises instead, the first problem is also
solved with TensCalc's past controls and measurements, and the results are compared with
TensCalc's.

Run from the repository root with::

    uv run python examples/mpcmhe_unicycle.py [--equilibrium] [mpcmhe_unicycle_tenscalc.mat] \
        [--plot [FOLDER]] [--show]

By default, the min-max solver (``tc.minmax``) solves the problem as one saddle point: the states
``x(-L+1), ..., x(T)`` are then the maximizer's variables and the dynamics its equality constraints,
which may depend on the minimizer's variables. Its Newton matrix is symmetric and factored by LDL,
without the LU or the normal equations of the equilibrium solver. With ``--equilibrium``, or with
the reference file, it is solved as in the MATLAB example, by the equilibrium solver. Both formulations
are kept: with the same weights they must reach the same point, a check of each other.

With the min-max solver, the closed loop weighs the disturbance with ``LAMBDA_D_MINMAX = 50``
instead of ``LAMBDA_D = 1``. With the forward horizon of ``T * SAMPLING_TIME = 8`` s, the evader's problem
(``u`` fixed) is concave only for ``lambda_d`` above about ``(2 * 8 / pi)^2 = 26``: below, a steady
evader velocity, decreasing to 0 at the end of the horizon (``cos(pi t / 16)``), raises the future
distance faster than the penalty on ``d``, only the speed bound ``|d| <= max_d`` keeps the evader's
problem bounded, and the solutions are stationary points but not local saddles. The equilibrium
solver, which has no second-order condition, converges there; the min-max solver cycles in 6 of the
370 solves.
"""

from __future__ import annotations

import argparse
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import plotting
import scipy.integrate
import scipy.io

import pytenscalc as tc
from pytenscalc import timeseries as ts

NX = 5  # state size
NU = 1  # control size
ND = 2  # disturbance size
NY = 4  # output size
T = 80  # forward horizon length in time steps
L = 30  # backward horizon length in time steps
N_STEPS = 400  # steps of the closed loop, as in the MATLAB example (40 s)
MU0 = 1e-1  # warm starts, and TensCalc's start (as its script)
# the min-max closed loop's first solve, from a cold start: with 0.1 or 1, the min-max solver at
# lambda_d = 50 fails from most random cold starts (the problem has several stationary points); with
# 10, it converged from all 40 tried at lambda_d 35 to 60, to the lowest cost found (the equilibrium
# formulation, at lambda_d = 1, converges from them with MU0)
MU0_COLD = 10.0
MAX_ITER = 500
SAMPLING_TIME = 0.1
SPEED = 1.0
MAX_U = 1.5
MAX_D = 0.5
LAMBDA_U = 1.0
LAMBDA_D = 1.0
LAMBDA_D_MINMAX = (
    50.0  # with the min-max solver: above (2 T Ts / pi)^2, about 26 (module docstring)
)
LAMBDA_N = 1e3
NOISE = 0.005  # standard deviation of the measurement noise
X_INIT = np.array([0.0, 0.0, 0.0, 2 + L * SAMPLING_TIME * SPEED, 2.0])


def build_solver(
    folder: str | Path | None,
    backend: str = "c",
    horizon: int = T,
    backward_horizon: int = L,
    classname: str = "tmp_mpcmhe_unicycle",
    verbose_level: int = 0,
    formulation: str = "equilibrium",
) -> type:
    """Generate the MPC-MHE solver (``cmex2equilibriumLatentCS`` in the MATLAB example, or the
    min-max solver).

    Args:
        folder (str | Path | None): where the generated code goes (``None``: the cache).
        backend (str): the backend.
        horizon (int): the forward horizon length in time steps (``T``).
        backward_horizon (int): the backward horizon length in time steps (``L``).
        classname (str): the name of the solver class.
        verbose_level (int): the solver's verbose level.
        formulation (str): ``"equilibrium"`` (a Nash equilibrium with latent states, as the
            MATLAB example) or ``"minmax"`` (the min-max solver, with the states as the
            maximizer's variables and the dynamics as its constraints).

    Returns:
        type: the solver class.
    """
    T, L = horizon, backward_horizon
    Ts = tc.variable("Ts")  # sampling time
    x0 = tc.variable("x0", NX)  # initial state x(-L)
    x1 = tc.variable("x1", NX, L + T)  # remaining states [x(-L+1) ... x(0) ... x(T)]
    u_past = tc.variable("uPast", NU, L)  # past controls [u(-L) ... u(-1)] (zero-order hold)
    u_future = tc.variable("uFuture", NU, T)  # future controls [u(0) ... u(T-1)]
    d = tc.variable("d", ND, L + T)  # past and future disturbances [d(-L) ... d(T-1)]
    y_past = tc.variable("yPast", NY, L)  # past measurements [y(-L) ... y(-1)]
    v = tc.variable("v")  # pursuer's speed

    x = tc.hstack([x0.reshape(NX, 1), x1])  # shape: (NX, L + T + 1)
    u = tc.hstack([u_past, u_future])  # shape: (NU, L + T)
    heading = x[2, :-1]  # shape: (L + T,)
    dynamics = [
        x[:, 1:] == x[:, :-1] + Ts * tc.vstack([v * tc.cos(heading), v * tc.sin(heading), u, d])
    ]

    max_u = tc.variable("max_u")  # maximum turning rate
    max_d = tc.variable("max_d")  # maximum evader's speed
    constraints1 = [u_future**2 <= max_u**2]
    constraints2 = [tc.sum(d**2, axis=0) <= max_d**2]

    lambda_u = tc.variable("lambda_u")  # weight of the control (pursuer's turning rate)
    lambda_d = tc.variable("lambda_d")  # weight of the disturbance (evader's velocity)
    lambda_n = tc.variable("lambda_n")  # weight of the measurement noise
    error_future = x[0:2, -T:] - x[3:5, -T:]  # future pursuer-evader position, shape: (2, T)
    Jerr2 = ts.integral(tc.sum(error_future**2, axis=0), Ts)  # integral of its square
    Ju2 = ts.integral(tc.sum(u_future**2, axis=0), Ts)  # integral of the future control^2
    Jd2 = ts.integral(tc.sum(d**2, axis=0), Ts)  # integral of the disturbance^2
    n = x[[0, 1, 3, 4], :L] - y_past  # past measurement noise, shape: (NY, L)
    Jn2 = ts.integral(tc.sum(n**2, axis=0), Ts)  # integral of the noise^2
    J = Jerr2 + lambda_u * Ju2 - lambda_d * Jd2 - lambda_n * Jn2

    # warm start for the next optimization: shift, and move away from the constraints
    x0_warm = x1[:, 0]
    x1_warm = x1[:, list(range(1, L + T)) + [L + T - 1]]  # repeat the last state
    u_warm = tc.hstack([u_future[:, 1:], tc.zeros(NU, 1)])  # append a zero control
    d_warm = tc.hstack([d[:, 1:], tc.zeros(ND, 1)])  # append a zero disturbance
    u_warm = tc.maximum(u_warm, -0.9 * max_u)
    u_warm = tc.minimum(u_warm, 0.9 * max_u)
    d_warm = tc.maximum(d_warm, -0.9 * max_d / np.sqrt(2))
    d_warm = tc.minimum(d_warm, 0.9 * max_d / np.sqrt(2))

    parameters = [Ts, v, u_past, y_past, max_u, max_d, lambda_u, lambda_d, lambda_n]
    outputs = {
        "J": J,
        "Jerr2": Jerr2,
        "Ju2": Ju2,
        "Jd2": Jd2,
        "Jn2": Jn2,
        "uFuture": u_future,
        "d": d,
        "n": n,
        "x": x,
        "x0Warm": x0_warm,
        "x1Warm": x1_warm,
        "uWarm": u_warm,
        "dWarm": d_warm,
    }
    if formulation == "minmax":
        # the latent states are the maximizer's variables, and the dynamics its constraints (they
        # may depend on the minimizer's variables): the Newton matrix is symmetric, factored by LDL
        return tc.minmax(
            objective=J,
            min_variables=[u_future],
            max_variables=[x0, d, x1],
            min_constraints=constraints1,
            max_constraints=constraints2 + dynamics,
            parameters=parameters,
            outputs=outputs,
            options=tc.MinmaxOptions(
                gradient_tolerance=1e-7,
                equalities_tolerance=1e-8,
                gap_tolerance=1e-5,
                scale_cost=0.0,
                mu_factor_slow=0.99,
                verbose_level=verbose_level,
            ),
            backend=backend,
            classname=classname,
            folder=folder,
        )
    if formulation != "equilibrium":
        raise ValueError(f"unknown formulation {formulation!r}")
    return tc.equilibrium(
        objective1=J,
        objective2=-J,
        variables1=[u_future],
        variables2=[x0, d],
        constraints1=constraints1,
        constraints2=constraints2,
        latent_variables=[x1],
        latent_constraints=dynamics,
        parameters=parameters,
        outputs=outputs,
        options=tc.EquilibriumOptions(
            gradient_tolerance=1e-7,
            equalities_tolerance=1e-8,
            gap_tolerance=1e-5,
            scale_cost=0.0,
            mu_factor_slow=0.99,
            # LDL of the normal equations W'W instead of LU: the C backend's LU, with pivots fixed
            # from random values, gives directions too inaccurate to converge here (TensCalc's
            # example recreates its solver with pivots chosen from the saved Newton matrix)
            factorization="normal_equations",
            verbose_level=verbose_level,
        ),
        backend=backend,
        classname=classname,
        folder=folder,
    )


def set_data(solver: object) -> None:
    """Set the parameters that do not change along the closed loop.

    Args:
        solver (object): the solver.
    """
    solver.set(
        Ts=SAMPLING_TIME,
        v=SPEED,
        max_u=MAX_U,
        max_d=MAX_D,
        lambda_u=LAMBDA_U,
        lambda_d=LAMBDA_D,
        lambda_n=LAMBDA_N,
    )


def cold_start(
    rng: np.random.Generator, xinit: np.ndarray, horizon: int = T, backward_horizon: int = L
) -> dict[str, np.ndarray]:
    """A random starting point near the evader, as in the MATLAB example.

    Args:
        rng (np.random.Generator): the random number generator.
        xinit (np.ndarray): the current state, shape (NX,).
        horizon (int): the forward horizon length in time steps (``T``).
        backward_horizon (int): the backward horizon length in time steps (``L``).

    Returns:
        dict[str, np.ndarray]: the values of ``x0``, shape (NX,), ``x1``, shape (NX, L + T),
        ``uFuture``, shape (NU, T), and ``d``, shape (ND, L + T).
    """
    T, L = horizon, backward_horizon
    center = np.array([xinit[3], xinit[4], 0.0, xinit[3], xinit[4]])  # shape: (NX,)
    return {
        "x0": center + 0.01 * rng.random(NX),  # shape: (NX,)
        "x1": center[:, None] + 0.01 * rng.random((NX, L + T)),  # shape: (NX, L + T)
        "uFuture": MAX_U / 6 * rng.standard_normal((NU, T)),  # shape: (NU, T)
        "d": MAX_D / 6 * rng.standard_normal((ND, L + T)),  # shape: (ND, L + T)
    }


def solve(
    solver: object,
    start: dict[str, np.ndarray],
    u_past: np.ndarray,
    y_past: np.ndarray,
    mu0: float = MU0,
) -> tuple[object, dict[str, np.ndarray]]:
    """One solve of the MPC-MHE problem.

    Args:
        solver (object): the solver, with :func:`set_data` done.
        start (dict[str, np.ndarray]): the starting point, as returned by :func:`cold_start`.
        u_past (np.ndarray): the past controls, shape (NU, L).
        y_past (np.ndarray): the past measurements, shape (NY, L).
        mu0 (float): the initial barrier parameter (``MU0_COLD`` for the min-max solver from a
            cold start).

    Returns:
        tuple[object, dict[str, np.ndarray]]: the solver's result and its outputs.
    """
    solver.set(uPast=u_past, yPast=y_past, **start)
    result = solver.solve(mu0=mu0, max_iter=MAX_ITER)
    outputs = solver.get_outputs()
    return result, outputs


def simulate(state: np.ndarray, control: float, disturbance: np.ndarray) -> np.ndarray:
    """The continuous-time model over one sampling time, with constant inputs (``ode23``).

    Args:
        state (np.ndarray): the initial state, shape (NX,).
        control (float): the pursuer's turning rate.
        disturbance (np.ndarray): the evader's velocity, shape (ND,).

    Returns:
        np.ndarray: the state after one sampling time, shape (NX,).
    """

    def rate(_t: float, z: np.ndarray) -> np.ndarray:
        return np.array(
            [SPEED * np.cos(z[2]), SPEED * np.sin(z[2]), control, *disturbance]
        )  # shape: (NX,)

    solution = scipy.integrate.solve_ivp(rate, (0.0, SAMPLING_TIME), state, method="RK23")
    return solution.y[:, -1]


def main(
    reference: Path | None,
    formulation: str = "minmax",
    plots: plotting.Plots | None = None,
) -> None:
    """Run the closed loop and print a summary.

    Args:
        reference (Path | None): the ``.mat`` file written by ``mpcmhe_unicycle_tenscalc.m``, to
            compare with; ``None`` for no comparison.
        formulation (str): ``"equilibrium"`` or ``"minmax"`` (:func:`build_solver`).
        plots (plotting.Plots | None): where to save the figures; ``None`` for no figures.
    """
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)  # keep the order with the solver's C output
    matlab = None
    if reference is not None:
        matlab = scipy.io.loadmat(reference, squeeze_me=True, struct_as_record=False)
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as folder:
        solver_class = build_solver(folder, formulation=formulation)
        solver = solver_class()
        set_data(solver)
        if formulation == "minmax":
            solver.set(lambda_d=LAMBDA_D_MINMAX)
        first_matlab = None
        matlab_start = None
        if matlab is not None:  # the first problem with TensCalc's starting point and data
            matlab_start = {
                "x0": matlab["x0Start1"],
                "x1": matlab["x1Start1"],
                "uFuture": np.atleast_2d(matlab["uStart1"]),
                "d": matlab["dStart1"],
            }
            u_past = np.atleast_2d(matlab["uPast1"])  # shape: (NU, L)
            y_past = matlab["yPast1"]  # shape: (NY, L)
            result, outputs = solve(solver, matlab_start, u_past, y_past)
            first_matlab = {"iterations": result.iterations, "reason": result.reason, **outputs}

        xinit = X_INIT.copy()
        history = {
            name: []
            for name in (
                *("xinit", "u", "d", "J", "Jerr2", "Ju2", "Jd2", "Jn2"),
                *("reason", "iterations", "time"),
            )
        }
        u_past = np.zeros((NU, 0))
        y_past = np.zeros((NY, 0))
        start = None
        cold = False  # whether start comes from cold_start (min-max only: see MU0_COLD)
        outputs = {"uFuture": np.zeros((NU, T)), "d": np.zeros((ND, L + T))}
        for step in range(N_STEPS):
            if y_past.shape[1] < L:  # not enough measurements: zero turning rate
                start = matlab_start if matlab_start is not None else cold_start(rng, xinit)
                cold = matlab_start is None and formulation == "minmax"
            else:
                result, new_outputs = solve(
                    solver, start, u_past, y_past, MU0_COLD if cold else MU0
                )
                cold = False
                history["reason"].append(int(result.reason))
                history["iterations"].append(result.iterations)
                history["time"].append(result.time)
                if result.success:
                    outputs = new_outputs
                else:  # re-use the last solution, shifted by one sample
                    outputs = {
                        **outputs,
                        "uFuture": outputs["uFuture"][:, 1:],
                        "d": outputs["d"][:, 1:],
                    }
                for name in ("J", "Jerr2", "Ju2", "Jd2", "Jn2"):
                    history[name].append(outputs[name])
                start = {name: outputs[f"{name}Warm"] for name in ("x0", "x1", "u", "d")}
                start["uFuture"] = start.pop("u")
            control = outputs["uFuture"][0, 0]
            if step + 1 < L:
                disturbance = np.array([MAX_D, 0.0])  # the evader starts moving right
            else:
                disturbance = outputs["d"][:, L]  # the evader actually evades
            history["xinit"].append(xinit)
            history["u"].append(control)
            history["d"].append(disturbance)
            if matlab is not None:
                noise = matlab["history"].nNoise[:, step]
            else:
                noise = NOISE * rng.standard_normal(NY)
            # the measurement is taken at the start of the interval: a delay of one sample
            y_past = np.hstack([y_past, (xinit[[0, 1, 3, 4]] + noise)[:, None]])[:, -L:]
            u_past = np.hstack([u_past, [[control]]])[:, -L:]
            xinit = simulate(xinit, control, disturbance)

    J = np.array(history["J"])
    reasons = np.array(history["reason"])
    iterations = np.array(history["iterations"])
    times = 1e3 * np.array(history["time"])
    xinit = np.array(history["xinit"])  # shape: (N_STEPS, NX)
    distance = np.linalg.norm(xinit[:, :2] - xinit[:, 3:], axis=1)  # shape: (N_STEPS,)
    print(f"{N_STEPS} steps, {len(J)} MPC-MHE solves, {np.sum(reasons != 0)} failed")
    print(f"  first solve: J = {J[0]:.8g}, {iterations[0]} Newton steps")
    print(f"  later solves: {iterations[1:].min()} to {iterations[1:].max()} Newton steps")
    print(f"  solve times (ms): median {np.median(times):.3f}, max {times.max():.3f}")
    print(
        f"  pursuer-evader distance: {distance[L]:.4f} at the first solve, min {distance.min():.4f}"
    )

    if matlab is not None:
        compare(reference, matlab, first_matlab, history)
    if plots is not None and plots.enabled:
        plot(plots, outputs, history)
        plots.finish()


def plot_data(
    plots: plotting.Plots,
    title: str,
    t: np.ndarray,
    x: np.ndarray,
    now: int,
    u: np.ndarray,
    u_start: int,
    d: np.ndarray,
) -> object:
    """One figure of the MATLAB example's ``plotData``: the pursuer's and evader's paths, with
    their positions at time ``now`` marked, over the turning rate and the evader's speed.

    Args:
        plots (plotting.Plots): where the figure is made.
        title (str): the figure's title.
        t (np.ndarray): the times of the states, shape (number of times,).
        x (np.ndarray): the states, shape (NX, number of times).
        now (int): the index of the current time in ``t``.
        u (np.ndarray): the turning rates, shape (NU, m), at the times
            ``t[u_start:u_start + m]``.
        u_start (int): the index in ``t`` of the time of the first turning rate.
        d (np.ndarray): the evader's velocities, shape (ND, n), at the times ``t[:n]``.

    Returns:
        object: the matplotlib figure.
    """
    figure = plots.figure(figsize=(6.4, 7.2))
    grid = figure.add_gridspec(3, 1)
    paths = figure.add_subplot(grid[0:2, 0])
    paths.plot(x[0], x[1], "k.-", label="pursuer")
    paths.plot(x[3], x[4], "b.-", label="evader")
    paths.plot(x[0, now], x[1, now], "r*")
    paths.plot(x[3, now], x[4, now], "r*")
    paths.set_aspect("equal", adjustable="datalim")
    paths.grid(True)
    paths.legend(loc="best")
    paths.set_title(title)

    inputs = figure.add_subplot(grid[2, 0])
    inputs.plot(t[u_start : u_start + u.shape[1]], u[0], ".-", color="C0")
    inputs.set_ylim(-1.1 * MAX_U, 1.1 * MAX_U)
    inputs.set_ylabel("u", color="C0")
    inputs.set_xlabel("t")
    inputs.grid(True)
    right = inputs.twinx()
    right.plot(t[: d.shape[1]], np.linalg.norm(d, axis=0), ".-", color="C1")
    right.set_ylim(0, 1.1 * MAX_D)
    right.set_ylabel("||d||", color="C1")
    return figure


def plot(plots: plotting.Plots, latest: dict[str, np.ndarray], history: dict[str, list]) -> None:
    """The figures of the MATLAB example, after the last step.

    Args:
        plots (plotting.Plots): where to save the figures.
        latest (dict[str, np.ndarray]): the outputs of the last successful solve, shifted by one
            sample for each failed solve after it.
        history (dict[str, list]): the closed loop's history.
    """
    t = SAMPLING_TIME * np.arange(-L, T + 1)  # times of x(-L), ..., x(T), shape: (L + T + 1,)
    u_future = latest["uFuture"]  # shape: (NU, T - failed solves since the last success)
    figure = plot_data(
        plots, "Latest MPC-MHE solution", t, latest["x"], L, u_future, L, latest["d"]
    )
    plots.save(figure, "mpcmhe_solution")

    steps = len(history["xinit"])
    t = SAMPLING_TIME * np.arange(steps)  # shape: (steps,)
    figure = plot_data(
        plots,
        "Actual control",
        t,
        np.array(history["xinit"]).T,
        steps - 1,
        np.array(history["u"])[None, :],  # shape: (NU, steps)
        0,
        np.array(history["d"]).T,  # the evader's applied velocities, shape: (ND, steps)
    )
    plots.save(figure, "closed_loop")

    t = SAMPLING_TIME * np.arange(steps - len(history["J"]), steps)  # times of the solves
    figure, (top, bottom) = plots.subplots(2, 1, sharex=True)
    for name in ("J", "Jerr2", "Ju2", "Jd2", "Jn2"):
        top.plot(t, history[name], ".-", label=name)
    top.legend()
    top.grid(True)
    top.set_title("Solver statistics")
    bottom.plot(t, history["iterations"], ".-", color="C0")
    bottom.set_ylabel("# solver iter", color="C0")
    bottom.grid(True)
    bottom.set_xlabel("t")
    right = bottom.twinx()
    right.plot(t, 1e3 * np.array(history["time"]), ".-", color="C1")
    right.set_ylabel("solver time [ms]", color="C1")
    plots.save(figure, "solver_statistics")


def compare(
    reference: Path,
    matlab: dict[str, object],
    first: dict[str, object],
    history: dict[str, list],
) -> None:
    """Compare with TensCalc's results (``benchmarks/mpcmhe_unicycle_tenscalc.m``).

    TensCalc's iteration counts include the final evaluation (``bench_tenscalc.m`` subtracts 1).

    Args:
        reference (Path): the ``.mat`` file written by ``mpcmhe_unicycle_tenscalc.m``.
        matlab (dict[str, object]): its contents.
        first (dict[str, object]): the outputs, exit reason and Newton steps of the first problem,
            solved from TensCalc's starting point with its past controls and measurements.
        history (dict[str, list]): the closed loop's history.
    """
    matlab_history = matlab["history"]
    print(f"comparison with TensCalc ({reference})")
    print(
        f"  first solve (TensCalc's data): {tc.ExitReason(first['reason']).name}, "
        f"J = {first['J']:.10g} (TensCalc {matlab['J1']:.10g}), "
        f"{first['iterations']} Newton steps (TensCalc {int(matlab['iter1']) - 1}), "
        f"max |uFuture - TensCalc| = {np.max(np.abs(first['uFuture'] - matlab['uFuture1'])):.2e}, "
        f"max |d - TensCalc| = {np.max(np.abs(first['d'] - matlab['d1'])):.2e}, "
        f"max |x - TensCalc| = {np.max(np.abs(first['x'] - matlab['x1'])):.2e}"
    )
    steps = min(len(history["xinit"]), int(matlab["nSteps"]))
    backward = int(matlab["L"])
    J = np.array(history["J"][: steps - backward])
    matlab_J = np.atleast_1d(matlab_history.J)[backward:steps]
    reasons = np.array(history["reason"][: steps - backward])
    matlab_status = np.atleast_1d(matlab_history.status)[backward:steps]
    iterations = np.array(history["iterations"][: steps - backward])
    matlab_iterations = np.atleast_1d(matlab_history.iter)[backward:steps].astype(int) - 1
    xinit = np.array(history["xinit"][:steps])  # shape: (steps, NX)
    matlab_xinit = matlab_history.xinit[:, :steps].T  # shape: (steps, NX)
    u = np.array(history["u"][:steps])
    matlab_u = np.atleast_1d(matlab_history.u)[:steps]
    differences = np.abs(J - matlab_J) / np.maximum(np.abs(matlab_J), 1e-3)
    print(
        f"  {steps} steps: failed solves {np.sum(reasons != 0)} "
        f"(TensCalc {np.sum(matlab_status != 0)})"
    )
    print(
        f"  relative |J - J_TensCalc| <= 1e-5 in {np.sum(differences <= 1e-5)} of "
        f"{len(J)} solves, max {differences.max():.2e}"
    )
    print(f"  max |u(1) - u(1)_TensCalc| = {np.max(np.abs(u - matlab_u)):.2e}")
    gaps = np.max(np.abs(xinit - matlab_xinit), axis=1)  # shape: (steps,)
    print(
        f"  max |xinit - xinit_TensCalc| = {gaps.max():.2e} "
        f"(first above 1e-3 at step {np.argmax(gaps > 1e-3) + 1 if np.any(gaps > 1e-3) else '-'})"
    )
    print(
        f"  Newton steps equal in {np.sum(iterations == matlab_iterations)} of {len(J)} solves; "
        f"total {iterations.sum()} (TensCalc {matlab_iterations.sum()})"
    )
    matlab_times = 1e3 * np.atleast_1d(matlab_history.time)[backward:steps]
    print(f"  TensCalc's solve times (ms): median {np.median(matlab_times):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MPC-MHE for a unicycle pursuing an evader.")
    parser.add_argument(
        "reference",
        nargs="?",
        type=Path,
        help="the .mat file written by benchmarks/mpcmhe_unicycle_tenscalc.m, to compare with",
    )
    parser.add_argument(
        "--equilibrium",
        action="store_true",
        help="solve with the equilibrium solver, as the original example, instead of the min-max "
        "solver (implied by the .mat file)",
    )
    plotting.add_arguments(parser)
    arguments = parser.parse_args()
    main(
        arguments.reference,
        "equilibrium" if arguments.equilibrium or arguments.reference else "minmax",
        plotting.Plots("mpcmhe_unicycle", arguments.plot, arguments.show),
    )
