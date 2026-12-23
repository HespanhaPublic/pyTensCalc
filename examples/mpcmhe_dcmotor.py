"""Port of TensCalc's example ``examples/mpcmhe/mpcmhe_dcmotor.m``: MPC-MHE output feedback for a
brushed DC motor that tracks a square-wave reference angle.

The motor, a simplified second-order continuous-time model::

    dot x1 = x2,  dot x2 = p x2 + k (u + d),  y = x1 + n

where ``x1`` is the shaft angle, ``x2`` its angular velocity, ``u`` the input voltage, ``d`` an
unmeasured input disturbance, ``y`` the measured angle, ``n`` the measurement noise, ``p`` a pole
(besides the one at the origin) and ``k`` a gain. Only ``y`` is measured: the controller estimates
the state over a backward horizon of ``L`` samples (moving-horizon estimation) while it plans the
control over a forward horizon of ``T`` samples (MPC), as one saddle-point problem::

    min_uFuture max_{x(-L), d}  int_0^T (x1 - ref)^2 dt + lambda_u int_0^T uFuture^2 dt
                                - lambda_d int_{-L}^T d^2 dt - lambda_n int_{-L}^0 n^2 dt

(trapezoidal rule), subject to ``|uFuture| <= max_u`` (the minimizer's constraints) and
``|d| <= max_d`` (the maximizer's); the past controls ``uPast`` and measurements ``yPast`` are
parameters, the noise is ``n = x1 - yPast`` over the past, and the states ``x(-L+1), ..., x(T)``
are latent variables defined by the dynamics discretized by forward Euler.

As in the MATLAB example (``cmex2equilibriumLatentCS``), the solver is generated in C, cold-started
from small random values, then warm-started at each step from the shifted solution, moved away from
the bounds. The first ``L`` steps apply a zero control and only collect measurements. The applied
control, plus a random disturbance, drives the continuous-time model for one sampling time
(``scipy.integrate.solve_ivp`` with ``RK23``, MATLAB's ``ode23``); the measurement is the angle at
the start of that interval plus a random noise. The script prints a summary; with ``--plot``, it
also saves the MATLAB example's figures (the last MPC-MHE solution, the closed loop with the state
estimates and the measurements, the solver's statistics) as PNG files, in ``plots/mpcmhe_dcmotor``
or the folder given, and shows them with ``--show`` as well (matplotlib, the dependency group
``examples``).

The cold start uses the same uniform random numbers as MATLAB (``RandomState(5489)`` is MATLAB's
``mt19937ar`` stream with seed 0, read column by column), but not the same normal ones (MATLAB's
``randn`` uses another transform). When the reference file written by
``benchmarks/mpcmhe_dcmotor_tenscalc.m`` is given, the closed loop uses its disturbances and
noises, the first problem is also solved with TensCalc's past controls and measurements, and the
results are compared with TensCalc's.

Run from the repository root with::

    uv run python examples/mpcmhe_dcmotor.py [--equilibrium] [mpcmhe_dcmotor_tenscalc.mat] \
        [--plot [FOLDER]] [--show]

By default, the saddle point is solved by the min-max solver (``tc.minmax``): the states
``x(-L+1), ..., x(T)`` are then the maximizer's variables and the dynamics its equality constraints,
which may depend on the minimizer's variables. Its Newton matrix is symmetric and factored by LDL,
without the LU or the normal equations of the equilibrium solver. With ``--equilibrium``, or with
the reference file, it is solved as in the MATLAB example, by the equilibrium solver. Both formulations
are kept: they must reach the same saddle point, a check of each other.
"""

from __future__ import annotations

import argparse
import io
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import plotting
import scipy.integrate
import scipy.io
from mpc_unicycle import matlab_rand

import pytenscalc as tc
from pytenscalc import timeseries as ts

NX = 2  # state size
NU = 1  # control size
ND = 1  # disturbance size
NY = 1  # output size
T = 60  # forward horizon length in time steps
L = 40  # backward horizon length in time steps
N_STEPS = 500  # steps of the closed loop, as in the MATLAB example
MU0 = 1e-3
MAX_ITER = 100
SAMPLING_TIME = 0.05
POLE = -2.0
GAIN = 1.0
MAX_U = np.array([5.0])
MAX_D = np.array([10.0])
LAMBDA_U = 1 / 50
LAMBDA_D = 50.0
LAMBDA_N = 5.0
X_INIT = np.array([0.2, 0.2])
COSTS = ("J", "Jerr2", "Ju2", "Jd2", "Jn2")  # the cost and its terms, plotted


def reference_angle(t: np.ndarray) -> np.ndarray:
    """The reference angle, a square wave.

    Args:
        t (np.ndarray): the times.

    Returns:
        np.ndarray: the reference, shape: same as t.shape.
    """
    return np.sign(np.sin(0.5 * t))


def build_solver(
    folder: str | Path | None,
    backend: str = "c",
    horizon: int = T,
    backward_horizon: int = L,
    classname: str = "tmp_mpcmhe_dcmotor",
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
    p = tc.variable("p")  # pole
    k = tc.variable("k")  # gain

    # forward Euler for dot x = A x + B (u + d), A = [0, 1; 0, p], B = [0; k]
    x = tc.hstack([x0.reshape(NX, 1), x1])  # shape: (NX, L + T + 1)
    u = tc.hstack([u_past, u_future])  # shape: (NU, L + T)
    dynamics = [
        x[:, 1:] == x[:, :-1] + Ts * tc.vstack([x[1, :-1], p * x[1, :-1] + k * (u + d)[0, :]])
    ]

    max_u = tc.variable("max_u", NU)  # maximum control
    max_d = tc.variable("max_d", ND)  # maximum disturbance
    constraints1 = [
        u_future >= tc.repmat(-max_u, [1, T]),
        u_future <= tc.repmat(max_u, [1, T]),
    ]
    constraints2 = [
        d >= tc.repmat(-max_d, [1, L + T]),
        d <= tc.repmat(max_d, [1, L + T]),
    ]

    ref = tc.variable("ref", T)  # reference angle
    lambda_u = tc.variable("lambda_u")  # weight of the control
    lambda_d = tc.variable("lambda_d")  # weight of the disturbance
    lambda_n = tc.variable("lambda_n")  # weight of the measurement noise
    error_future = x[0, -T:] - ref  # future angle error, shape: (T,)
    Jerr2 = ts.integral(error_future**2, Ts)  # integral of the future angle error^2
    Ju2 = ts.integral(tc.sum(u_future**2, axis=0), Ts)  # integral of the future control^2
    Jd2 = ts.integral(tc.sum(d**2, axis=0), Ts)  # integral of the disturbance^2
    n = x[0:1, :L] - y_past  # past measurement noise, shape: (NY, L)
    Jn2 = ts.integral(tc.sum(n**2, axis=0), Ts)  # integral of the noise^2
    J = Jerr2 + lambda_u * Ju2 - lambda_d * Jd2 - lambda_n * Jn2

    # warm start for the next optimization: shift, and move away from the constraints
    x0_warm = x1[:, 0]
    x1_warm = x1[:, list(range(1, L + T)) + [L + T - 1]]  # repeat the last state
    u_warm = tc.hstack([u_future[:, 1:], tc.zeros(NU, 1)])  # append a zero control
    d_warm = tc.hstack([d[:, 1:], tc.zeros(ND, 1)])  # append a zero disturbance
    u_warm = tc.maximum(u_warm, tc.repmat(-0.95 * max_u, [1, T]))
    u_warm = tc.minimum(u_warm, tc.repmat(0.95 * max_u, [1, T]))
    # the MATLAB example clips d_warm with repmat(..., [1, T]), of the wrong size (an error of TensCalc)
    d_warm = tc.maximum(d_warm, tc.repmat(-0.95 * max_d, [1, L + T]))
    d_warm = tc.minimum(d_warm, tc.repmat(0.95 * max_d, [1, L + T]))

    parameters = [Ts, p, k, u_past, y_past, ref, max_u, max_d, lambda_u, lambda_d, lambda_n]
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
        "xEst": x1[:, L - 1],  # estimate of the state at time 0
        "ref": ref,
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
                scale_cost=0.0,
                scale_inequalities=False,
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
            scale_cost=0.0,
            scale_inequalities=False,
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
        p=POLE,
        k=GAIN,
        max_u=MAX_U,
        max_d=MAX_D,
        lambda_u=LAMBDA_U,
        lambda_d=LAMBDA_D,
        lambda_n=LAMBDA_N,
    )


def cold_start(
    stream: np.random.RandomState, horizon: int = T, backward_horizon: int = L
) -> dict[str, np.ndarray]:
    """Small random initial values, as in the MATLAB example.

    Args:
        stream (np.random.RandomState): the stream, ``RandomState(5489)`` for MATLAB's numbers.
        horizon (int): the forward horizon length in time steps (``T``).
        backward_horizon (int): the backward horizon length in time steps (``L``).

    Returns:
        dict[str, np.ndarray]: the values of ``x0``, shape (NX,), ``x1``, shape (NX, L + T),
        ``uFuture``, shape (NU, T), and ``d``, shape (ND, L + T).
    """
    T, L = horizon, backward_horizon
    return {
        "x0": 0.01 * matlab_rand(stream, NX, 1)[:, 0],  # shape: (NX,)
        "x1": 0.01 * matlab_rand(stream, NX, T + L),  # shape: (NX, L + T)
        "uFuture": 0.01 * matlab_rand(stream, NU, T),  # shape: (NU, T)
        "d": 0.01 * matlab_rand(stream, ND, T + L),  # shape: (ND, L + T)
    }


def solve(
    solver: object,
    start: dict[str, np.ndarray],
    u_past: np.ndarray,
    y_past: np.ndarray,
    t: float,
    horizon: int = T,
) -> tuple[object, dict[str, np.ndarray]]:
    """One solve of the MPC-MHE problem.

    Args:
        solver (object): the solver, with :func:`set_data` done.
        start (dict[str, np.ndarray]): the starting point, as returned by :func:`cold_start`.
        u_past (np.ndarray): the past controls, shape (NU, L).
        y_past (np.ndarray): the past measurements, shape (NY, L).
        t (float): the current time.
        horizon (int): the forward horizon length in time steps (``T``).

    Returns:
        tuple[object, dict[str, np.ndarray]]: the solver's result and its outputs.
    """
    solver.set(
        ref=reference_angle(t + SAMPLING_TIME * np.arange(horizon)),
        uPast=u_past,
        yPast=y_past,
        **start,
    )
    result = solver.solve(mu0=MU0, max_iter=MAX_ITER)
    outputs = solver.get_outputs()
    return result, outputs


def simulate(state: np.ndarray, control: float) -> np.ndarray:
    """The continuous-time model over one sampling time, with a constant input (``ode23``).

    Args:
        state (np.ndarray): the initial state, shape (NX,).
        control (float): the input voltage plus the disturbance.

    Returns:
        np.ndarray: the state after one sampling time, shape (NX,).
    """

    def rate(_t: float, z: np.ndarray) -> np.ndarray:
        return np.array([z[1], POLE * z[1] + GAIN * control])  # shape: (NX,)

    solution = scipy.integrate.solve_ivp(rate, (0.0, SAMPLING_TIME), state, method="RK23")
    return solution.y[:, -1]


def main(
    reference: Path | None,
    formulation: str = "minmax",
    plots: plotting.Plots | None = None,
) -> None:
    """Run the closed loop, print a summary, compare with TensCalc's results and plot.

    Args:
        reference (Path | None): the ``.mat`` file written by ``mpcmhe_dcmotor_tenscalc.m``, or
            ``None`` for no comparison.
        formulation (str): ``"equilibrium"`` or ``"minmax"`` (:func:`build_solver`).
        plots (plotting.Plots | None): the figures to save, or ``None`` for no plots.
    """
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)  # keep the order with the solver's C output
    matlab = None
    if reference is not None:
        matlab = scipy.io.loadmat(reference, squeeze_me=True, struct_as_record=False)
    stream = np.random.RandomState(5489)  # MATLAB's RandStream('mt19937ar','Seed',0)
    with tempfile.TemporaryDirectory() as folder:
        solver_class = build_solver(folder, formulation=formulation)
        solver = solver_class()
        set_data(solver)
        start = cold_start(stream)
        first_matlab = None
        if matlab is not None:  # the first problem with TensCalc's data
            u_past = np.atleast_2d(matlab["uPast1"])  # shape: (NU, L)
            y_past = np.atleast_2d(matlab["yPast1"])  # shape: (NY, L)
            result, outputs = solve(solver, start, u_past, y_past, L * SAMPLING_TIME)
            first_matlab = {"iterations": result.iterations, **outputs}

        xinit = X_INIT.copy()
        history = {
            name: []
            for name in ("xinit", "u", "J", "reason", "iterations", "time", "xEst", "y_past1")
        }
        # every step, NaN before the first solve, for the plots
        trace = {name: [] for name in ("t", "ref", "y", "xEst", *COSTS, "iterations", "time")}
        last: dict[str, np.ndarray] = {}
        u_past = np.zeros((NU, 0))
        y_past = np.zeros((NY, 0))
        t = 0.0
        for step in range(N_STEPS):
            if y_past.shape[1] < L:  # not enough measurements: apply a zero control
                control = 0.0
                for name in ("xEst", *COSTS, "iterations", "time"):
                    trace[name].append(np.full(NX, np.nan) if name == "xEst" else np.nan)
            else:
                result, outputs = solve(solver, start, u_past, y_past, t)
                if not history["y_past1"]:
                    history["y_past1"].append(y_past)
                history["J"].append(outputs["J"])
                history["reason"].append(int(result.reason))
                history["iterations"].append(result.iterations)
                history["time"].append(result.time)
                history["xEst"].append(outputs["xEst"])
                last = outputs
                trace["xEst"].append(outputs["xEst"])
                for name in COSTS:
                    trace[name].append(outputs[name])
                trace["iterations"].append(result.iterations)
                trace["time"].append(result.time)
                if not result.success:
                    raise RuntimeError(
                        f"step {step + 1}: the optimization failed ({result.message})"
                    )
                control = outputs["uFuture"][0, 0]
                start = {name: outputs[f"{name}Warm"] for name in ("x0", "x1", "u", "d")}
                start["uFuture"] = start.pop("u")
            history["xinit"].append(xinit)
            history["u"].append(control)
            trace["t"].append(t)
            trace["ref"].append(reference_angle(t))
            if matlab is not None:
                disturbance = np.atleast_1d(matlab["history"].dNoise)[step]
                noise = np.atleast_1d(matlab["history"].nNoise)[step]
            else:
                disturbance = 0.1 * stream.standard_normal()
                noise = 0.2 * stream.standard_normal()
            # the measurement is taken at the start of the interval: a delay of one sample
            y_past = np.hstack([y_past, [[xinit[0] + noise]]])[:, -L:]
            trace["y"].append(y_past[0, -1])
            u_past = np.hstack([u_past, [[control]]])[:, -L:]
            xinit = simulate(xinit, control + disturbance)
            t += SAMPLING_TIME

    J = np.array(history["J"])
    iterations = np.array(history["iterations"])
    times = 1e3 * np.array(history["time"])
    xinit = np.array(history["xinit"])  # shape: (N_STEPS, NX)
    estimates = np.array(history["xEst"])  # shape: (N_STEPS - L, NX)
    print(f"{N_STEPS} steps, {len(J)} MPC-MHE solves, all successful")
    print(f"  first solve: J = {J[0]:.8g}, {iterations[0]} Newton steps")
    print(f"  later solves: {iterations[1:].min()} to {iterations[1:].max()} Newton steps")
    print(f"  solve times (ms): median {np.median(times):.3f}, max {times.max():.3f}")
    print(f"  J at the last step = {J[-1]:.6g}")
    print(f"  angle range = [{xinit[:, 0].min():.4f}, {xinit[:, 0].max():.4f}]")
    print(
        "  max |state estimate - state| over the last half: "
        f"{np.max(np.abs(estimates[-N_STEPS // 2 :] - xinit[-N_STEPS // 2 :]), axis=0)}"
    )

    if matlab is not None:
        compare(reference, matlab, first_matlab, history)
    if plots is not None and plots.enabled:
        plot_results(plots, last, history, trace)
        plots.finish()


def plot_last_solution(plots: plotting.Plots, last: dict[str, np.ndarray]) -> None:
    """The last MPC-MHE solution (``plotData(out, Ts)`` in the MATLAB example): the states over
    the backward and forward horizons, the reference and the planned controls.

    The MATLAB example labels its curves ``true`` and ``measured``, and plots the controls from
    the start of the backward horizon; here they are the solver's states and the reference, and the
    controls start at time 0, where they apply.

    Args:
        plots (plotting.Plots): where the figure goes.
        last (dict[str, np.ndarray]): the outputs of the last solve.
    """
    horizon = last["ref"].shape[0]
    x = last["x"]  # shape: (NX, L + T + 1)
    t = SAMPLING_TIME * np.arange(horizon - x.shape[1] + 1, horizon + 1)  # from -L to T
    figure, axes = plots.subplots(3, 1, sharex=True, figsize=(7, 7))
    figure.suptitle("Latest MPC-MHE solution (time 0 = now)")
    axes[0].plot(t, x[0], "b.-", label="solver's states")
    axes[0].plot(t[-horizon:], last["ref"], "-", color="C1", label="reference")
    axes[0].legend(loc="best")
    axes[0].set_ylabel(r"$\theta$")
    axes[1].plot(t, x[1], "b.-")
    axes[1].set_ylabel(r"$\omega$")
    axes[2].plot(t[-horizon - 1 : -1], last["uFuture"][0], ".-")
    axes[2].set_ylabel("u")
    axes[2].set_xlabel("t [s]")
    for axis in axes:
        axis.grid(True)
    plots.save(figure, "latest_mpcmhe_solution")


def plot_results(
    plots: plotting.Plots,
    last: dict[str, np.ndarray],
    history: dict[str, list],
    trace: dict[str, list],
) -> None:
    """The MATLAB example's figures: the last MPC-MHE solution, the closed loop (``Actual
    control``) and the solver's statistics.

    Args:
        plots (plotting.Plots): where the figures go.
        last (dict[str, np.ndarray]): the outputs of the last solve.
        history (dict[str, list]): the closed loop's history.
        trace (dict[str, list]): the values of every step, NaN before the first solve.
    """
    plot_last_solution(plots, last)

    t = np.array(trace["t"])  # shape: (steps,)
    xinit = np.array(history["xinit"]).T  # shape: (NX, steps)
    estimates = np.array(trace["xEst"]).T  # shape: (NX, steps)
    figure, axes = plots.subplots(3, 1, sharex=True, figsize=(7, 7))
    figure.suptitle("Actual control")
    axes[0].plot(t, xinit[0], "b.-", label="true")
    axes[0].plot(t, trace["ref"], "-", color="C1", label="reference")
    axes[0].plot(t, estimates[0], "g.", label="estimated")
    axes[0].plot(t, trace["y"], "r.", label="measured")
    axes[0].legend(loc="best")
    axes[0].set_ylabel(r"$\theta$")
    axes[1].plot(t, xinit[1], "b.-", label="true")
    axes[1].plot(t, estimates[1], "g.", label="estimated")
    axes[1].legend(loc="best")
    axes[1].set_ylabel(r"$\omega$")
    axes[2].plot(t, history["u"], ".-")
    axes[2].set_ylabel("u")
    axes[2].set_xlabel("t [s]")
    for axis in axes:
        axis.grid(True)
    plots.save(figure, "closed_loop")

    figure, axes = plots.subplots(2, 1, sharex=True, figsize=(7, 6))
    figure.suptitle("Solver statistics")
    for name in COSTS:
        axes[0].plot(t, trace[name], ".-", label=name)
    axes[0].legend(loc="best")
    axes[0].grid(True)
    plot_solver_effort(axes[1], t, trace["iterations"], trace["time"])
    plots.save(figure, "solver_statistics")


def plot_solver_effort(axis: Any, t: np.ndarray, iterations: list, times: list) -> None:
    """The Newton steps (left axis) and the solve times (right axis) of each solve.

    Args:
        axis (Any): the matplotlib axes.
        t (np.ndarray): the times of the solves, shape (steps,).
        iterations (list): the Newton steps of each solve.
        times (list): the solve times in seconds.
    """
    left = axis.plot(t, iterations, ".-", color="C0")
    axis.set_ylabel("# solver iter", color="C0")
    axis.grid(True)
    right_axis = axis.twinx()
    right = right_axis.plot(t, 1e3 * np.array(times, dtype=float), ".-", color="C1")
    right_axis.set_ylabel("solver time [ms]", color="C1")
    axis.set_xlabel("t [s]")
    axis.legend(left + right, ["Newton steps", "solve time"], loc="best")


def compare(
    reference: Path,
    matlab: dict[str, object],
    first: dict[str, object],
    history: dict[str, list],
) -> None:
    """Compare with TensCalc's results (``benchmarks/mpcmhe_dcmotor_tenscalc.m``).

    TensCalc's iteration counts include the final evaluation (``bench_tenscalc.m`` subtracts 1).
    The closed loops drift apart slowly, since ``solve_ivp`` and ``ode23`` choose different steps.

    Args:
        reference (Path): the ``.mat`` file written by ``mpcmhe_dcmotor_tenscalc.m``.
        matlab (dict[str, object]): its contents.
        first (dict[str, object]): the outputs and Newton steps of the first problem, solved with
            TensCalc's past controls and measurements.
        history (dict[str, list]): the closed loop's history.
    """
    matlab_history = matlab["history"]
    print(f"comparison with TensCalc ({reference})")
    print(
        f"  first solve (TensCalc's data): J = {first['J']:.10g} (TensCalc {matlab['J1']:.10g}), "
        f"{first['iterations']} Newton steps (TensCalc {int(matlab['iter1']) - 1}), "
        f"max |uFuture - TensCalc| = {np.max(np.abs(first['uFuture'] - matlab['uFuture1'])):.2e}, "
        f"max |d - TensCalc| = {np.max(np.abs(first['d'] - matlab['d1'])):.2e}, "
        f"max |x - TensCalc| = {np.max(np.abs(first['x'] - matlab['x1'])):.2e}"
    )
    print(
        "  max |yPast - TensCalc| at the first solve = "
        f"{np.max(np.abs(history['y_past1'][0] - matlab['yPast1'])):.2e}"
    )
    steps = min(len(history["xinit"]), int(matlab["nSteps"]))
    solves = steps - int(matlab["L"])
    J = np.array(history["J"][:solves])
    matlab_J = np.atleast_1d(matlab_history.J)[int(matlab["L"]) : steps]
    u = np.array(history["u"][:steps])
    matlab_u = np.atleast_1d(matlab_history.u)[:steps]
    xinit = np.array(history["xinit"][:steps])  # shape: (steps, NX)
    matlab_xinit = np.atleast_2d(matlab_history.xinit)[:, :steps].T  # shape: (steps, NX)
    iterations = np.array(history["iterations"][:solves])
    matlab_iterations = np.atleast_1d(matlab_history.iter)[int(matlab["L"]) : steps].astype(int) - 1
    print(
        f"  {steps} steps: max relative |J - J_TensCalc| = "
        f"{np.max(np.abs(J - matlab_J) / np.abs(matlab_J)):.2e}"
    )
    print(f"  max |u(1) - u(1)_TensCalc| = {np.max(np.abs(u - matlab_u)):.2e}")
    print(f"  max |xinit - xinit_TensCalc| = {np.max(np.abs(xinit - matlab_xinit)):.2e}")
    print(
        f"  Newton steps equal in {np.sum(iterations == matlab_iterations)} of {solves} solves; "
        f"total {iterations.sum()} (TensCalc {matlab_iterations.sum()})"
    )
    matlab_times = 1e3 * np.atleast_1d(matlab_history.time)[int(matlab["L"]) : steps]
    print(f"  TensCalc's solve times (ms): median {np.median(matlab_times):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "reference",
        nargs="?",
        type=Path,
        help="the .mat file written by benchmarks/mpcmhe_dcmotor_tenscalc.m, to compare with",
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
        plotting.Plots("mpcmhe_dcmotor", arguments.plot, arguments.show),
    )
