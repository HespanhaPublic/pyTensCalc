"""Port of TensCalc's example ``examples/mpcmhe/mpc_dcmotor.m``: MPC state feedback for a brushed
DC motor that tracks a square-wave reference angle.

The motor, a simplified second-order continuous-time model::

    dot x1 = x2,  dot x2 = p x2 + k u

where ``x1`` is the shaft angle, ``x2`` its angular velocity, ``u`` the input voltage, ``p`` a pole
(besides the one at the origin) and ``k`` a gain. At each step the MPC minimizes, over a horizon of
``T`` samples, ``J = int (x1 - ref)^2 dt + lambda_u int u^2 dt`` (trapezoidal rule), subject to
the dynamics discretized by forward Euler (as equality constraints) and to bounds on the future
states and on the controls. A linear-quadratic problem: the Newton matrix is block banded, the
structure of MPC problems.

As in the MATLAB example, the solver is generated in C (``cmex2optimizeCS``), cold-started close to
the initial state, then warm-started at each step from the shifted solution, moved away from the
bounds; the applied control drives the continuous-time model for one sampling time
(``scipy.integrate.solve_ivp`` with ``RK23``, MATLAB's ``ode23``). The script prints a summary;
with ``--plot``, it also saves the MATLAB example's figures (the last MPC solution, the closed
loop, the solver's statistics) as PNG files, in ``plots/mpc_dcmotor`` or the folder given, and
shows them with ``--show`` as well (matplotlib, the dependency group ``examples``).

The cold start uses the same random numbers as MATLAB (``RandomState(5489)`` is MATLAB's
``mt19937ar`` stream with seed 0, read column by column). When the reference file written by
``benchmarks/mpc_dcmotor_tenscalc.m`` is given, the results are compared with TensCalc's.

Run from the repository root with::

    uv run python examples/mpc_dcmotor.py [mpc_dcmotor_tenscalc.mat] [--plot [FOLDER]] [--show]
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

T = 30  # horizon length in time steps
NX = 2  # state size
NU = 1  # control size
N_STEPS = 150  # MPC steps, as in the MATLAB example
MU0 = 1e-3
MAX_ITER = 100
SAMPLING_TIME = 0.1
POLE = -2.0
GAIN = 1.0
MIN_X = np.array([-0.4, -0.3])
MAX_X = np.array([0.4, 0.3])
MIN_U = np.array([-1.0])
MAX_U = np.array([1.0])
LAMBDA_U = 1 / 50
X_INIT = np.array([0.2, 0.2])


def reference_angle(t: np.ndarray) -> np.ndarray:
    """The reference angle, a square wave.

    Args:
        t (np.ndarray): the times.

    Returns:
        np.ndarray: the reference, shape: same as t.shape.
    """
    return -0.35 * np.sign(np.sin(0.5 * t))


def build_solver(
    folder: str | Path,
    backend: str = "c",
    horizon: int = T,
    classname: str = "tmp_mpc_dcmotor",
    verbose_level: int = 0,
    regularization: str = "inertia_refinement",
) -> type:
    """Generate the MPC solver (``cmex2optimizeCS`` in the MATLAB example).

    Args:
        folder (str | Path): where the generated code goes.
        backend (str): the backend.
        horizon (int): the horizon length in time steps (``T``).
        classname (str): the name of the solver class.
        verbose_level (int): the solver's verbose level.
        regularization (str): how the multiples of the identity are adjusted (the MATLAB example's:
            ``"curvature"``).

    Returns:
        type: the solver class.
    """
    T = horizon
    Ts = tc.variable("Ts", nonneg=True)  # sampling time
    x = tc.variable("x", NX, T)  # state: [x(1) x(2) ... x(T)]
    u = tc.variable("u", NU, T - 1)  # control: [u(1) ... u(T-1)] (zero-order hold)
    xinit = tc.variable("xinit", NX)  # initial state x(1)
    p = tc.variable("p")  # pole
    k = tc.variable("k")  # gain

    # forward Euler for dot x = A x + B u, A = [0, 1; 0, p], B = [0; k]
    dynamics = [
        x[:, 1:] == x[:, :-1] + Ts * tc.vstack([x[1, :-1], p * x[1, :-1] + k * u[0, :]]),
        x[:, 0] == xinit,
    ]

    min_x = tc.variable("min_x", NX)  # minimum state
    max_x = tc.variable("max_x", NX)  # maximum state
    min_u = tc.variable("min_u", NU)  # minimum input
    max_u = tc.variable("max_u", NU)  # maximum input
    constraints = [
        x[:, 1:] >= tc.repmat(min_x, [1, T - 1]),  # constraints only on future states
        x[:, 1:] <= tc.repmat(max_x, [1, T - 1]),
        u >= tc.repmat(min_u, [1, T - 1]),  # constraints on all controls
        u <= tc.repmat(max_u, [1, T - 1]),
    ]

    ref = tc.variable("ref", T)  # reference angle
    lambda_u = tc.variable("lambda_u", nonneg=True)  # weight of the input
    Jx2 = ts.integral((x[0, :] - ref) ** 2, Ts)  # integral of the angle error^2
    Ju2 = ts.integral(tc.sum(u**2, axis=0), Ts)  # integral of the control^2
    J = Jx2 + lambda_u * Ju2

    # warm start for the next optimization: shift, and move away from the constraints
    u_warm = tc.hstack([u[:, 1:], tc.zeros(NU, 1)])  # append a zero control
    x_warm = x[:, list(range(1, T)) + [T - 1]]  # repeat the last state
    x_warm = tc.maximum(x_warm, tc.repmat(min_x + 0.05 * (max_x - min_x), [1, T]))
    x_warm = tc.minimum(x_warm, tc.repmat(max_x - 0.05 * (max_x - min_x), [1, T]))
    u_warm = tc.maximum(u_warm, tc.repmat(min_u + 0.05 * (max_u - min_u), [1, T - 1]))
    u_warm = tc.minimum(u_warm, tc.repmat(max_u - 0.05 * (max_u - min_u), [1, T - 1]))

    return tc.optimize(
        objective=J,
        variables=[u, x],
        constraints=dynamics + constraints,
        parameters=[Ts, p, k, xinit, ref, min_x, max_x, min_u, max_u, lambda_u],
        outputs={
            "J": J,
            "Jx2": Jx2,
            "Ju2": Ju2,
            "u": u,
            "x": x,
            "ref": ref,
            "xWarm": x_warm,
            "uWarm": u_warm,
        },
        options=tc.OptimizeOptions(
            regularization=regularization,
            scale_inequalities=True,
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
        min_x=MIN_X,
        max_x=MAX_X,
        min_u=MIN_U,
        max_u=MAX_U,
        lambda_u=LAMBDA_U,
    )


def cold_start(horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Random initial values close to the initial condition, as in the MATLAB example.

    Args:
        horizon (int): the horizon length in time steps (``T``).

    Returns:
        tuple[np.ndarray, np.ndarray]: the states, shape (NX, horizon), and the controls, shape
        (NU, horizon - 1).
    """
    stream = np.random.RandomState(5489)  # MATLAB's RandStream('mt19937ar','Seed',0)
    x_warm = X_INIT[:, None] + 0.01 * matlab_rand(stream, NX, horizon)  # shape: (NX, horizon)
    u_warm = 0.01 * matlab_rand(stream, NU, horizon - 1)  # shape: (NU, horizon - 1)
    return x_warm, u_warm


def simulate(state: np.ndarray, control: float) -> np.ndarray:
    """The continuous-time model over one sampling time, with a constant control (``ode23``).

    Args:
        state (np.ndarray): the initial state, shape (NX,).
        control (float): the input voltage.

    Returns:
        np.ndarray: the state after one sampling time, shape (NX,).
    """

    def rate(_t: float, z: np.ndarray) -> np.ndarray:
        return np.array([z[1], POLE * z[1] + GAIN * control])  # shape: (NX,)

    solution = scipy.integrate.solve_ivp(rate, (0.0, SAMPLING_TIME), state, method="RK23")
    return solution.y[:, -1]


def main(reference: Path | None, plots: plotting.Plots | None = None) -> None:
    """Run the closed loop, print a summary, compare with TensCalc's results and plot.

    Args:
        reference (Path | None): the ``.mat`` file written by ``mpc_dcmotor_tenscalc.m``, or
            ``None`` for no comparison.
        plots (plotting.Plots | None): the figures to save, or ``None`` for no plots.
    """
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)  # keep the order with the solver's C output
    with tempfile.TemporaryDirectory() as folder:
        solver_class = build_solver(folder)
        solver = solver_class()
        set_data(solver)

        xinit = X_INIT.copy()
        x_warm, u_warm = cold_start(T)

        history = {
            name: []
            for name in (
                "t",
                "xinit",
                "ref",
                "u",
                "J",
                "Jx2",
                "Ju2",
                "reason",
                "iterations",
                "time",
            )
        }
        first = None
        last: dict[str, np.ndarray] = {}
        t = 0.0
        for step in range(N_STEPS):
            solver.set(
                ref=reference_angle(t + SAMPLING_TIME * np.arange(T)),
                xinit=xinit,
                u=u_warm,
                x=x_warm,
            )
            result = solver.solve(mu0=MU0, max_iter=MAX_ITER)
            outputs = solver.get_outputs()
            if first is None:
                first = outputs
            last = outputs
            history["t"].append(t)
            history["xinit"].append(xinit)
            history["ref"].append(outputs["ref"][0])
            history["u"].append(outputs["u"][0, 0])
            history["J"].append(outputs["J"])
            history["Jx2"].append(outputs["Jx2"])
            history["Ju2"].append(outputs["Ju2"])
            history["reason"].append(int(result.reason))
            history["iterations"].append(result.iterations)
            history["time"].append(result.time)
            if not result.success:
                raise RuntimeError(f"step {step + 1}: the optimization failed ({result.message})")
            xinit = simulate(xinit, outputs["u"][0, 0])
            t += SAMPLING_TIME
            x_warm = outputs["xWarm"]
            u_warm = outputs["uWarm"]

    J = np.array(history["J"])
    iterations = np.array(history["iterations"])
    times = 1e3 * np.array(history["time"])
    angles = np.array(history["xinit"])[:, 0]
    print(f"{N_STEPS} MPC steps, all successful")
    print(f"  first solve: J = {J[0]:.8g}, {iterations[0]} Newton steps")
    print(f"  later solves: {iterations[1:].min()} to {iterations[1:].max()} Newton steps")
    print(f"  solve times (ms): median {np.median(times):.3f}, max {times.max():.3f}")
    print(f"  J at the last step = {J[-1]:.6g}")
    print(f"  angle range = [{angles.min():.4f}, {angles.max():.4f}]")

    if reference is not None:
        compare(reference, first, history)
    if plots is not None and plots.enabled:
        plot_results(plots, last, history)
        plots.finish()


def plot_states(
    axes: np.ndarray, t: np.ndarray, x: np.ndarray, ref: np.ndarray, u: np.ndarray
) -> None:
    """The angle with its reference, the angular velocity and the control, one above the other
    (``plotData`` in the MATLAB example).

    Args:
        axes (np.ndarray): three matplotlib axes, in a column.
        t (np.ndarray): the times, shape (n,).
        x (np.ndarray): the states, shape (NX, n).
        ref (np.ndarray): the reference angle, shape (n,).
        u (np.ndarray): the controls, shape (m,), m <= n: at the first m times.
    """
    axes[0].plot(t, x[0], ".-", label="angle")
    axes[0].plot(t, ref, "-", label="reference")
    axes[0].set_ylabel(r"$\theta$")
    axes[0].legend(loc="best")
    axes[1].plot(t, x[1], ".-")
    axes[1].set_ylabel(r"$\omega$")
    axes[2].plot(t[: len(u)], u, ".-")
    axes[2].set_ylabel("u")
    axes[2].set_xlabel("t [s]")
    for axis in axes:
        axis.grid(True)


def plot_results(
    plots: plotting.Plots, last: dict[str, np.ndarray], history: dict[str, list]
) -> None:
    """The MATLAB example's figures: the last MPC solution, the closed loop (``Actual control``)
    and the solver's statistics.

    Args:
        plots (plotting.Plots): where the figures go.
        last (dict[str, np.ndarray]): the outputs of the last solve.
        history (dict[str, list]): the closed loop's history.
    """
    figure, axes = plots.subplots(3, 1, sharex=True, figsize=(7, 7))
    figure.suptitle("Latest MPC solution")
    horizon = last["x"].shape[1]
    plot_states(axes, SAMPLING_TIME * np.arange(horizon), last["x"], last["ref"], last["u"][0])
    plots.save(figure, "latest_mpc_solution")

    t = np.array(history["t"])  # shape: (steps,)
    figure, axes = plots.subplots(3, 1, sharex=True, figsize=(7, 7))
    figure.suptitle("Actual control")
    xinit = np.array(history["xinit"]).T  # shape: (NX, steps)
    plot_states(axes, t, xinit, np.array(history["ref"]), np.array(history["u"]))
    plots.save(figure, "closed_loop")

    figure, axes = plots.subplots(2, 1, sharex=True, figsize=(7, 6))
    figure.suptitle("Solver statistics")
    for name in ("J", "Jx2", "Ju2"):
        axes[0].plot(t, history[name], ".-", label=name)
    axes[0].legend(loc="best")
    axes[0].grid(True)
    plot_solver_effort(axes[1], t, history["iterations"], history["time"])
    plots.save(figure, "solver_statistics")


def plot_solver_effort(axis: Any, t: np.ndarray, iterations: list, times: list) -> None:
    """The Newton steps (left axis) and the solve times (right axis) of each solve.

    Args:
        axis (matplotlib.axes.Axes): the axes.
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


def compare(reference: Path, first: dict[str, np.ndarray], history: dict[str, list]) -> None:
    """Compare with TensCalc's results (``benchmarks/mpc_dcmotor_tenscalc.m``).

    TensCalc's iteration counts include the final evaluation (``bench_tenscalc.m`` subtracts 1).
    The closed loops drift apart slowly, since ``solve_ivp`` and ``ode23`` choose different steps.

    Args:
        reference (Path): the ``.mat`` file written by ``mpc_dcmotor_tenscalc.m``.
        first (dict[str, np.ndarray]): the outputs of the first solve.
        history (dict[str, list]): the closed loop's history.
    """
    matlab = scipy.io.loadmat(reference, squeeze_me=True, struct_as_record=False)
    matlab_history = matlab["history"]
    steps = min(len(history["J"]), int(matlab["nSteps"]))
    print(f"comparison with TensCalc ({reference}), {steps} steps")
    print(
        f"  first solve: J = {first['J']:.8g} (TensCalc {matlab['J1']:.8g}), "
        f"{history['iterations'][0]} Newton steps (TensCalc {int(matlab['iter1']) - 1}), "
        f"max |u - u_TensCalc| = {np.max(np.abs(first['u'] - matlab['u1'])):.2e}, "
        f"max |x - x_TensCalc| = {np.max(np.abs(first['x'] - matlab['x1'])):.2e}"
    )
    J = np.array(history["J"][:steps])
    matlab_J = np.atleast_1d(matlab_history.J)[:steps]
    u = np.array(history["u"][:steps])
    matlab_u = np.atleast_1d(matlab_history.u)[:steps]
    xinit = np.array(history["xinit"][:steps])  # shape: (steps, NX)
    matlab_xinit = np.atleast_2d(matlab_history.xinit)[:, :steps].T  # shape: (steps, NX)
    iterations = np.array(history["iterations"][:steps])
    matlab_iterations = np.atleast_1d(matlab_history.iter)[:steps].astype(int) - 1
    print(
        f"  max relative |J - J_TensCalc| = {np.max(np.abs(J - matlab_J) / np.abs(matlab_J)):.2e}"
    )
    print(f"  max |u(1) - u(1)_TensCalc| = {np.max(np.abs(u - matlab_u)):.2e}")
    print(f"  max |xinit - xinit_TensCalc| = {np.max(np.abs(xinit - matlab_xinit)):.2e}")
    print(
        f"  Newton steps equal in {np.sum(iterations == matlab_iterations)} of {steps} solves; "
        f"total {iterations.sum()} (TensCalc {matlab_iterations.sum()})"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "reference",
        nargs="?",
        type=Path,
        help="the .mat file written by benchmarks/mpc_dcmotor_tenscalc.m, to compare with",
    )
    plotting.add_arguments(parser)
    arguments = parser.parse_args()
    main(arguments.reference, plotting.Plots("mpc_dcmotor", arguments.plot, arguments.show))
