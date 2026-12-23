"""Port of TensCalc's example ``examples/mpcmhe/mpc_quadcopter.m``: MPC state feedback that takes a
quadcopter to a desired position.

The quadcopter's center of mass, in North-East-Down coordinates (``z < 0`` is above the ground)::

    ddot p = -b_drag dot p + g + u,  u = R_ib [0; 0; 1] m_thrust

where ``p`` is the position, ``b_drag`` a drag coefficient, ``g`` the gravity vector and ``u`` the
thrust in the inertial frame: a low-level controller sets the thrust's magnitude ``m_thrust =
|u|`` and the orientation ``R_ib``, recovered from ``u`` (its third column along ``u``, its second
horizontal). At each step the MPC minimizes, over a horizon of ``T`` samples,
``J = int |p - p_desired|^2 dt + lambda_v int |v - v_desired|^2 dt + lambda_thrust int m_thrust
dt`` (trapezoidal rule), where the velocity ``v`` and the acceleration of the dynamics are the
derivatives of the piecewise-quadratic interpolation of ``p`` (``tsDerivative`` and
``tsDerivative2``), subject to ``min_thrust <= m_thrust <= max_thrust`` (the upper bound through a
slack variable ``positive2``) and to a minimum altitude. The thrust magnitude ``sqrt(sum(u^2))``
makes the problem nonlinear.

As in the MATLAB example, the solver is generated in C (``cmex2optimizeCS``) and, at each step,
started from a cubic through the initial position, its continuation at the initial velocity, and a
tenth of the way to the desired position; the applied control drives the continuous-time model for
one sampling time (``scipy.integrate.solve_ivp`` with ``RK23``, MATLAB's ``ode23``). The script
prints a summary; with ``--plot``, it also saves the MATLAB example's figures (the last MPC
solution, the closed loop, the solver's statistics) and the closed loop in space as PNG files, in ``plots/mpc_quadcopter`` or
the folder given, and shows them with ``--show`` as well (matplotlib, the dependency group
``examples``). When the reference file written by ``benchmarks/mpc_quadcopter_tenscalc.m`` is
given, the results are compared with TensCalc's.

Run from the repository root with::

    uv run python examples/mpc_quadcopter.py [mpc_quadcopter_tenscalc.mat] [--plot [FOLDER]] \
        [--show]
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
import scipy.interpolate
import scipy.io

import pytenscalc as tc
from pytenscalc import timeseries as ts

T = 100  # horizon length in time steps
N_STEPS = 150  # MPC steps, as in the MATLAB example
MU0 = 1e-3
MAX_ITER = 1000
SAMPLING_TIME = 0.02
DRAG = 0.1
GRAVITY = np.array([0.0, 0.0, 9.8])  # in the inertial frame (z points down)
MIN_ALTITUDE = -0.1  # a little lower than the initial altitude
MIN_THRUST = 5.0  # positive, to avoid the singularity of R_ib
MAX_THRUST = 20.0
LAMBDA_V = 0.05
LAMBDA_THRUST = 0.05
P_INIT = np.zeros(3)
V_INIT = np.zeros(3)
P_DESIRED = np.array([0.0, 10.0, -5.0]) / 2
V_DESIRED = np.zeros(3)


def build_solver(
    folder: str | Path,
    backend: str = "c",
    horizon: int = T,
    classname: str = "tmp_quadcopter",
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
    Ts = tc.variable("Ts")  # sampling time
    p = tc.variable("p", 3, T)  # position: [p(1) p(2) ... p(T)]
    u = tc.variable("u", 3, T)  # thrust: [u(1) u(2) ... u(T)]
    pinit = tc.variable("pinit", 3)  # initial position p(1)
    vinit = tc.variable("vinit", 3)  # initial velocity v(1)
    b_drag = tc.variable("b_drag")  # drag coefficient
    min_thrust = tc.variable("min_thrust")
    max_thrust = tc.variable("max_thrust")
    min_altitude = tc.variable("min_altitude")

    v = ts.derivative(p, Ts)  # velocity, shape: (3, T)
    a = ts.derivative2(p, Ts)  # acceleration, shape: (3, T)
    g = tc.vstack([tc.zeros(2, T), GRAVITY[2] * tc.ones(1, T)])  # gravity, shape: (3, T)
    dynamics = [
        a == -b_drag * v + g + u,
        p[:, 0] == pinit,
        v[:, 0] == vinit,
    ]

    m_thrust = tc.sqrt(tc.sum(u**2, axis=0))  # |u|, shape: (T,)
    R_ib3 = u / tc.repmat(tc.reshape(m_thrust, (1, T)), [3, 1])  # shape: (3, T)
    R_ib2 = ts.cross(R_ib3, tc.vstack([tc.zeros(2, T), tc.ones(1, T)]))  # shape: (3, T)
    R_ib1 = ts.cross(R_ib2, R_ib3)  # shape: (3, T)

    positive2 = tc.variable("positive2", T)  # slack of the upper bound on the thrust
    constraints = [
        m_thrust >= min_thrust,
        max_thrust - m_thrust == positive2,  # works even if the initial values violate it
        positive2 > 0,
        p[2, :] < -min_altitude,
    ]

    pdesired = tc.variable("pdesired", 3)  # desired final position
    vdesired = tc.variable("vdesired", 3)  # desired final velocity
    lambda_v = tc.variable("lambda_v")  # weight of the velocity error
    lambda_thrust = tc.variable("lambda_thrust")  # weight of the thrust
    Jp2 = ts.integral(tc.sum((p - tc.repmat(pdesired, [1, T])) ** 2, axis=0), Ts)
    Jv2 = ts.integral(tc.sum((v - tc.repmat(vdesired, [1, T])) ** 2, axis=0), Ts)
    Jthrust = ts.integral(m_thrust, Ts)
    J = Jp2 + lambda_v * Jv2 + lambda_thrust * Jthrust

    return tc.optimize(
        objective=J,
        variables=[p, u, positive2],
        constraints=dynamics + constraints,
        parameters=[
            Ts,
            pinit,
            vinit,
            pdesired,
            vdesired,
            b_drag,
            min_thrust,
            max_thrust,
            min_altitude,
            lambda_v,
            lambda_thrust,
        ],
        outputs={
            "J": J,
            "Jp2": Jp2,
            "Jv2": Jv2,
            "Jthrust": Jthrust,
            "u": u,
            "m_thrust": m_thrust,
            "p": p,
            "v": v,
            "a": a,
            "R_ib1": R_ib1,
            "R_ib2": R_ib2,
            "R_ib3": R_ib3,
            "positive2": positive2,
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
        b_drag=DRAG,
        min_altitude=MIN_ALTITUDE,
        min_thrust=MIN_THRUST,
        max_thrust=MAX_THRUST,
        lambda_v=LAMBDA_V,
        lambda_thrust=LAMBDA_THRUST,
        pdesired=P_DESIRED,
        vdesired=V_DESIRED,
    )


def initial_values(
    pinit: np.ndarray, vinit: np.ndarray, horizon: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The starting point of a solve, as in the MATLAB example: the positions on the cubic through
    ``pinit`` at ``Ts``, its continuation at ``vinit`` at ``2 Ts`` and ``3 Ts``, and a tenth of
    the way to the desired position at ``T Ts``; the thrust that the dynamics need along them.

    Args:
        pinit (np.ndarray): the initial position, shape (3,).
        vinit (np.ndarray): the initial velocity, shape (3,).
        horizon (int): the horizon length in time steps (``T``).

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: the positions, shape (3, horizon), the thrusts,
        shape (3, horizon), and the slacks ``positive2``, shape (horizon,).
    """
    Ts = SAMPLING_TIME
    pfinal = pinit + (P_DESIRED - pinit) / 10  # only part of the way, to respect the constraints
    t = Ts * np.arange(1, horizon + 1)  # shape: (horizon,)
    knots = np.array([t[0], t[1], t[2], t[-1]])
    values = np.column_stack([pinit, pinit + Ts * vinit, pinit + 2 * Ts * vinit, pfinal])
    # four points: MATLAB's not-a-knot spline is the cubic through them
    spline = scipy.interpolate.CubicSpline(knots, values, axis=1, bc_type="not-a-knot")
    p = spline(t)  # shape: (3, horizon)
    v = ts.derivative(p, Ts)  # shape: (3, horizon)
    a = ts.derivative2(p, Ts)  # shape: (3, horizon)
    u = a + DRAG * v - GRAVITY[:, None]  # ddot p = -b_drag dot p + g + u
    return p, u, np.ones(horizon)


def simulate(position: np.ndarray, velocity: np.ndarray, thrust: np.ndarray) -> np.ndarray:
    """The continuous-time model over one sampling time, with a constant thrust (``ode23``).

    Args:
        position (np.ndarray): the initial position, shape (3,).
        velocity (np.ndarray): the initial velocity, shape (3,).
        thrust (np.ndarray): the thrust in the inertial frame, ``R_ib [0; 0; 1] m_thrust``,
            shape (3,).

    Returns:
        np.ndarray: the position and velocity after one sampling time, shape (6,).
    """
    acceleration = GRAVITY + thrust  # shape: (3,)

    def rate(_t: float, z: np.ndarray) -> np.ndarray:
        return np.concatenate([z[3:], -DRAG * z[3:] + acceleration])  # shape: (6,)

    solution = scipy.integrate.solve_ivp(
        rate, (0.0, SAMPLING_TIME), np.concatenate([position, velocity]), method="RK23"
    )
    return solution.y[:, -1]


def main(reference: Path | None, plots: plotting.Plots | None = None) -> None:
    """Run the closed loop, print a summary, compare with TensCalc's results and plot.

    Args:
        reference (Path | None): the ``.mat`` file written by ``mpc_quadcopter_tenscalc.m``, or
            ``None`` for no comparison.
        plots (plotting.Plots | None): the figures to save, or ``None`` for no plots.
    """
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)  # keep the order with the solver's C output
    with tempfile.TemporaryDirectory() as folder:
        solver_class = build_solver(folder)
        solver = solver_class()
        set_data(solver)

        pinit = P_INIT.copy()
        vinit = V_INIT.copy()
        names = ("pinit", "vinit", "u", "m_thrust", "R_ib3", "J", "Jp2", "Jv2")
        history = {name: [] for name in (*names, "reason", "iterations", "time")}
        first = None
        last: dict[str, np.ndarray] = {}
        for step in range(N_STEPS):
            p_start, u_start, positive2_start = initial_values(pinit, vinit, T)
            solver.set(pinit=pinit, vinit=vinit, p=p_start, u=u_start, positive2=positive2_start)
            result = solver.solve(mu0=MU0, max_iter=MAX_ITER)
            outputs = solver.get_outputs()
            if first is None:
                first = outputs
            last = outputs
            history["pinit"].append(pinit)
            history["vinit"].append(vinit)
            history["u"].append(outputs["u"][:, 0])
            history["m_thrust"].append(outputs["m_thrust"][0])
            history["R_ib3"].append(outputs["R_ib3"][:, 0])
            history["J"].append(outputs["J"])
            history["Jp2"].append(outputs["Jp2"])
            history["Jv2"].append(outputs["Jv2"])
            history["reason"].append(int(result.reason))
            history["iterations"].append(result.iterations)
            history["time"].append(result.time)
            if not result.success:
                print(f"step {step + 1}: the optimization failed ({result.message})")
            thrust = outputs["R_ib3"][:, 0] * outputs["m_thrust"][0]  # shape: (3,)
            state = simulate(pinit, vinit, thrust)  # shape: (6,)
            pinit = state[:3]
            vinit = state[3:]

    J = np.array(history["J"])
    iterations = np.array(history["iterations"])
    times = 1e3 * np.array(history["time"])
    failures = sum(reason != 0 for reason in history["reason"])
    print(f"{N_STEPS} MPC steps, {failures} failed")
    print(f"  first solve: J = {J[0]:.8g}, {iterations[0]} Newton steps")
    print(f"  later solves: {iterations[1:].min()} to {iterations[1:].max()} Newton steps")
    print(f"  solve times (ms): median {np.median(times):.3f}, max {times.max():.3f}")
    print(f"  J at the last step = {J[-1]:.6g}")
    print(f"  final position = {np.array2string(history['pinit'][-1], precision=4)}")

    if reference is not None:
        compare(reference, first, history)
    if plots is not None and plots.enabled:
        plot_results(plots, last, history)
        plots.finish()


def plot_trajectory(
    plots: plotting.Plots,
    title: str,
    t: np.ndarray,
    trajectory: dict[str, np.ndarray],
) -> Any:
    """A trajectory in a 3 by 4 grid (``plotData`` in the MATLAB example): the path in the x-y
    plane, the thrust in the inertial frame and its magnitude (first column), the position, the
    velocity, and the thrust's direction ``R_ib [0; 0; 1]`` (one coordinate per row).

    Args:
        plots (plotting.Plots): where the figure goes.
        title (str): the figure's title.
        t (np.ndarray): the times, shape (n,).
        trajectory (dict[str, np.ndarray]): ``p``, ``v``, ``u`` and ``R_ib3``, shape (3, n) each,
            and ``m_thrust``, shape (n,).

    Returns:
        Any: the matplotlib figure.
    """
    figure, axes = plots.subplots(3, 4, figsize=(15, 8))
    figure.suptitle(title)
    p = trajectory["p"]  # shape: (3, n)
    axes[0, 0].plot(p[0], p[1], ".-")
    axes[0, 0].set_xlabel("x")
    axes[0, 0].set_ylabel("y")
    axes[0, 0].set_aspect("equal", adjustable="datalim")
    axes[0, 0].locator_params(axis="x", nbins=4)  # long labels when the path is short
    for row, name in enumerate(("x", "y", "z")):
        axes[1, 0].plot(t, trajectory["u"][row], ".-", label=f"$u_{name}$")
    axes[1, 0].legend(loc="best")
    axes[2, 0].plot(t, trajectory["m_thrust"], ".-")
    axes[2, 0].set_ylabel(r"$m_{thrust}$")
    for row, name in enumerate(("x", "y", "z")):
        axes[row, 1].plot(t, p[row], ".-")
        axes[row, 1].set_ylabel(f"$p_{name}$")
        axes[row, 2].plot(t, trajectory["v"][row], ".-")
        axes[row, 2].set_ylabel(f"$v_{name}$")
        axes[row, 3].plot(t, trajectory["R_ib3"][row], ".-")
        axes[row, 3].set_ylabel(f"$R_{{ib}}({name}, down)$")
    for axis in axes[2, :]:
        axis.set_xlabel("t [s]")
    for axis in axes.flat:
        axis.grid(True)
    return figure


def plot_trajectory_3d(plots: plotting.Plots, title: str, trajectory: dict[str, np.ndarray]) -> Any:
    """A trajectory in space, seen from above the ground (not in the MATLAB example): the path, its
    shadow at the lowest altitude, the start, the desired position, and arrows along the thrust,
    which is normal to the quadcopter's rotors and so shows how it tilts.

    Args:
        plots (plotting.Plots): where the figure goes.
        title (str): the figure's title.
        trajectory (dict[str, np.ndarray]): ``p`` and ``R_ib3``, shape (3, n) each, and
            ``m_thrust``, shape (n,).

    Returns:
        Any: the matplotlib figure.
    """

    def east_north_up(vectors: np.ndarray) -> np.ndarray:
        """From North-East-Down to axes that point up, for the plot; shape: same as vectors."""
        return np.array([vectors[1], vectors[0], -vectors[2]])

    path = east_north_up(trajectory["p"])  # shape: (3, n)
    goal = east_north_up(P_DESIRED)  # shape: (3,)
    points = np.column_stack([path, goal])  # shape: (3, n + 1)
    size = np.ptp(points, axis=1).max()
    ground = points[2].min()
    figure = plots.figure(figsize=(8, 5.5))
    axis = figure.add_subplot(projection="3d")
    axis.set_title(title)
    axis.plot(path[0], path[1], ground, color="0.7", label="shadow on the ground")
    axis.plot(*path, ".-", markersize=3, label="path")
    arrows = slice(0, None, 6)
    # the thrust points up: R_ib [0; 0; 1] is along u, whose third entry is negative
    thrust = east_north_up(trajectory["R_ib3"] * trajectory["m_thrust"])  # shape: (3, n)
    thrust = 0.2 * size * thrust / trajectory["m_thrust"].max()
    axis.quiver(
        *path[:, arrows], *thrust[:, arrows],
        color="C1", linewidth=1, arrow_length_ratio=0.2, label="thrust",
    )  # fmt: skip
    axis.scatter(*path[:, 0], color="C2", s=40, label="start")
    axis.scatter(*goal, color="C3", marker="*", s=120, label="desired position")
    axis.set_xlabel("East, y")
    axis.set_ylabel("North, x")
    axis.set_zlabel("altitude, -z")
    # the example's motion stays in the vertical plane x = 0: keep some width across it
    for set_limits, values in ((axis.set_xlim, points[0]), (axis.set_ylim, points[1])):
        center, half = (values.min() + values.max()) / 2, max(np.ptp(values), 0.4 * size) / 2
        set_limits(center - half, center + half)
    axis.set_zlim(ground, None)
    axis.set_aspect("equal")
    axis.locator_params(axis="y", nbins=3)
    axis.view_init(elev=22, azim=-60)
    axis.legend(loc="upper left")
    return figure


def plot_results(
    plots: plotting.Plots, last: dict[str, np.ndarray], history: dict[str, list]
) -> None:
    """The MATLAB example's figures: the last MPC solution, the closed loop (``Actual control``)
    and the solver's statistics; and the closed loop in space.

    Args:
        plots (plotting.Plots): where the figures go.
        last (dict[str, np.ndarray]): the outputs of the last solve.
        history (dict[str, list]): the closed loop's history.
    """
    horizon = last["p"].shape[1]
    figure = plot_trajectory(plots, "Latest MPC solution", SAMPLING_TIME * np.arange(horizon), last)
    plots.save(figure, "latest_mpc_solution")

    t = SAMPLING_TIME * np.arange(len(history["J"]))  # shape: (steps,)
    closed_loop = {
        "p": np.array(history["pinit"]).T,  # shape: (3, steps)
        "v": np.array(history["vinit"]).T,  # shape: (3, steps)
        "u": np.array(history["u"]).T,  # shape: (3, steps)
        "R_ib3": np.array(history["R_ib3"]).T,  # shape: (3, steps)
        "m_thrust": np.array(history["m_thrust"]),  # shape: (steps,)
    }
    figure = plot_trajectory(plots, "Actual control", t, closed_loop)
    plots.save(figure, "closed_loop")
    figure = plot_trajectory_3d(plots, "Closed loop in space", closed_loop)
    plots.save(figure, "closed_loop_3d")

    figure, axes = plots.subplots(2, 1, sharex=True, figsize=(7, 6))
    figure.suptitle("Solver statistics")
    for name in ("J", "Jp2", "Jv2"):
        axes[0].plot(t, history[name], ".-", label=name)
    axes[0].legend(loc="best")
    axes[0].grid(True)
    plot_solver_effort(axes[1], t, history["iterations"], history["time"])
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


def compare(reference: Path, first: dict[str, np.ndarray], history: dict[str, list]) -> None:
    """Compare with TensCalc's results (``benchmarks/mpc_quadcopter_tenscalc.m``).

    TensCalc's iteration counts include the final evaluation (``bench_tenscalc.m`` subtracts 1).
    The closed loops drift apart slowly, since ``solve_ivp`` and ``ode23`` choose different steps.

    Args:
        reference (Path): the ``.mat`` file written by ``mpc_quadcopter_tenscalc.m``.
        first (dict[str, np.ndarray]): the outputs of the first solve.
        history (dict[str, list]): the closed loop's history.
    """
    matlab = scipy.io.loadmat(reference, squeeze_me=True, struct_as_record=False)
    matlab_history = matlab["history"]
    steps = min(len(history["J"]), int(matlab["nSteps"]))
    print(f"comparison with TensCalc ({reference}), {steps} steps")
    print(
        f"  first solve: J = {first['J']:.10g} (TensCalc {matlab['J1']:.10g}), "
        f"{history['iterations'][0]} Newton steps (TensCalc {int(matlab['iter1']) - 1}), "
        f"max |u - u_TensCalc| = {np.max(np.abs(first['u'] - matlab['u1'])):.2e}, "
        f"max |p - p_TensCalc| = {np.max(np.abs(first['p'] - matlab['p1'])):.2e}"
    )
    J = np.array(history["J"][:steps])
    matlab_J = np.atleast_1d(matlab_history.J)[:steps]
    u = np.array(history["u"][:steps])  # shape: (steps, 3)
    matlab_u = np.atleast_2d(matlab_history.u)[:, :steps].T  # shape: (steps, 3)
    pinit = np.array(history["pinit"][:steps])  # shape: (steps, 3)
    matlab_pinit = np.atleast_2d(matlab_history.pinit)[:, :steps].T  # shape: (steps, 3)
    iterations = np.array(history["iterations"][:steps])
    matlab_iterations = np.atleast_1d(matlab_history.iter)[:steps].astype(int) - 1
    matlab_status = np.atleast_1d(matlab_history.status)[:steps].astype(int)
    print(
        f"  max relative |J - J_TensCalc| = {np.max(np.abs(J - matlab_J) / np.abs(matlab_J)):.2e}"
    )
    print(f"  max |u(1) - u(1)_TensCalc| = {np.max(np.abs(u - matlab_u)):.2e}")
    print(f"  max |pinit - pinit_TensCalc| = {np.max(np.abs(pinit - matlab_pinit)):.2e}")
    print(
        f"  Newton steps equal in {np.sum(iterations == matlab_iterations)} of {steps} solves; "
        f"total {iterations.sum()} (TensCalc {matlab_iterations.sum()}); "
        f"TensCalc failed {np.sum(matlab_status != 0)} solves"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "reference",
        nargs="?",
        type=Path,
        help="the .mat file written by benchmarks/mpc_quadcopter_tenscalc.m, to compare with",
    )
    plotting.add_arguments(parser)
    arguments = parser.parse_args()
    main(arguments.reference, plotting.Plots("mpc_quadcopter", arguments.plot, arguments.show))
