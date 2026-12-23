"""Port of TensCalc's example ``examples/mpcmhe/mpc_unicycle.m``: MPC state feedback for a unicycle
that pursues a target moving at a known constant velocity.

Pursuer (unicycle) and target, in continuous time::

    dot x1 = v cos x3,  dot x2 = v sin x3,  dot x3 = u,  |u| <= max_u
    dot x4 = d1,        dot x5 = d2

where ``(x1, x2)`` is the pursuer's position, ``x3`` its orientation, ``v`` its constant speed,
``u`` its turning rate, ``(x4, x5)`` the target's position and ``d`` its velocity. At each step the
MPC minimizes, over a horizon of ``T`` samples, the integral of the squared distance between them
(trapezoidal rule), with the dynamics discretized by the trapezoidal rule (zero-order hold for
``u`` and ``d``) as equality constraints. The optimization variables are the states ``x`` (5 by
``T``) and the controls ``u`` (1 by ``T - 1``), so the Newton matrix is block banded: the structure
of MPC and MHE problems.

As in the MATLAB example, the solver is generated in C (``cmex2optimizeCS``), cold-started close to
the initial state, then warm-started at each step from the shifted solution; the applied control
drives the continuous-time model for one sampling time (``scipy.integrate.solve_ivp`` with
``RK23``, MATLAB's ``ode23``). The MATLAB example runs 1000 steps; this script runs ``N_STEPS``
steps and prints a summary. With ``--plot``, it also saves the MATLAB example's figures, after the
last step: the last MPC solution, the closed loop's trajectories and the solver's statistics
(``examples/plotting.py``).

The cold start uses the same random numbers as MATLAB (``RandomState(5489)`` is MATLAB's
``mt19937ar`` stream with seed 0, read column by column). When the reference file written by
``benchmarks/mpc_unicycle_tenscalc.m`` is given, the results are compared with TensCalc's.

Run from the repository root with::

    uv run python examples/mpc_unicycle.py [mpc_unicycle_tenscalc.mat] [--plot [FOLDER]] [--show]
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

T = 200  # horizon length in time steps
NX = 5  # state size
NU = 1  # control size
ND = 2  # disturbance size
N_STEPS = 100  # MPC steps (1000 in the MATLAB example)
MU0 = 1.0
MAX_ITER = 300
SAMPLING_TIME = 0.01
TARGET_VELOCITY = np.array([1.0, 0.0])
SPEED = 2.0
MAX_U = 2.0
X_INIT = np.array([-1.0, -1.0, 0.0, 0.0, 0.0])


def build_solver(
    folder: str | Path,
    backend: str = "c",
    horizon: int = T,
    classname: str = "tmp_unicycle_pursuit",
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
        regularization (str): how the multiples of the identity are adjusted. With ``"inertia"``,
            the MATLAB example's, the closed loop stops at step 33, at a stationary point that is
            not a local minimum.

    Returns:
        type: the solver class.
    """
    T = horizon
    Ts = tc.variable("Ts")  # sampling time
    x = tc.variable("x", NX, T)  # state: [x(1) x(2) ... x(T)]
    u = tc.variable("u", NU, T - 1)  # control: [u(1) ... u(T-1)] (zero-order hold)
    d = tc.variable("d", ND)  # (constant) target velocity
    xinit = tc.variable("xinit", NX)  # initial state x(1)
    v = tc.variable("v")  # pursuer's speed
    max_u = tc.variable("max_u")  # maximum turning rate

    # trapezoidal rule, with zero-order hold for u and d
    dynamics = [
        x[:, 1:]
        == x[:, :-1]
        + Ts
        * tc.vstack(
            [
                v * (tc.cos(x[2, :-1]) + tc.cos(x[2, 1:])) / 2,
                v * (tc.sin(x[2, :-1]) + tc.sin(x[2, 1:])) / 2,
                u,
                tc.repmat(d, [1, T - 1]),
            ]
        ),
        x[:, 0] == xinit,
    ]
    constraints = [u >= -max_u, u <= max_u]
    J = ts.integral(tc.sum((x[0:2, :] - x[3:5, :]) ** 2, axis=0), Ts)  # integral of distance^2

    # warm start for the next optimization: shift, and move away from the constraints
    u_warm = tc.hstack([u[:, 1:], tc.zeros(NU, 1)])  # append a zero control
    x_warm = x[:, list(range(1, T)) + [T - 1]]  # repeat the last state
    u_warm = tc.minimum(tc.maximum(u_warm, -0.9 * max_u), 0.9 * max_u)

    return tc.optimize(
        objective=J,
        variables=[u, x],
        constraints=dynamics + constraints,
        parameters=[Ts, v, d, xinit, max_u],
        outputs={"J": J, "u": u, "x": x, "xWarm": x_warm, "uWarm": u_warm},
        options=tc.OptimizeOptions(
            scale_inequalities=True,
            regularization=regularization,
            verbose_level=verbose_level,
        ),
        backend=backend,
        classname=classname,
        folder=folder,
    )


def matlab_rand(stream: np.random.RandomState, *shape: int) -> np.ndarray:
    """Uniform random numbers in the order of MATLAB's ``rand(shape)`` (column by column).

    Args:
        stream (np.random.RandomState): the Mersenne-Twister stream.
        *shape (int): the shape of the array.

    Returns:
        np.ndarray: the array, of the given shape.
    """
    return stream.random_sample(shape[::-1]).T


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
        control (float): the turning rate.

    Returns:
        np.ndarray: the state after one sampling time, shape (NX,).
    """

    def rate(_t: float, z: np.ndarray) -> np.ndarray:
        return np.array(
            [SPEED * np.cos(z[2]), SPEED * np.sin(z[2]), control, *TARGET_VELOCITY]
        )  # shape: (NX,)

    solution = scipy.integrate.solve_ivp(rate, (0.0, SAMPLING_TIME), state, method="RK23")
    return solution.y[:, -1]


def main(reference: Path | None, plots: plotting.Plots | None = None) -> None:
    """Run the closed loop and print a summary.

    Args:
        reference (Path | None): the ``.mat`` file written by ``mpc_unicycle_tenscalc.m``, to
            compare with; ``None`` for no comparison.
        plots (plotting.Plots | None): where to save the figures; ``None`` for no figures.
    """
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)  # keep the order with the solver's C output
    with tempfile.TemporaryDirectory() as folder:
        solver_class = build_solver(folder)
        solver = solver_class()
        solver.set(Ts=SAMPLING_TIME, d=TARGET_VELOCITY, v=SPEED, max_u=MAX_U)

        xinit = X_INIT.copy()
        x_warm, u_warm = cold_start(T)

        history = {name: [] for name in ("xinit", "u", "J", "reason", "iterations", "time")}
        first = None
        latest = None
        for step in range(N_STEPS):
            solver.set(xinit=xinit, u=u_warm, x=x_warm)
            result = solver.solve(mu0=MU0, max_iter=MAX_ITER)
            outputs = solver.get_outputs()
            if first is None:
                first = outputs
            latest = outputs
            history["xinit"].append(xinit)
            history["u"].append(outputs["u"][0, 0])
            history["J"].append(outputs["J"])
            history["reason"].append(int(result.reason))
            history["iterations"].append(result.iterations)
            history["time"].append(result.time)
            if not result.success:
                raise RuntimeError(f"step {step + 1}: the optimization failed ({result.message})")
            xinit = simulate(xinit, outputs["u"][0, 0])
            x_warm = outputs["xWarm"]
            u_warm = outputs["uWarm"]

    J = np.array(history["J"])
    iterations = np.array(history["iterations"])
    times = 1e3 * np.array(history["time"])
    final = history["xinit"][-1]
    print(f"{N_STEPS} MPC steps, all successful")
    print(f"  first solve: J = {J[0]:.8g}, {iterations[0]} Newton steps")
    print(f"  later solves: {iterations[1:].min()} to {iterations[1:].max()} Newton steps")
    print(f"  solve times (ms): median {np.median(times):.3f}, max {times.max():.3f}")
    print(f"  J at the last step = {J[-1]:.6g}")
    print(f"  final distance to the target = {np.hypot(*(final[0:2] - final[3:5])):.4f}")

    if reference is not None:
        compare(reference, first, history)
    if plots is not None and plots.enabled:
        plot(plots, latest, history)
        plots.finish()


def plot_trajectories(axes: object, x: np.ndarray) -> None:
    """Pursuer's and evader's paths, with their starting points (``plotData`` in the MATLAB
    example).

    Args:
        axes (object): the matplotlib axes.
        x (np.ndarray): the states, shape (NX, number of times).
    """
    axes.plot(x[0], x[1], "k.-", label="pursuer")
    axes.plot(x[3], x[4], "b.-", label="evader")
    axes.plot(x[0, 0], x[1, 0], "k*")
    axes.plot(x[3, 0], x[4, 0], "b*")
    axes.set_aspect("equal", adjustable="datalim")
    axes.grid(True)
    axes.legend(loc="best")


def plot(plots: plotting.Plots, latest: dict[str, np.ndarray], history: dict[str, list]) -> None:
    """The figures of the MATLAB example, after the last step.

    Args:
        plots (plotting.Plots): where to save the figures.
        latest (dict[str, np.ndarray]): the outputs of the last solve.
        history (dict[str, list]): the closed loop's history.
    """
    figure, axes = plots.subplots()
    plot_trajectories(axes, latest["x"])
    axes.set_title("Latest MPC solution")
    plots.save(figure, "mpc_solution")

    figure, axes = plots.subplots()
    plot_trajectories(axes, np.array(history["xinit"]).T)
    axes.set_title("Actual control")
    plots.save(figure, "closed_loop")

    t = SAMPLING_TIME * np.arange(len(history["J"]))  # shape: (number of steps,)
    figure, (top, bottom) = plots.subplots(2, 1, sharex=True)
    top.plot(t, history["J"], ".-")
    top.set_ylabel("J")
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


def compare(reference: Path, first: dict[str, np.ndarray], history: dict[str, list]) -> None:
    """Compare with TensCalc's results (``benchmarks/mpc_unicycle_tenscalc.m``).

    TensCalc's iteration counts include the final evaluation (``bench_tenscalc.m`` subtracts 1).
    The closed loops drift apart slowly, since ``solve_ivp`` and ``ode23`` choose different steps.

    Args:
        reference (Path): the ``.mat`` file written by ``mpc_unicycle_tenscalc.m``.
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
    parser = argparse.ArgumentParser(description="MPC for a unicycle pursuing a target.")
    parser.add_argument(
        "reference",
        nargs="?",
        type=Path,
        help="the .mat file written by benchmarks/mpc_unicycle_tenscalc.m, to compare with",
    )
    plotting.add_arguments(parser)
    arguments = parser.parse_args()
    main(arguments.reference, plotting.Plots("mpc_unicycle", arguments.plot, arguments.show))
