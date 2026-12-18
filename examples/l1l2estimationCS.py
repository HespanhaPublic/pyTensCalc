"""Port of TensCalc's example ``examples/l1l2estimationCS.m``: smoothing of noisy position
measurements with outliers.

Two problems, on N = 200 measurements taken at times ``t``:

- l2 estimation: ``min_position |measurement - position|^2 + w2 |acceleration|^2``, where the
  acceleration is the second difference of the positions, divided by the time differences;
- l1-l2 estimation: the l2 noise and acceleration are what remains after an l1 part, so that
  outliers and jumps cost less:
  ``min |measurement - position - noise1|^2 + w2 |acceleration - acceleration1|^2
  + w1noise sum(|noise1|) + w1acceleration sum(|acceleration1|)``,
  with the absolute values written with slack variables and inequality constraints.

Both solvers are generated in C (``cmex2optimizeCS`` in TensCalc) and, as in the MATLAB example,
each is called 4 times (to time the solve). The script prints a summary of the estimates; with
``--plot``, it also saves the MATLAB example's figure of them (true positions, measurements,
estimates, noises and errors of both problems).

The random data use NumPy's Mersenne Twister with seed 1, as MATLAB's ``mt19937ar`` stream: the
uniform numbers are the same, but MATLAB's normal numbers are not, so the measurements, and hence
the costs, differ from MATLAB's.

Run from the repository root with ``uv run python examples/l1l2estimationCS.py [--plot [FOLDER]]
[--show]``.
"""

from __future__ import annotations

import argparse
import io
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

import pytenscalc as tc
from pytenscalc.solvers import OptimizerMixin

EXAMPLES = Path(__file__).resolve().parent
if str(EXAMPLES) not in sys.path:  # run by runpy (benchmarks/census_patterns.py)
    sys.path.insert(0, str(EXAMPLES))
import plotting

if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(line_buffering=True)  # keep our lines in order with the C solver's

parser = argparse.ArgumentParser(description="l2 and l1-l2 smoothing of measurements")
plotting.add_arguments(parser)
arguments = parser.parse_args()
plots = plotting.Plots("l1l2estimationCS", arguments.plot, arguments.show)

N = 200
SKIP_AFFINE = True  # the affine step does not seem to speed up the solver
ADJUST_ADD_EYE_TO_HESSIAN = True  # may not be needed for a convex problem, but more robust
VERBOSE_LEVEL = 2  # <= 2 for speed tests
WEIGHT2ACCELERATION = 10.0
WEIGHT1ACCELERATION = 1.0
WEIGHT1NOISE = 1.0
NUMBER_OF_SOLVES = 4

# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------

rng = np.random.RandomState(1)  # MATLAB's RandStream('mt19937ar','Seed',1)

# l2 noise
noise = 1.0
t = np.cumsum(np.ceil(1 * rng.rand(N)))  # shape: (N,)
true_position = 5 * np.sin(np.abs(t - 100) / 5)  # shape: (N,)
this_measurement = np.round(true_position + noise * rng.randn(N))  # shape: (N,)

# outliers
p_outlier = 0.1
k_outlier = np.flatnonzero(rng.rand(N) < p_outlier)
this_measurement[k_outlier] = np.round(10 * rng.randn(len(k_outlier)))

this_dt1 = 1 / (t[1:] - t[:-1])  # shape: (N - 1,)

options = tc.OptimizeOptions(
    skip_affine=SKIP_AFFINE,
    adjust_add_eye_to_hessian=ADJUST_ADD_EYE_TO_HESSIAN,
    verbose_level=VERBOSE_LEVEL,
)


def solve_repeatedly(solver: OptimizerMixin, mu0: float, max_iter: int) -> tc.SolveResult:
    """Call the solver several times from the same initial values, as the MATLAB example does.

    Args:
        solver (OptimizerMixin): the solver, with its parameters and initial values set.
        mu0 (float): initial barrier parameter.
        max_iter (int): maximum number of iterations.

    Returns:
        tc.SolveResult: the result of the last call.
    """
    results = [solver.solve(mu0=mu0, max_iter=max_iter) for _ in range(NUMBER_OF_SOLVES)]
    result = results[-1]
    times = [each.time for each in results]
    print(
        f"  {NUMBER_OF_SOLVES} solves: status={int(result.status)}, "
        f"{result.iterations} iterations, times (us) = "
        + ", ".join(f"{1e6 * time:.1f}" for time in times)
    )
    return result


def describe_error(name: str, values: np.ndarray) -> None:
    """Print the size of a vector of errors.

    Args:
        name (str): what the errors are.
        values (np.ndarray): the errors.
    """
    rms = np.sqrt(np.mean(values**2))
    print(f"  {name}: rms = {rms:.4f}, max |.| = {np.max(np.abs(values)):.4f}")


def plot_estimates(
    plots: plotting.Plots,
    position_l2: np.ndarray,
    position_l1l2: np.ndarray,
    noise1: np.ndarray,
    acceleration1: np.ndarray,
) -> None:
    """The MATLAB example's figure: the l2 estimate (top three plots) and the l1-l2 estimate
    (bottom three), with the true positions, the measurements and the outliers.

    Args:
        plots (plotting.Plots): where the figure goes.
        position_l2 (np.ndarray): the l2 estimate of the positions, shape (N,).
        position_l1l2 (np.ndarray): the l1-l2 estimate of the positions, shape (N,).
        noise1 (np.ndarray): the l1 noise of the l1-l2 estimate, shape (N,).
        acceleration1 (np.ndarray): the l1 acceleration of the l1-l2 estimate, shape (N - 2,).
    """
    figure, axes = plots.subplots(6, 1, figsize=(10, 14), sharex=True)
    outliers = np.zeros(len(k_outlier))  # shape: (number of outliers,)

    def common(axis: Any) -> None:
        axis.grid(True)
        axis.legend(loc="upper right", fontsize="small")

    axis = axes[0]
    axis.plot(t, true_position, "-.", label="true position")
    axis.plot(t, this_measurement, "-+", label="measurements")
    axis.plot(t, position_l2, "-o", markersize=3, label="l2 estimates")
    axis.plot(t[k_outlier], outliers, "*", label="outliers")
    axis.set_title("l2 estimate")
    common(axis)
    axes[1].plot(t, this_measurement - position_l2, "-+", label="l2 estimated noise")
    common(axes[1])
    axes[2].plot(t, position_l2 - true_position, "-+", label="l2 estimation error")
    common(axes[2])

    axis = axes[3]
    axis.plot(t, true_position, "-.", label="true position")
    axis.plot(t, this_measurement, "-+", label="measurements")
    axis.plot(t, position_l2, "-o", markersize=3, label="l2 estimates")
    axis.plot(t, position_l1l2, "-*", markersize=4, label="l1-l2 estimates")
    axis.plot(t[k_outlier], outliers, "*", label="outliers")
    axis.set_title("l1-l2 estimation")
    common(axis)
    axis = axes[4]
    axis.plot(t, this_measurement - position_l1l2 - noise1, "-.", label="l2 noise")
    axis.plot(t, noise1, "-+", label="l1 noise")
    axis.plot(t[:-2], acceleration1, "-o", markersize=3, label="l1 acceleration")
    common(axis)
    axes[5].plot(t, position_l1l2 - true_position, "-+", label="l1-l2 estimation error")
    common(axes[5])
    axes[5].set_xlabel("t")
    plots.save(figure, "estimates")


with tempfile.TemporaryDirectory() as folder:
    # -----------------------------------------------------------------------------------------
    # L2 optimization
    # -----------------------------------------------------------------------------------------

    measurement = tc.variable("measurement", N)  # measurements
    dt1 = tc.variable("dt1", N - 1)  # 1/time differences
    weight2acceleration = tc.variable("weight2acceleration")  # weight of the acceleration's l2 norm
    position = tc.variable("position", N)  # positions (to be optimized)

    velocity = (position[1:] - position[:-1]) * dt1  # shape: (N - 1,)
    acceleration = (velocity[1:] - velocity[:-1]) * dt1[:-1]  # shape: (N - 2,)

    noise2 = measurement - position  # l2 measurement noise
    acceleration2 = acceleration  # l2 acceleration
    J = tc.norm2(noise2) + weight2acceleration * tc.norm2(acceleration2)

    print("l2 estimation")
    MinL2 = tc.optimize(
        objective=J,
        variables=[position],
        parameters=[measurement, dt1, weight2acceleration],
        outputs={"J": J, "position": position},
        options=options,
        backend="c",
        classname="tmpC_minl2",
        folder=folder,
    )
    solver = MinL2()
    solver.set(
        measurement=this_measurement,
        dt1=this_dt1,
        weight2acceleration=WEIGHT2ACCELERATION,
        position=np.zeros(N),
    )
    result = solve_repeatedly(solver, mu0=0.1, max_iter=100)
    outputs = solver.get_outputs()
    J_star = outputs["J"]
    position_l2_star = outputs["position"]
    print(f"  J* = {J_star:.6g}")
    assert result.status == tc.Status.SUCCESS

    # check: the l2 estimate solves the normal equations (I + w2 D'D) position = measurement
    first = np.diff(np.eye(N), axis=0) * this_dt1[:, None]  # velocity = first @ position
    second = np.diff(first, axis=0) * this_dt1[:-1, None]  # acceleration = second @ position
    reference = np.linalg.solve(
        np.eye(N) + WEIGHT2ACCELERATION * second.T @ second, this_measurement
    )  # shape: (N,)
    print(f"  max |position - least squares| = {np.max(np.abs(position_l2_star - reference)):.2e}")
    describe_error(
        "l2 estimated noise (measurement - position)", this_measurement - position_l2_star
    )
    describe_error(
        "l2 estimation error (position - true position)", position_l2_star - true_position
    )

    # -----------------------------------------------------------------------------------------
    # L1-L2 optimization
    # -----------------------------------------------------------------------------------------

    weight1acceleration = tc.variable("weight1acceleration")  # weight of the acceleration's l1 norm
    weight1noise = tc.variable("weight1noise")  # weight of the noise's l1 norm
    noise1 = tc.variable("noise1", N)  # l1 measurement noise (to be optimized)
    acceleration1 = tc.variable("acceleration1", N - 2)  # l1 acceleration (to be optimized)
    noise1abs = tc.variable("noise1abs", N)  # absolute values of noise1 (to be optimized)
    acceleration1abs = tc.variable("acceleration1abs", N - 2)  # same for acceleration1

    noise2 = measurement - position - noise1  # l2 measurement noise
    acceleration2 = acceleration - acceleration1  # l2 acceleration
    J = (
        tc.norm2(noise2)
        + weight2acceleration * tc.norm2(acceleration2)
        + weight1noise * tc.sum(noise1abs)
        + weight1acceleration * tc.sum(acceleration1abs)
    )

    print("l1-l2 estimation")
    MinL1L2 = tc.optimize(
        objective=J,
        variables=[position, noise1, acceleration1, noise1abs, acceleration1abs],
        constraints=[
            noise1 <= noise1abs,
            noise1 >= -noise1abs,
            acceleration1 <= acceleration1abs,
            acceleration1 >= -acceleration1abs,
        ],
        parameters=[
            measurement,
            dt1,
            weight1acceleration,
            weight2acceleration,
            weight1noise,
        ],
        outputs={
            "J": J,
            "position": position,
            "noise1": noise1,
            "acceleration1": acceleration1,
            "noise1abs": noise1abs,
            "acceleration1abs": acceleration1abs,
        },
        options=tc.OptimizeOptions(
            skip_affine=SKIP_AFFINE,
            adjust_add_eye_to_hessian=ADJUST_ADD_EYE_TO_HESSIAN,
            scale_cost=1,
            desired_duality_gap=1e-3,
            verbose_level=VERBOSE_LEVEL,
        ),
        backend="c",
        classname="tmpC_minl1l2",
        folder=folder,
    )
    solver = MinL1L2()
    solver.set(
        measurement=this_measurement,
        dt1=this_dt1,
        weight1acceleration=WEIGHT1ACCELERATION,
        weight2acceleration=WEIGHT2ACCELERATION,
        weight1noise=WEIGHT1NOISE,
        # initial values
        position=rng.rand(N),
        noise1=rng.rand(N),
        acceleration1=rng.rand(N - 2),
        noise1abs=10 * np.ones(N),
        acceleration1abs=10 * np.ones(N - 2),
    )
    result = solve_repeatedly(solver, mu0=1.0, max_iter=100)
    outputs = solver.get_outputs()
    J_star = outputs["J"]
    position_l1l2_star = outputs["position"]
    noise1_star = outputs["noise1"]
    acceleration1_star = outputs["acceleration1"]
    print(f"  J* = {J_star:.6g}")
    assert result.status == tc.Status.SUCCESS

    # check: minimizing over the l1 variables leaves Huber functions of the position
    def huber(r: np.ndarray, w: float) -> np.ndarray:
        """``min_s (r - s)^2 + w |s|``, entry by entry."""
        return np.where(np.abs(r) <= w / 2, r**2, w * np.abs(r) - w**2 / 4)

    reduced = huber(this_measurement - position_l1l2_star, WEIGHT1NOISE).sum() + (
        WEIGHT2ACCELERATION
        * huber(second @ position_l1l2_star, WEIGHT1ACCELERATION / WEIGHT2ACCELERATION).sum()
    )
    print(f"  Huber cost at the position = {reduced:.6g} (>= J*, equal at the optimum)")

    describe_error(
        "l2 noise (measurement - position - noise1)",
        this_measurement - position_l1l2_star - noise1_star,
    )
    print(
        f"  l1 noise: {np.sum(np.abs(noise1_star) > 1e-3)} entries above 1e-3 "
        f"({len(k_outlier)} outliers)"
    )
    print(f"  l1 acceleration: {np.sum(np.abs(acceleration1_star) > 1e-3)} entries above 1e-3")
    describe_error(
        "l1-l2 estimation error (position - true position)", position_l1l2_star - true_position
    )
    error_l2 = np.abs(position_l2_star - true_position)
    error_l1l2 = np.abs(position_l1l2_star - true_position)
    print(
        f"  at the outliers: mean |error| l2 = {error_l2[k_outlier].mean():.4f}, "
        f"l1-l2 = {error_l1l2[k_outlier].mean():.4f}"
    )

if plots.enabled:
    plot_estimates(plots, position_l2_star, position_l1l2_star, noise1_star, acceleration1_star)
plots.finish()
