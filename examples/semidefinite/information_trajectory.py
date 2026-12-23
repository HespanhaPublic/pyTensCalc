"""A trajectory that collects information on the position of an emitter, keeping its Cramér-Rao
bound below a threshold at every step: an MPC with one matrix inequality per time step.

After Kirchner, Grimsman, Hespanha and Marden, "Trajectories for the Optimal Collection of
Information" (IEEE Aerospace Conference, 2023): an aircraft flies at a constant speed ``v`` and
altitude ``h``, with a bounded turn rate (a Dubins vehicle), and measures the Doppler shift (here
the range rate) of an emitter on the ground at the unknown position ``theta``, with a prior
``theta ~ N(theta_bar, upsilon^2 I)``. Each measurement, of standard deviation ``sigma``, adds to
the Fisher information matrix of ``theta`` the matrix ``Q(x) = g g' / sigma^2``, with ``g`` the
gradient of the range rate with respect to ``theta`` at ``theta_bar`` (the paper also adds a
second-order term of the expectation over the prior, left out here). Over a horizon of ``T``
steps of ``dt`` (one measurement per step, forward Euler for the vehicle)::

    max  log det F(T-1) - lambda_u sum_k u(k)^2
    s.t. X(k+1) = X(k) + dt v cos psi(k),  Y(k+1) = Y(k) + dt v sin psi(k),
         psi(k+1) = psi(k) + dt u(k),  |u(k)| <= omega_max,
         F(k+1) = F(k) + Q(x(k+1)),
         F(k) >= gamma(k) I,  k = 1, ..., T-1,

The last line keeps the Cramér-Rao bound ``F(k)^-1`` below ``I / gamma(k)`` at every step: one
2 x 2 matrix inequality per step, on the variables of that step (``F`` is a state of the MPC). The
paper maximizes the information at the end only, by Hamilton-Jacobi equations; the thresholds
along the way, and the turning penalty, are this example's. The problem is not convex: the solver
finds a local optimum from its start. It converges from 20 to 120 steps; at 10 and 15 it reaches a
saddle point (gradient and gap at zero, but the Hessian with the wrong inertia), which it does not
accept, and wanders from there without converging; at 240 (almost four circles) it does not
converge in 200 Newton steps either.

The variables are scaled to be of order one: positions in km, the information in units of the
prior's (``upsilon^2 F``) and turn rates as fractions of ``omega_max``.

The start is a circle at 80% of the largest turn rate, strictly feasible, and ``gamma(k)`` is half
of the smallest eigenvalue of the start's ``F(k)``. Checked by recomputing, with numpy, the
trajectory from the controls found and its Fisher information matrices (the equality
constraints), the thresholds and the bounds on the turn rate, and by the gain in ``log det``
over the start.

Run from the repository root with (the horizon ``T`` defaults to 60)::

    uv run python examples/semidefinite/information_trajectory.py [T] [--backend c] [--seed 0]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdp_common import OPTIONS, run, solve

import pytenscalc as tc

DT = 2.0  # sampling time (s)
SPEED = 50.0  # speed v (m/s)
ALTITUDE = 1000.0  # altitude h (m)
OMEGA_MAX = 0.05  # largest turn rate (rad/s), as in the paper
UPSILON = 10.0  # standard deviation of the prior of theta (m), as in the paper
SIGMA = 0.5  # standard deviation of a range-rate measurement (m/s)
LAMBDA_U = 100.0  # weight of the turn rate
X_INIT = np.array([50.0, -36.6, -np.pi])  # initial X, Y (m) and heading (rad), as in the paper
THETA_BAR = np.zeros(2)  # mean of the prior of theta (m)
START_TURN = 0.8  # the start circles at this fraction of the largest turn rate
THRESHOLD_FRACTION = 0.5  # gamma(k) is this fraction of the start's smallest eigenvalue


def information(X: Any, Y: Any, psi: Any, theta: Any, lib: Any) -> tuple[Any, Any, Any]:
    """The free entries of ``Q(x)`` (lower triangle, row-major): those of the Fisher information
    of one range-rate measurement.

    Args:
        X (Any): the abscissas of the vehicle (an expression or an array).
        Y (Any): the ordinates, the same shape.
        psi (Any): the headings, the same shape.
        theta (Any): the emitter's position at which the gradient is taken, shape (2,).
        lib (Any): ``tc`` or ``np``, for ``cos``, ``sin`` and ``sqrt``.

    Returns:
        tuple[Any, Any, Any]: ``Q11``, ``Q21`` and ``Q22``, the shape of ``X``.
    """
    rx = X - theta[0]
    ry = Y - theta[1]
    rho = lib.sqrt(rx**2 + ry**2 + ALTITUDE**2)  # distance to the emitter
    vx = SPEED * lib.cos(psi)
    vy = SPEED * lib.sin(psi)
    range_rate = (vx * rx + vy * ry) / rho
    gx = (vx - range_rate * rx / rho) / rho  # minus the gradient with respect to theta
    gy = (vy - range_rate * ry / rho) / rho
    return gx**2 / SIGMA**2, gx * gy / SIGMA**2, gy**2 / SIGMA**2


def build(T: int, backend: str) -> type:
    """Generate the solver.

    Args:
        T (int): the horizon, in steps.
        backend (str): the code generator.

    Returns:
        type: the solver class.
    """
    x = tc.variable("x", 3, T)  # X, Y (km) and psi at the steps 0, ..., T-1
    w = tc.variable("w", T - 1)  # the turn rates over omega_max
    f = tc.variable("f", 3, T)  # free entries of upsilon^2 F(0), ..., upsilon^2 F(T-1)
    x_init = tc.variable("x_init", 3)
    f_init = tc.variable("f_init", 3)  # upsilon^2 F(0): the prior's and the first measurement's
    theta_bar = tc.variable("theta_bar", 2)  # (m)
    gamma = tc.variable("gamma", T)  # the thresholds, times upsilon^2
    q11, q21, q22 = information(1e3 * x[0, 1:], 1e3 * x[1, 1:], x[2, 1:], theta_bar, tc)
    step = DT * SPEED / 1e3  # distance per step (km)
    constraints = [
        x[:, 0] == x_init,
        x[0, 1:] == x[0, :-1] + step * tc.cos(x[2, :-1]),
        x[1, 1:] == x[1, :-1] + step * tc.sin(x[2, :-1]),
        x[2, 1:] == x[2, :-1] + DT * OMEGA_MAX * w,
        w <= 1,
        w >= -1,
        f[:, 0] == f_init,
        f[:, 1:] == f[:, :-1] + UPSILON**2 * tc.vstack([q11, q21, q22]),
    ]
    pattern = np.array([[0, 1], [1, 2]])  # the free entries of a symmetric 2 x 2 matrix
    F = [tc.structured_from(pattern, f[:, k]) for k in range(T)]
    constraints += [tc.matrix_ge(F[k], gamma[k] * tc.eye(2, 2)) for k in range(1, T)]
    log_det = tc.log(F[-1][0, 0] * F[-1][1, 1] - F[-1][1, 0] ** 2) - 4 * np.log(UPSILON)
    objective = -log_det + LAMBDA_U * OMEGA_MAX**2 * tc.sum(w**2)
    return tc.optimize(
        objective=objective,
        variables=[w, x, f],
        constraints=constraints,
        parameters=[x_init, f_init, theta_bar, gamma],
        outputs={"x": x, "w": w, "f": f, "log_det": log_det},
        options=OPTIONS,
        backend=backend,
        classname=f"sdp_information_trajectory_{T}",
    )


def simulate(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The trajectory and the Fisher information matrices of given turn rates, with numpy.

    Args:
        u (np.ndarray): the turn rates, shape (T-1,).

    Returns:
        tuple[np.ndarray, np.ndarray]: ``x``, shape (3, T), and the free entries ``f`` of
        ``F(0), ..., F(T-1)``, shape (3, T).
    """
    T = u.size + 1
    x = np.zeros((3, T))
    x[:, 0] = X_INIT
    for k in range(T - 1):
        x[:, k + 1] = x[:, k] + DT * np.array(
            [SPEED * np.cos(x[2, k]), SPEED * np.sin(x[2, k]), u[k]]
        )
    q = np.array(information(x[0], x[1], x[2], THETA_BAR, np))  # shape: (3, T)
    prior = np.array([1.0, 0.0, 1.0]) / UPSILON**2
    f = prior[:, None] + np.cumsum(q, axis=1)  # shape: (3, T)
    return x, f


def smallest_eigenvalues(f: np.ndarray) -> np.ndarray:
    """The smallest eigenvalue of each symmetric 2 x 2 matrix given by its free entries.

    Args:
        f (np.ndarray): the free entries ``(F11, F21, F22)``, shape (3, T).

    Returns:
        np.ndarray: the eigenvalues, shape (T,).
    """
    mean = (f[0] + f[2]) / 2
    radius = np.sqrt(((f[0] - f[2]) / 2) ** 2 + f[1] ** 2)
    return mean - radius


def example(T: int = 60, backend: str = "c", seed: int = 0) -> dict[str, Any]:
    """Solve over a horizon of ``T`` steps and check the solution.

    Args:
        T (int): the horizon, in steps.
        backend (str): the code generator.
        seed (int): unused (the data are fixed); kept for the command line of the examples.

    Returns:
        dict[str, Any]: the summary: Newton steps, solve time, the information and the errors.
    """
    u0 = np.full(T - 1, START_TURN * OMEGA_MAX)  # shape: (T-1,)
    x0, f0 = simulate(u0)
    gamma = THRESHOLD_FRACTION * smallest_eigenvalues(f0)  # shape: (T,)
    solver = build(T, backend)()
    scale = np.array([[1e-3], [1e-3], [1.0]])  # m to km
    solver.set(
        x_init=scale[:, 0] * X_INIT,
        f_init=UPSILON**2 * f0[:, 0],
        theta_bar=THETA_BAR,
        gamma=UPSILON**2 * gamma,
        w=u0 / OMEGA_MAX,
        x=scale * x0,
        f=UPSILON**2 * f0,
    )
    result, outputs, elapsed = solve(solver, max_iter=200)
    u = OMEGA_MAX * outputs["w"]  # shape: (T-1,)
    x, f = simulate(u)
    margins = smallest_eigenvalues(f)[1:] - gamma[1:]
    return {
        "Newton steps": result.iterations,
        "solve time (ms)": 1e3 * elapsed,
        "matrix inequalities": T - 1,
        "log det F(T-1), start": float(np.log(f0[0, -1] * f0[2, -1] - f0[1, -1] ** 2)),
        "log det F(T-1)": float(outputs["log_det"]),
        "active thresholds": int(np.sum(margins < 1e-4 * gamma[1:])),
        "smallest margin of the thresholds": float(margins.min()),
        "largest turn rate / omega_max": float(np.abs(outputs["w"]).max()),
        "error of the trajectory (m)": float(np.abs(outputs["x"] / scale - x).max()),
        "relative error of the information": float(
            np.abs(outputs["f"] / UPSILON**2 - f).max() / f.max()
        ),
    }


if __name__ == "__main__":
    run("Trajectory that collects information, with a Cramér-Rao bound per step", example, 60)
