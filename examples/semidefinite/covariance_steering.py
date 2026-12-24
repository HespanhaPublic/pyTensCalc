"""Covariance steering by linear feedback, with matrix inequalities at every time step.

The system is a double integrator sampled every ``dt``, with a random initial state and noise::

    x(k+1) = A x(k) + B u(k) + w(k),    x(0) ~ N(0, S0),    w(k) ~ N(0, W)

The feedback ``u(k) = K(k) x(k)`` shapes the covariances ``S(k)`` of ``x(k)``, to minimize the
expected cost over a horizon ``T``::

    E[ sum_{k<T} x(k)'Q x(k) + u(k)'R u(k) + x(T)'Q x(T) ]
      = sum_{k<=T} trace(Q S(k)) + sum_{k<T} trace(R K(k) S(k) K(k)')

and, as an option (``--bound``), to keep every ``S(k)``, ``k >= 1``, below ``smax(k) I``.

**The semidefinite program.** The products of ``K`` and ``S`` are not linear. With ``U(k) = K(k)
S(k)`` and a bound ``Y(k)`` of ``K(k) S(k) K(k)'``, the problem becomes a semidefinite program
with, at every step ``k < T``, two matrix inequalities (Schur complements)::

    [ S(k+1) - W        A S(k) + B U(k) ]           [ Y(k)   U(k) ]
    [ (A S(k) + B U(k))'     S(k)       ]  >= 0,    [ U(k)'  S(k) ]  >= 0,

and a third one, ``S(k+1) <= smax(k) I``, with the bound. Each has the variables of one or two
consecutive steps, so the Newton matrix is block banded: the structure of an MPC whose stages each
carry a semidefinite constraint. At the solution the inequalities are tight, and ``S(k+1)`` is the
covariance of the closed loop with the gains ``K(k) = U(k) S(k)^-1``.

**The checks.** Without the bound, the gains and the cost are compared with those of the
finite-horizon LQR (Riccati recursion), the optimal linear feedback. With the bound, the script
checks that the covariances found are those of the closed loop with the gains found and that the
bound holds, and, when cvxpy is installed, compares the cost with cvxpy's.

**The bound** ``smax(k)`` is 1.02 times the largest eigenvalue of the covariances of a more
aggressive LQR (weight of the state times ``AGGRESSIVE``), which gives the strictly feasible start.
In the middle of the horizon it is below the LQR's covariances, and the bound is active there.

Run from the repository root with (the horizon ``T`` defaults to 20)::

    uv run python examples/semidefinite/covariance_steering.py [T] [--backend c] [--seed 0]
        [--bound] [--plot [FOLDER]] [--show]

With ``--plot``, it also saves two figures: the covariances over time, in space, and the standard
deviations with the bound (``examples/plotting.py``).

References:

- A. Hotz and R. E. Skelton, "Covariance control theory", International Journal of Control
  46(1):13-32, 1987 (DOI 10.1080/00207178708933880), where the state's covariance is what the
  feedback assigns.
- F. Liu, G. Rapakoulias and P. Tsiotras, "Optimal covariance steering for discrete-time linear
  stochastic systems", IEEE Transactions on Automatic Control 70(4):2289-2304, 2025 (DOI
  10.1109/TAC.2024.3472788), Section IV.B, for the finite horizon and its semidefinite program
  (there, with a given final covariance).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdp_common import OPTIONS, plotting, print_summary, solve

import pytenscalc as tc

NX = 2  # state size
NU = 1  # control size
DT = 0.2  # sampling time
SIGMA0 = np.diag([1.0, 0.5])  # covariance of the initial state
W_NOISE = np.diag([1e-3, 1e-2])  # covariance of the process noise
Q_WEIGHT = np.diag([1.0, 0.1])  # weight of the state
R_WEIGHT = np.array([[0.1]])  # weight of the control
START_MARGIN = 1e-2  # how far inside the matrix inequalities the start is
AGGRESSIVE = 16.0  # with the bound: factor of the weight of the state of the start's LQR


def system() -> tuple[np.ndarray, np.ndarray]:
    """The double integrator sampled every ``DT``.

    Returns:
        tuple[np.ndarray, np.ndarray]: ``A``, shape (NX, NX), and ``B``, shape (NX, NU).
    """
    A = np.array([[1.0, DT], [0.0, 1.0]])  # shape: (NX, NX)
    B = np.array([[DT**2 / 2], [DT]])  # shape: (NX, NU)
    return A, B


def lqr(A: np.ndarray, B: np.ndarray, T: int, scale: float = 1.0) -> tuple[list[np.ndarray], float]:
    """The finite-horizon LQR: the optimal gains and the optimal expected cost.

    Args:
        A (np.ndarray): the dynamics, shape (NX, NX).
        B (np.ndarray): the input matrix, shape (NX, NU).
        T (int): the horizon.
        scale (float): the factor of the weight of the state (1 for the problem's LQR).

    Returns:
        tuple[list[np.ndarray], float]: the gains ``K(0), ..., K(T-1)``, each shape (NU, NX), and
        the cost ``trace(P(0) S0) + sum_k trace(P(k+1) W)``.
    """
    P = scale * Q_WEIGHT  # P(T), shape: (NX, NX)
    gains = []
    noise_cost = 0.0
    for _ in range(T):
        noise_cost += float(np.trace(P @ W_NOISE))
        K = -np.linalg.solve(R_WEIGHT + B.T @ P @ B, B.T @ P @ A)  # shape: (NU, NX)
        P = scale * Q_WEIGHT + A.T @ P @ (A + B @ K)
        P = (P + P.T) / 2
        gains.append(K)
    gains.reverse()
    return gains, float(np.trace(P @ SIGMA0)) + noise_cost


def closed_loop(
    A: np.ndarray, B: np.ndarray, gains: list[np.ndarray], margin: float = 0.0
) -> list[np.ndarray]:
    """The covariances ``S(0), ..., S(T)`` of the closed loop with the given gains, each step's
    increased by ``margin`` times the identity (the start's, :func:`start`).

    Args:
        A (np.ndarray): the dynamics, shape (NX, NX).
        B (np.ndarray): the input matrix, shape (NX, NU).
        gains (list[np.ndarray]): the gains, each shape (NU, NX).
        margin (float): added to the covariance of the noise at every step.

    Returns:
        list[np.ndarray]: the covariances, each shape (NX, NX).
    """
    covariances = [SIGMA0]
    for K in gains:
        closed = A + B @ K  # shape: (NX, NX)
        covariances.append(closed @ covariances[-1] @ closed.T + W_NOISE + margin * np.eye(NX))
    return covariances


def build_solver(T: int, backend: str, bound: bool) -> type:
    """Generate the solver.

    Args:
        T (int): the horizon.
        backend (str): the code generator.
        bound (bool): whether every ``S(k+1)``, ``k < T``, must stay below ``smax(k) I``.

    Returns:
        type: the solver class.
    """
    rows, columns = np.tril_indices(NX)
    pattern = np.zeros((NX, NX), dtype=int)  # the free entries of a symmetric matrix
    pattern[rows, columns] = np.arange(rows.size)
    pattern[columns, rows] = np.arange(rows.size)
    s = tc.variable("s", rows.size, T)  # free entries of S(1), ..., S(T)
    U = tc.variable("U", NU, NX, T)  # U(0), ..., U(T-1)
    y = tc.variable("y", T)  # Y(0), ..., Y(T-1) (NU = 1)
    A = tc.variable("A", NX, NX)
    B = tc.variable("B", NX, NU)
    S0 = tc.variable("S0", NX, NX)
    W = tc.variable("W", NX, NX)
    Q = tc.variable("Q", NX, NX)
    R = tc.variable("R")
    smax = tc.variable("smax", T)
    S = [S0] + [tc.structured_from(pattern, s[:, k]) for k in range(T)]  # S(0), ..., S(T)
    constraints = []
    for k in range(T):
        AS_BU = A @ S[k] + B @ U[:, :, k]  # shape: (NX, NX)
        dynamics = tc.vstack([tc.hstack([S[k + 1] - W, AS_BU]), tc.hstack([AS_BU.T, S[k]])])
        effort = tc.vstack(
            [tc.hstack([tc.reshape(y[k], [1, 1]), U[:, :, k]]), tc.hstack([U[:, :, k].T, S[k]])]
        )
        constraints += [
            tc.matrix_ge(dynamics, tc.zeros(2 * NX, 2 * NX)),
            tc.matrix_ge(effort, tc.zeros(NU + NX, NU + NX)),
        ]
        if bound:
            constraints.append(tc.matrix_le(S[k + 1], smax[k] * tc.eye(NX, NX)))
    cost = sum(tc.trace(Q @ S[k]) for k in range(T + 1)) + R * tc.sum(y)
    return tc.optimize(
        objective=cost,
        variables=[s, U, y],
        constraints=constraints,
        parameters=[A, B, S0, W, Q, R] + ([smax] if bound else []),
        outputs={"s": s, "U": U, "cost": cost},
        options=OPTIONS,
        backend=backend,
        classname=f"sdp_covariance_steering_{T}_{bound:d}",
    )


def start(
    A: np.ndarray, B: np.ndarray, gains: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A strictly feasible start from given gains: the closed-loop covariances, each step's
    increased by ``START_MARGIN`` times the identity.

    Args:
        A (np.ndarray): the dynamics, shape (NX, NX).
        B (np.ndarray): the input matrix, shape (NX, NU).
        gains (list[np.ndarray]): the gains, each shape (NU, NX).

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: ``s``, shape (NX (NX + 1) / 2, T), ``U``,
        shape (NU, NX, T), and ``y``, shape (T,).
    """
    rows, columns = np.tril_indices(NX)
    covariances = closed_loop(A, B, gains, START_MARGIN)
    s = np.array([S[rows, columns] for S in covariances[1:]]).T  # shape: (NX (NX + 1) / 2, T)
    U = np.stack([K @ S for K, S in zip(gains, covariances)], axis=-1)  # shape: (NU, NX, T)
    y = np.array([(K @ S @ K.T)[0, 0] + START_MARGIN for K, S in zip(gains, covariances)])
    return s, U, y


def cvxpy_cost(A: np.ndarray, B: np.ndarray, T: int, smax: np.ndarray) -> float | None:
    """The optimal cost of the program with the bound, from cvxpy, or None without cvxpy.

    Args:
        A (np.ndarray): the dynamics, shape (NX, NX).
        B (np.ndarray): the input matrix, shape (NX, NU).
        T (int): the horizon.
        smax (np.ndarray): the bounds, shape (T,).

    Returns:
        float | None: the cost.
    """
    try:
        import cvxpy as cp
    except ImportError:
        return None
    S = [SIGMA0] + [cp.Variable((NX, NX), symmetric=True) for _ in range(T)]
    U = [cp.Variable((NU, NX)) for _ in range(T)]
    Y = [cp.Variable((NU, NU), symmetric=True) for _ in range(T)]
    constraints = []
    for k in range(T):
        AS_BU = A @ S[k] + B @ U[k]
        constraints += [
            cp.bmat([[S[k + 1] - W_NOISE, AS_BU], [AS_BU.T, S[k]]]) >> 0,
            cp.bmat([[Y[k], U[k]], [U[k].T, S[k]]]) >> 0,
            smax[k] * np.eye(NX) - S[k + 1] >> 0,
        ]
    cost = sum(cp.trace(Q_WEIGHT @ S[k]) for k in range(T + 1))
    cost += sum(cp.trace(R_WEIGHT @ Y[k]) for k in range(T))
    problem = cp.Problem(cp.Minimize(cost), constraints)
    problem.solve(solver=cp.CLARABEL)
    return float(problem.value)


def example(
    T: int = 20,
    backend: str = "c",
    seed: int = 0,
    bound: bool = False,
    plots: plotting.Plots | None = None,
) -> dict[str, Any]:
    """Solve over a horizon ``T`` and check the solution.

    Args:
        T (int): the horizon.
        backend (str): the code generator.
        seed (int): unused (the data are fixed); kept for the command line of the examples.
        bound (bool): whether every ``S(k+1)``, ``k < T``, must stay below ``smax(k) I``.
        plots (plotting.Plots | None): the figures to save; ``None`` for no figures.

    Returns:
        dict[str, Any]: the summary: Newton steps, solve time, the cost and the errors.
    """
    A, B = system()
    lqr_gains, lqr_cost = lqr(A, B, T)
    if bound:
        # the start: a more aggressive LQR, whose covariances (with the start's margin) set smax
        gains, _ = lqr(A, B, T, AGGRESSIVE)
        s0, U0, y0 = start(A, B, gains)
        covariances = closed_loop(A, B, gains, START_MARGIN)
        smax = 1.02 * np.array([np.linalg.eigvalsh(S)[-1] for S in covariances[1:]])  # shape: (T,)
    else:
        s0, U0, y0 = start(A, B, lqr_gains)
    Solver = build_solver(T, backend, bound)
    solver = Solver()
    solver.set(A=A, B=B, S0=SIGMA0, W=W_NOISE, Q=Q_WEIGHT, R=R_WEIGHT[0, 0], s=s0, U=U0, y=y0)
    if bound:
        solver.set(smax=smax)
    result, outputs, elapsed = solve(solver)
    rows, columns = np.tril_indices(NX)
    covariances = [SIGMA0]
    for k in range(T):
        S = np.zeros((NX, NX))
        S[rows, columns] = outputs["s"][:, k]
        S[columns, rows] = outputs["s"][:, k]
        covariances.append(S)
    gains = [outputs["U"][:, :, k] @ np.linalg.inv(covariances[k]) for k in range(T)]
    exact = closed_loop(A, B, gains)  # the covariances of the gains found
    summary: dict[str, Any] = {
        "Newton steps": result.iterations,
        "solve time (ms)": 1e3 * elapsed,
        "matrix inequalities": (3 if bound else 2) * T,
        "cost": float(outputs["cost"]),
        "error of the closed-loop covariances": float(
            max(np.abs(S - E).max() for S, E in zip(covariances, exact))
        ),
    }
    if bound:
        lqr_covariances = closed_loop(A, B, lqr_gains)
        summary["steps where the LQR exceeds the bound"] = sum(
            np.linalg.eigvalsh(S)[-1] > b for S, b in zip(lqr_covariances[1:], smax)
        )
        summary["largest eigenvalue of S(k+1) - smax(k) I"] = float(
            max(np.linalg.eigvalsh(S)[-1] - b for S, b in zip(exact[1:], smax))
        )
        summary["cost above the LQR's"] = float(outputs["cost"]) - lqr_cost
        reference = cvxpy_cost(A, B, T, smax)
        if reference is not None:
            summary["relative error of the cost (cvxpy)"] = abs(
                float(outputs["cost"]) - reference
            ) / abs(reference)
    else:
        summary["relative error of the cost (LQR)"] = abs(float(outputs["cost"]) - lqr_cost) / (
            lqr_cost
        )
        summary["error of the gains (LQR)"] = float(
            max(np.abs(K - L).max() for K, L in zip(gains, lqr_gains))
        )
    if plots is not None and plots.enabled:
        plot(plots, exact, closed_loop(A, B, lqr_gains), smax if bound else None)
    return summary


def plot(
    plots: plotting.Plots,
    covariances: list[np.ndarray],
    lqr_covariances: list[np.ndarray],
    smax: np.ndarray | None,
) -> None:
    """The covariances as ellipses along the time, and the standard deviations over time.

    Args:
        plots (plotting.Plots): where the figures go.
        covariances (list[np.ndarray]): those of the closed loop found, ``S(0), ..., S(T)``.
        lqr_covariances (list[np.ndarray]): those of the LQR.
        smax (np.ndarray | None): the bounds of ``S(1), ..., S(T)``, shape (T,), if any.
    """
    t = DT * np.arange(len(covariances))  # shape: (T + 1,)
    angle = np.linspace(0, 2 * np.pi, 61)
    circle = np.array([np.cos(angle), np.sin(angle)])  # shape: (2, 61)
    figure = plots.figure(figsize=(8, 5.5))
    axis = figure.add_subplot(projection="3d")
    for k, S in enumerate(covariances):
        ellipse = np.linalg.cholesky(S) @ circle  # one standard deviation, shape: (2, 61)
        axis.plot(np.full(61, t[k]), *ellipse, color="C0", label="" if k else "one std. deviation")
        if smax is not None and k:
            limit = np.sqrt(smax[k - 1]) * circle  # shape: (2, 61)
            axis.plot(
                np.full(61, t[k]),
                *limit,
                ":",
                color="C3",
                linewidth=1,
                label="" if k > 1 else "bound",
            )
    axis.set_xlabel("t", labelpad=12)
    axis.set_ylabel("position", labelpad=8)
    axis.set_zlabel("velocity")
    axis.locator_params(axis="y", nbins=4)
    axis.locator_params(axis="z", nbins=4)
    axis.set_title("Covariance of the state")
    axis.set_box_aspect((2.5, 1, 1))
    axis.legend(loc="upper right")
    plots.save(figure, "covariances")

    figure, axes = plots.subplots(3, 1, sharex=True, figsize=(7, 7))
    for S, style, color, label in (
        (np.array(lqr_covariances), ".--", "0.6", "LQR"),
        (np.array(covariances), ".-", "C0", "solution"),
    ):  # shape: (T + 1, NX, NX)
        axes[0].plot(t, np.sqrt(S[:, 0, 0]), style, color=color, label=label)
        axes[1].plot(t, np.sqrt(S[:, 1, 1]), style, color=color, label=label)
        axes[2].plot(t, np.linalg.eigvalsh(S)[:, -1], style, color=color, label=label)
    if smax is not None:
        axes[2].plot(t[1:], smax, ":", color="C3", label="bound")
    axes[0].set_ylabel("std. deviation\nof the position")
    axes[1].set_ylabel("std. deviation\nof the velocity")
    axes[2].set_ylabel("largest eigenvalue\nof the covariance")
    axes[2].set_xlabel("t")
    for axis in axes:
        axis.legend(loc="best")
        axis.grid(True)
    plots.save(figure, "standard_deviations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("size", nargs="?", type=int, default=20, help="the horizon T")
    parser.add_argument("--backend", default="c", help="code generator (default c)")
    parser.add_argument("--seed", type=int, default=0, help="unused (the data are fixed)")
    parser.add_argument("--bound", action="store_true", help="keep every S(k) below smax(k) I")
    plotting.add_arguments(parser)
    arguments = parser.parse_args()
    print("Covariance steering with one matrix inequality per step")
    plots = plotting.Plots("covariance_steering", arguments.plot, arguments.show)
    print_summary(
        example(arguments.size, arguments.backend, arguments.seed, arguments.bound, plots)
    )
    plots.finish()
