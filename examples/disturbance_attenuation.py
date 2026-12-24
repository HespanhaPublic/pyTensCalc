"""Disturbance attenuation for linear systems, with the min-max solver.

These are the numerical examples of section VII of D. Mannini, J. P. Hespanha and J. B. Rawlings,
"Disturbance Attenuation for Linear Systems: Optimal Solutions and Nonlinear Control", IEEE
Transactions on Automatic Control, 2025 (DOI 10.1109/TAC.2025.3584708), "the paper" below.

**The problem.** A linear system has the control ``u``, which is the feedback with the H-infinity
gain ``K`` (fixed) plus a correction ``v``, and the disturbance ``w``::

    x(i+1) = A x(i) + B u(i) + w(i),    u(i) = K x(i) + v(i)

    V_N(x0; v, w) = sum_{i=0}^{N-1} (x(i)' Q x(i) + u(i)' R u(i)) / 2 + x(N)' Pf x(N) / 2

The controller chooses ``v = (v(0), ..., v(N-1))`` first, and the disturbance ``w = (w(0), ...,
w(N-1))`` then, with a bounded energy (problem (12) of the paper)::

    min_v max_w V_N(x0; v, w) / alpha    subject to  |w|^2 = alpha

The paper has the bound ``|w|^2 <= alpha``, which is active at the solution (its Proposition 8);
the equality gives the same solutions in about a third of the Newton steps. In the solver, the
states ``x(1), ..., x(N)`` are variables of the maximizer, and the dynamics are its equality
constraints, which depend on ``v``.

**The two regions of initial states** (the paper's section VI):

- In ``XNL``, the optimal ``v`` is a nonlinear function of ``x0``, and the min-max solution is a
  saddle point. The solver finds it: its controls match the paper's Algorithm 1 to about 1e-6 (and,
  for ``N = 2``, a brute-force min-max over ``v`` with the maximum over the circle
  ``|w|^2 = alpha``).

- In ``XL``, around 0, the optimal control is ``u = K x0`` (``v = 0``, the paper's Proposition 15),
  but the min-max solution is a Stackelberg equilibrium that is not a stationary point, because the
  disturbance's best response is not unique. No solver of the first-order conditions can find it.

**What the script does in** ``XL``. There, the solver does not converge, or converges to a
stationary point that is not a local min-max: its cost is lower, and its disturbance is not a
maximum. The inertia check (``check_inertia``, on by default) reports such a point as
``WRONG_INERTIA``, and ``pytenscalc.debugging.describe_second_order`` shows the disturbance's
direction of positive curvature. That check tests local conditions only, so the script also

- computes the global maximum against the solver's controls (:func:`worst_disturbance`, a
  trust-region subproblem);
- tries several starts (:func:`solve`);
- where none gives a min-max solution, applies the paper's result, ``v = 0``.

**What it prints.** The script computes ``K`` for scalar systems (the gain that minimizes the
H-infinity norm from ``w`` to ``z = [Q^(1/2) x; R^(1/2) u] / sqrt(2)``). Its parts are:

- ``alpha``: the control at ``x0 = 4`` as a function of ``alpha``, with the region (the paper's
  Fig. 4), for system (13): ``A = B = Q = R = 1``, ``N = 2``, ``Pf = 2``.

- ``gap``, for the same system: the duality gap between problem (12) and its dual ``max_w min_v``
  (Fig. 3), and the cost of ``u = K x0`` minus that of the optimal control (Fig. 6). The min-max
  solver solves the dual with the roles exchanged; its solutions are stationary in both regions.
  The paper's figures show twice these values, with the same shapes (the gap at ``x0 = 0`` is about
  1.15 in Fig. 3, 0.59 here): likely costs without the factor 1/2.

- ``gain``: the gain ``u / x0`` as a function of ``x0`` (Fig. 5) for ``A = 0.5``, ``Q = 0.2``,
  ``N = 1500``, ``Pf = 0.4``, where ``XL = {0}``.

- ``closed-loop``: the receding-horizon closed loops of systems (13) and (14) (``A = 0.5``, ``Q =
  0.4``, ``N = 10``, ``Pf = 0.65``) from ``x0 = 5``, against ``u = K x`` (Figs. 8 and 9). The
  disturbance is the worst one of problem (12) (the maximizer's ``w(0)``) outside ``XL``, and
  random in ``[-1, 1]`` inside, with the same draws for both loops. The script prints the decrease
  of the time-averaged stage cost.

**Differences from the paper.**

- For system (13), the decrease is transient, as in the paper: 21% at the first step, under 1%
  after 1000. For system (14), it starts as in the paper (30%) but falls to about 1% after 1000
  steps, where the paper finds a persistent 8%: the paper does not say how its random draws and the
  controller's region were chosen.

- For system (13), the paper's text gives ``XL = {|x0| <= sqrt(3)}``. With ``K = -1`` (the
  H-infinity gain), both Algorithm 1 and the brute-force min-max give ``|x0| <= 4 / sqrt(5) =
  1.789``, as the paper's Fig. 3 shows. For system (14), they give ``|x0| <= 0.8329`` (the paper:
  ``sqrt(0.69) = 0.8307``).

Run from the repository root with::

    uv run python examples/disturbance_attenuation.py [alpha] [gap] [gain] [closed-loop]
        [--steps STEPS] [--backend BACKEND] [--plot [FOLDER]] [--show]

By default it runs all the parts, with closed loops of 2000 steps (the paper's 12000 with ``--steps
12000``), on the ``c`` backend, in about 10 minutes. With ``--plot``, it also saves the paper's
Figs. 3 to 6, 8 and 9 as PNG files (``examples/plotting.py``; matplotlib, from the dependency group
``examples``).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import plotting
import scipy.optimize

import pytenscalc as tc

ALPHA = 1.0  # the disturbance bound of the paper's examples


@dataclass
class System:
    """A scalar system of the paper and its horizon.

    Attributes:
        A (float): the dynamics.
        B (float): the input gain.
        Q (float): the state's weight.
        R (float): the input's weight.
        Pf (float): the terminal weight.
        N (int): the horizon.
    """

    A: float
    B: float
    Q: float
    R: float
    Pf: float
    N: int

    @property
    def gain(self) -> float:
        """The H-infinity gain ``K``: minimizes the peak over frequency of ``|z| / |w|`` for
        ``x+ = (A + B K) x + w``, ``z = [Q^(1/2) x; R^(1/2) K x] / sqrt(2)``; for a scalar system,
        ``(Q + R K^2) / 2 / (1 - |A + B K|)^2``."""

        def squared_norm(K: float) -> float:
            closed = self.A + self.B * K
            return (self.Q + self.R * K**2) / 2 / (1 - abs(closed)) ** 2

        bounds = sorted(((-1 - self.A) / self.B, (1 - self.A) / self.B))
        result = scipy.optimize.minimize_scalar(
            squared_norm, bounds=bounds, method="bounded", options={"xatol": 1e-12}
        )
        return float(result.x)


SYSTEM_13 = System(A=1.0, B=1.0, Q=1.0, R=1.0, Pf=2.0, N=2)  # the paper's (13)
SYSTEM_14 = System(A=0.5, B=1.0, Q=0.4, R=1.0, Pf=0.65, N=10)  # the paper's (14)
SYSTEM_B = System(A=0.5, B=1.0, Q=0.2, R=1.0, Pf=0.4, N=1500)  # section VII.B


def build_solver(
    system: System, backend: str = "c", dual: bool = False, cache: bool = True
) -> type:
    """The min-max solver of problem (12), or of its dual ``max_w min_v`` (``dual``).

    Args:
        system (System): the system and its horizon.
        backend (str): the backend.
        dual (bool): solve ``min_w max_v -V_N / alpha`` (the dual problem) instead.
        cache (bool): load the solver from the cache of generated solvers when it is there.

    Returns:
        type: the solver class, with the parameters ``x0`` and ``alpha``, the variables ``v``,
        ``w`` and ``x`` (the states ``x(1), ..., x(N)``), and the outputs ``v``, ``w``, ``x`` and
        ``cost`` (``V_N``).
    """
    N, K = system.N, system.gain
    x0 = tc.variable("x0")
    alpha = tc.variable("alpha")
    v = tc.variable("v", N)
    w = tc.variable("w", N)
    x = tc.variable("x", N)  # x(1), ..., x(N)
    previous = tc.concatenate([x0.reshape(1), x[:-1]], axis=0)  # x(0), ..., x(N-1); shape: (N,)
    u = K * previous + v  # shape: (N,)
    cost = (
        system.Q * (x0 * x0 + tc.sum_squares(x[:-1]))
        + system.R * tc.sum_squares(u)
        + system.Pf * x[-1] * x[-1]
    ) / 2
    dynamics = x == system.A * previous + system.B * u + w
    bound = tc.sum_squares(w) == alpha
    name = (
        f"attenuation_{system.N}_{str(system.A).replace('.', '')}_{str(system.Q).replace('.', '')}"
    )
    common = {
        "parameters": [x0, alpha],
        "outputs": {"v": v, "w": w, "x": x, "cost": cost},
        "options": tc.MinmaxOptions(verbose_level=0, check_inertia=True),
        "backend": backend,
        "cache": cache,
    }
    if dual:  # the disturbance first, then the control (and the states)
        return tc.minmax(
            -cost / alpha, [w], [v, x], min_constraints=[bound], max_constraints=[dynamics],
            classname=name + "_dual", **common,
        )  # fmt: skip
    return tc.minmax(
        cost / alpha, [v], [w, x], max_constraints=[dynamics, bound],
        classname=name, **common,
    )  # fmt: skip


@dataclass
class Solution:
    """A solution of problem (12) (or of its dual).

    Attributes:
        v (np.ndarray): the controls added to ``K x``. shape: (N,)
        w (np.ndarray): the disturbances. shape: (N,)
        cost (float): ``V_N``.
        reason (tc.ExitReason): why the solver stopped (``WRONG_INERTIA`` in ``XL``).
        iterations (int): the Newton steps.
        verified (bool): the disturbance is the global maximum against ``v``
            (:func:`worst_disturbance`): a min-max solution, not only a local saddle.
    """

    v: np.ndarray
    w: np.ndarray
    cost: float
    reason: tc.ExitReason
    iterations: int
    verified: bool = False

    @property
    def success(self) -> bool:
        """Whether the solver found a local min-max."""
        return self.reason == tc.ExitReason.SUCCESS


# the starts of the disturbance: w(i) proportional to ratio^i, on the sphere |w|^2 = alpha
START_RATIOS = (1.0, 0.99, 0.9, 0.6)


def _solve_from(solver: object, system: System, x0: float, alpha: float, w: np.ndarray) -> Solution:
    """One solve from ``v = 0``, the disturbance ``w`` and the states they give."""
    N = system.N
    v = np.zeros(N)  # shape: (N,)
    x, state = np.zeros(N), x0  # the states of this start; shape: (N,)
    for i in range(N):
        state = system.A * state + system.B * (system.gain * state + v[i]) + w[i]
        x[i] = state
    solver.set(x0=x0, alpha=alpha, v=v, w=w, x=x)
    result = solver.solve(max_iter=100)
    outputs = solver.get_outputs()
    return Solution(
        np.asarray(outputs["v"]), np.asarray(outputs["w"]), float(outputs["cost"]),
        result.reason, int(result.iterations),
    )  # fmt: skip


def solve(
    solver: object, system: System, x0: float, alpha: float = ALPHA, dual: bool = False
) -> Solution:
    """Solve from ``v = 0`` and disturbances on the sphere ``|w|^2 = alpha``, with ``w(i)``
    proportional to ``ratio^i`` for each ratio of ``START_RATIOS`` (all entries equal first), with
    the sign of ``x0`` (pushing the state away from 0), then with the opposite sign. The
    disturbance's problem has several stationary points on the sphere: a start can end at one that
    is not a maximum (``check_inertia`` reports it: ``WRONG_INERTIA``), or fail to converge (with
    ``N = 1500``, all entries equal at ``x0 = 3``, decaying ones at ``x0 = 0.1``).

    Args:
        solver (object): an instance of a class of :func:`build_solver`.
        system (System): its system.
        x0 (float): the initial state.
        alpha (float): the disturbance bound.
        dual (bool): the solver is of the dual problem: try every start and keep the largest
            cost of the successful solves (the maximum over ``w``).

    Returns:
        Solution: the first successful solve whose disturbance is the global maximum against its
        controls (``verified``; with ``dual``, the successful solve with the largest cost), or,
        when there is none, the last that reported ``WRONG_INERTIA`` or did not converge.
    """
    side = np.sign(x0) or 1.0
    profiles = [ratio ** np.arange(system.N) for ratio in START_RATIOS]  # shape: (N,) each
    starts = [side * np.sqrt(alpha) * p / np.linalg.norm(p) for p in profiles]
    starts += [-w for w in starts]
    solutions = []
    for w in starts:
        solution = _solve_from(solver, system, x0, alpha, w)
        if solution.success and not dual:
            _, worst = worst_disturbance(system, x0, solution.v, alpha)
            solution.verified = solution.cost >= worst - 1e-5 * (1 + abs(worst))
            if solution.verified:
                return solution
        solutions.append(solution)
    if not dual:  # no min-max solution found: XL
        wrong = [solution for solution in solutions if not solution.success]
        return (wrong or solutions)[-1]
    successful = [solution for solution in solutions if solution.success]
    if successful:
        return max(successful, key=lambda solution: solution.cost)
    wrong = [solution for solution in solutions if solution.reason == tc.ExitReason.WRONG_INERTIA]
    return (wrong or solutions)[-1]


def control(solver: object, system: System, x0: float, alpha: float = ALPHA) -> tuple:
    """The optimal control ``u(0) = K x0 + v(0)``: from the solver in ``XNL``; ``K x0`` (``v = 0``,
    the paper's Proposition 15, exact when ``Pf`` is the H-infinity Riccati solution) when no start
    gives a min-max solution (``XL``: the solver reports ``WRONG_INERTIA`` or does not converge).

    Returns:
        tuple: the control (float), the region (``"XL"`` or ``"XNL"``) and the solution.
    """
    solution = solve(solver, system, x0, alpha)
    if not solution.verified:
        return system.gain * x0, "XL", solution
    return system.gain * x0 + float(solution.v[0]), "XNL", solution


def worst_disturbance(
    system: System, x0: float, v: np.ndarray | None = None, alpha: float = ALPHA
) -> tuple:
    """The worst disturbance against the controls ``v`` (default 0: ``u = K x``) and its cost:
    ``max_w V_N(x0; v, w)`` subject to ``|w|^2 = alpha``, a trust-region subproblem, solved
    globally from the eigenvalues. It tells a min-max solution from a local saddle whose
    disturbance is a local, not global, maximum.

    Args:
        system (System): the system and its horizon.
        x0 (float): the initial state.
        v (np.ndarray | None): the controls added to ``K x``. shape: (N,)
        alpha (float): the disturbance bound.

    Returns:
        tuple: the disturbance (np.ndarray, shape: (N,)) and its cost (float).
    """
    N, K, B = system.N, system.gain, system.B
    closed = system.A + B * K
    # x(1..N) = p x0 + Gx (B v + w); u(0..N-1) = K (x(0..N-1)) + v
    powers = closed ** np.arange(N + 1)  # shape: (N + 1,)
    Gx = np.zeros((N, N))  # x(i + 1) = sum_{j <= i} closed^(i-j) (B v(j) + w(j)); shape: (N, N)
    for i in range(N):
        Gx[i, : i + 1] = powers[i::-1]
    shifted = np.vstack([np.zeros((1, N)), Gx[:-1]])  # x(0..N-1) from (B v + w); shape: (N, N)
    G = np.vstack([Gx, K * shifted])  # z = (x(1..N), u(0..N-1)) from w; shape: (2N, N)
    Gv = np.vstack([B * Gx, K * B * shifted + np.eye(N)])  # z from v; shape: (2N, N)
    a = np.concatenate([powers[1:], K * powers[:-1]]) * x0  # shape: (2N,)
    if v is not None:
        a = a + Gv @ v
    D = np.diag([system.Q] * (N - 1) + [system.Pf] + [system.R] * N)  # shape: (2N, 2N)
    H, g = G.T @ D @ G, G.T @ D @ a  # cost = (a'Da + 2 g'w + w'Hw) / 2 + Q x0^2 / 2
    eigenvalues, vectors = np.linalg.eigh(H)
    projections = vectors.T @ g

    def radius(lam: float) -> float:  # |w(lam)|^2 - alpha, w(lam) = (lam I - H)^-1 g
        return float(np.sum((projections / (lam - eigenvalues)) ** 2) - alpha)

    top = eigenvalues[-1]
    gaps = top - eigenvalues  # shape: (N,)
    others = gaps > 1e-12 * max(abs(top), 1.0)
    lower = top + 1e-12 * max(abs(top), 1.0)
    if radius(lower) <= 0:  # the hard case (XL): lam = top, completed along the top eigenvector
        w = vectors[:, others] @ (projections[others] / gaps[others])  # shape: (N,)
        side = np.sign(projections[-1]) or 1.0
        w = w + side * np.sqrt(max(alpha - w @ w, 0.0)) * vectors[:, -1]
    else:
        upper = top + 1.0
        while radius(upper) > 0:
            upper = top + 2 * (upper - top)
        lam = scipy.optimize.brentq(radius, lower, upper, xtol=1e-14)
        w = vectors @ (projections / (lam - eigenvalues))  # shape: (N,)
    cost = (a @ D @ a + 2 * g @ w + w @ H @ w + system.Q * x0**2) / 2
    return w, float(cost)


def xl_boundary(solver: object, system: System, alpha: float = ALPHA) -> float:
    """The largest ``x0 > 0`` in ``XL`` (bisection on the region :func:`control` finds; the
    region is symmetric and an interval)."""
    low, high = 0.0, 1.0
    while control(solver, system, high, alpha)[1] == "XL":
        low, high = high, 2 * high
    while high - low > 1e-3:
        middle = (low + high) / 2
        if control(solver, system, middle, alpha)[1] == "XL":
            low = middle
        else:
            high = middle
    return (low + high) / 2


def run_alpha(backend: str, plots: plotting.Plots) -> None:
    """The paper's Fig. 4: the optimal control at ``x0 = 4`` against ``alpha``, system (13)."""
    solver = build_solver(SYSTEM_13, backend)()
    print("Fig. 4: system (13), x0 = 4\n   alpha   u(0)      region  steps")
    for alpha in (0.05, 0.25, 0.5, 1, 2, 3, 4, 5, 5.5, 7.5, 10):
        u0, region, solution = control(solver, SYSTEM_13, 4.0, alpha)
        print(f"  {alpha:6.2f}  {u0:+.5f}  {region:5s}  {solution.iterations:4d}")
    if not plots.enabled:
        return
    alphas = np.linspace(0.02, 12, 120)  # shape: (120,)
    results = [control(solver, SYSTEM_13, 4.0, alpha) for alpha in alphas]
    controls = np.array([u0 for u0, _, _ in results])  # shape: (120,)
    in_xl = np.array([region == "XL" for _, region, _ in results])  # shape: (120,)
    figure, axes = plots.subplots(figsize=(5, 3.5))
    axes.plot(alphas, -controls)
    if in_xl.any():
        start = alphas[in_xl][0]
        axes.axvspan(start, alphas[-1], color="0.9")
        axes.axvline(start, color="k", linestyle="--", linewidth=0.8)
        axes.text(start, axes.get_ylim()[1], " XL", va="top")
    axes.set_xlabel("alpha")
    axes.set_ylabel("-u(0) = -kappa_N(x0)")
    axes.set_title("Fig. 4: optimal control at x0 = 4, system (13)")
    plots.save(figure, "fig4_control_vs_alpha")


def run_gap(backend: str, plots: plotting.Plots) -> None:
    """The paper's Figs. 3 and 6: the duality gap, and the cost of ``u = K x0`` minus that of
    the optimal control, against ``x0``, system (13)."""
    solver = build_solver(SYSTEM_13, backend)()
    dual = build_solver(SYSTEM_13, backend, dual=True)()

    def values(x0: float) -> tuple:
        _, region, solution = control(solver, SYSTEM_13, x0)
        _, gain_cost = worst_disturbance(SYSTEM_13, x0)
        # in XL the optimal control is K x0: its worst cost is the min-max value
        minmax = gain_cost if region == "XL" else solution.cost
        dual_solution = solve(dual, SYSTEM_13, x0, dual=True)
        if not dual_solution.success:
            raise RuntimeError(f"dual at x0 = {x0}: {dual_solution.message}")
        return region, minmax, dual_solution.cost, gain_cost

    print("Figs. 3 and 6: system (13)\n     x0  region  min-max   max-min   gap      Delta V")
    for x0 in (-4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4):
        region, minmax, maxmin, gain_cost = values(x0)
        print(
            f"  {x0:5.1f}  {region:5s}  {minmax:8.5f}  {maxmin:8.5f}  "
            f"{minmax - maxmin:7.5f}  {gain_cost - minmax:7.5f}"
        )
    if not plots.enabled:
        return
    boundary = xl_boundary(solver, SYSTEM_13)
    states = np.linspace(-4, 4, 161)  # shape: (161,)
    table = np.array([values(x0)[1:] for x0 in states])  # shape: (161, 3)
    minmax, maxmin, gain_cost = table.T
    for name, values_plotted, label, title, span in (
        ("fig3_duality_gap", minmax - maxmin, "duality gap", "Fig. 3: duality gap", (-3, 3)),
        ("fig6_cost_of_hinf", gain_cost - minmax, "Delta V", "Fig. 6: V(x0; K x0) - V(x0; kappa_N(x0))", (-4, 4)),
    ):  # fmt: skip
        inside = (states >= span[0]) & (states <= span[1])
        figure, axes = plots.subplots(figsize=(5, 3.5))
        axes.axvspan(-boundary, boundary, color="0.9")
        for edge in (-boundary, boundary):
            axes.axvline(edge, color="k", linestyle="--", linewidth=0.8)
        axes.plot(states[inside], values_plotted[inside])
        axes.text(-boundary, axes.get_ylim()[1], " XL", va="top")
        axes.set_xlabel("x0")
        axes.set_ylabel(label)
        axes.set_title(title + ", system (13)")
        plots.save(figure, name)


def run_gain(backend: str, plots: plotting.Plots) -> None:
    """The paper's Fig. 5: the gain ``u(0) / x0`` against ``x0``, for ``A = 0.5``, ``Q = 0.2``,
    ``N = 1500`` (``XL = {0}``; the H-infinity gain is -0.4, LQR's -0.1)."""
    solver = build_solver(SYSTEM_B, backend)()
    print(f"Fig. 5: A = 0.5, Q = 0.2, N = 1500, K = {SYSTEM_B.gain:.4f}")
    print("     x0  u(0)/x0   steps")
    for x0 in (-3, -2, -1, -0.5, -0.1, 0.1, 0.5, 1, 2, 3):
        u0, region, solution = control(solver, SYSTEM_B, x0)
        print(f"  {x0:5.1f}  {u0 / x0:+.5f}  {solution.iterations:4d}  {region}")
    if not plots.enabled:
        return
    states = np.concatenate([np.linspace(-3, -0.05, 30), np.linspace(0.05, 3, 30)])  # (60,)
    controls = np.array([control(solver, SYSTEM_B, x0)[0] for x0 in states])  # shape: (60,)
    lqr = lqr_gain(SYSTEM_B)
    figure, (top, bottom) = plots.subplots(2, 1, figsize=(5, 6), sharex=True)
    top.plot(states, controls, label="kappa_N(x0)")
    top.plot(states, SYSTEM_B.gain * states, "--", label="K_inf x0")
    top.set_ylim(-1, 1)
    top.set_ylabel("u(0) = kappa_N(x0)")
    top.legend()
    bottom.plot(states, -controls / states, label="K_hat(x0)")
    bottom.axhline(-SYSTEM_B.gain, color="C0", linestyle=":", label="K_inf")
    bottom.axhline(-lqr, color="C1", linestyle=":", label="K_LQR")
    bottom.set_ylim(0, 1)
    bottom.set_xlabel("x0")
    bottom.set_ylabel("-u(0) / x0")
    bottom.legend()
    top.set_title("Fig. 5: A = 0.5, Q = 0.2, N = 1500, Pf = 0.4")
    plots.save(figure, "fig5_gain")


def lqr_gain(system: System) -> float:
    """The scalar LQR gain of ``x' Q x + u' R u`` (the scalar Riccati equation)."""
    A, B, Q, R = system.A, system.B, system.Q, system.R
    # P = Q + A^2 P - (A B P)^2 / (R + B^2 P)
    P = Q
    for _ in range(10000):
        P = Q + A * A * P - (A * B * P) ** 2 / (R + B * B * P)
    return -A * B * P / (R + B * B * P)


@dataclass
class ClosedLoop:
    """A receding-horizon closed loop.

    Attributes:
        states (np.ndarray): x(0), ..., x(steps). shape: (steps + 1,)
        controls (np.ndarray): u(0), ..., u(steps - 1). shape: (steps,)
        disturbances (np.ndarray): w(0), ..., w(steps - 1). shape: (steps,)
        random (np.ndarray): whether each disturbance was drawn at random (in ``XL``).
            shape: (steps,)
        costs (np.ndarray): the stage costs. shape: (steps,)
    """

    states: np.ndarray
    controls: np.ndarray
    disturbances: np.ndarray
    random: np.ndarray
    costs: np.ndarray


def closed_loop(
    system: System, backend: str, steps: int, seed: int = 0
) -> tuple[ClosedLoop, ClosedLoop]:
    """The receding-horizon closed loops of the optimal control and of ``u = K x`` from
    ``x0 = 5``: each faces, at its state, the worst disturbance ``w0(0)`` of problem (12) outside
    ``XL`` (the paper: "the state evolution is simulated under the worst-case disturbance"), and
    a random one in ``[-1, 1]`` inside (where the worst is not unique), the same draw at the same
    step for both.

    Returns:
        tuple[ClosedLoop, ClosedLoop]: the loops of the optimal control and of ``u = K x``.
    """
    solver = build_solver(system, backend)()
    draws = np.random.default_rng(seed).uniform(-1, 1, steps)  # the same for both loops
    K = system.gain
    loops = []
    for proposed in (True, False):
        states, controls, disturbances, random = [5.0], [], [], []
        for step in range(steps):
            x = states[-1]
            u0, region, solution = control(solver, system, x)
            if not proposed:
                u0 = K * x
            # the min-max's worst disturbance w0 outside XL (the paper's section VII.E), a random
            # one inside, where the worst is not unique
            w0 = draws[step] if region == "XL" else float(solution.w[0])
            controls.append(u0)
            disturbances.append(w0)
            random.append(region == "XL")
            states.append(system.A * x + system.B * u0 + w0)
        states_array = np.array(states)  # shape: (steps + 1,)
        controls_array = np.array(controls)  # shape: (steps,)
        costs = (system.Q * states_array[:-1] ** 2 + system.R * controls_array**2) / 2
        loops.append(
            ClosedLoop(
                states_array, controls_array, np.array(disturbances), np.array(random), costs
            )
        )
    return loops[0], loops[1]


def run_closed_loop(backend: str, steps: int, plots: plotting.Plots) -> None:
    """The paper's Figs. 8 and 9: the decrease of the time-averaged stage cost."""
    for label, figure_name, system in (("(13)", "fig8", SYSTEM_13), ("(14)", "fig9", SYSTEM_14)):
        proposed, gain = closed_loop(system, backend, steps)
        average = np.cumsum(proposed.costs) / np.arange(1, steps + 1)
        average_gain = np.cumsum(gain.costs) / np.arange(1, steps + 1)
        decrease = 100 * (1 - average / average_gain)  # shape: (steps,)
        marks = [k for k in (1, 25, 50, steps // 2, steps) if k <= steps]
        text = ", ".join(f"{k}: {decrease[k - 1]:.1f}%" for k in marks)
        print(f"Closed loop of system {label}, cost decrease after {text}")
        if plots.enabled:
            plot_closed_loop(plots, system, label, figure_name, proposed, gain, decrease)


def plot_closed_loop(
    plots: plotting.Plots,
    system: System,
    label: str,
    name: str,
    proposed: ClosedLoop,
    gain: ClosedLoop,
    decrease: np.ndarray,
) -> None:
    """The paper's Figs. 8 and 9: state, control and cost decrease over the first and the last
    50 steps, with the region XL and the random disturbances."""
    steps = len(decrease)
    window = min(50, steps // 2)
    boundary = xl_boundary(build_solver(system, "c")(), system)
    figure, axes = plots.subplots(3, 2, figsize=(9, 7), sharey="row", width_ratios=(1, 1))
    for column, times in enumerate((np.arange(window), np.arange(steps - window, steps))):
        top, middle, bottom = axes[:, column]
        top.axhspan(-boundary, boundary, color="0.9")
        top.plot(times, gain.states[times], label="H-infinity (u = K x)")
        top.plot(times, proposed.states[times], "--", label="proposed")
        random = times[proposed.random[times]]
        top.plot(random, proposed.states[random + 1], ".", color="m", label="random disturbance")
        middle.plot(times, gain.controls[times])
        middle.plot(times, proposed.controls[times], "--")
        bottom.plot(times, decrease[times], ":")
        bottom.set_xlabel("time")
    axes[0, 0].set_ylabel("x")
    axes[1, 0].set_ylabel("u")
    axes[2, 0].set_ylabel("cost decrease (%)")
    axes[0, 0].legend(fontsize="small")
    figure.suptitle(f"Fig. {name[3:]}: closed loop of system {label} (XL shaded)")
    plots.save(figure, f"{name}_closed_loop")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("parts", nargs="*", default=["alpha", "gap", "gain", "closed-loop"])
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--backend", default="c")
    plotting.add_arguments(parser)
    arguments = parser.parse_args()
    plots = plotting.Plots("disturbance_attenuation", arguments.plot, arguments.show)
    for part in arguments.parts:
        if part == "alpha":
            run_alpha(arguments.backend, plots)
        elif part == "gap":
            run_gap(arguments.backend, plots)
        elif part == "gain":
            run_gain(arguments.backend, plots)
        elif part == "closed-loop":
            run_closed_loop(arguments.backend, arguments.steps, plots)
        else:
            raise SystemExit(f"unknown part {part!r}")
    plots.finish()


if __name__ == "__main__":
    main()
