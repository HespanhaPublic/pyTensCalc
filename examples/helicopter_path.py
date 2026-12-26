"""The fastest flight of an electric helicopter over a chain of islands, for many chains.

A helicopter goes from a first to a last island. Its battery lasts a short flight, so it lands on
islands along the way and charges there. For a chain of ``K`` islands, given by their centers ``c_i``
and radii ``r_i``, the unknowns are the landing points ``q_i``, the levels of the battery when it
arrives (``a_i``) and when it leaves (``b_i``), and the flight times ``t_i``::

    minimize    sum(b_i - a_i) / charge_rate + sum(t_i)
    subject to  |q_i - c_i| <= r_i                             land on the island
                |q_{i+1} - q_i| <= speed t_i,  t_i >= 0        fly at most at full speed
                b_i - a_{i+1} = discharge_rate t_i,  b_1 = 1   the flight uses the battery
                a_i >= 0,  a_i <= b_i <= 1

The first sum is the time on the ground. This problem is convex. Choosing the chain too makes it a
shortest path in a *graph of convex sets*, the example of Section 8.1 of

    T. Marcucci, "A Unified and Scalable Method for Optimization over Graphs of Convex Sets",
    arXiv:2510.20184, 2025, with the library https://github.com/TobiaMarcucci/gcsopt

A method that searches for the best chain can solve the problem above for many candidates. The
centers and radii are parameters here, so one solver, generated once, solves every chain of ``K``
islands.

The script draws a map of 300 islands, takes chains of 10 islands in it, solves each one, and prints
the fastest, the slowest and the time per solve. ``benchmarks/bench_gcs.py`` compares the solutions
and the times with CVXPY.

Run from the repository root with::

    uv run python examples/helicopter_path.py [--plot [FOLDER]] [--show]
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import plotting
import scipy.sparse.csgraph

import pytenscalc as tc

ISLANDS = 300
K = 10  # islands in a chain
CHAINS = 200
SPEED = 1.0
DISCHARGE_RATE = 5.0  # of the full battery per unit of time, in flight
CHARGE_RATE = 1.0  # on the ground


def build_solver(k: int, backend: str = "c", verbose_level: int = 1, **options: Any) -> type:
    """Generate the solver for the chains of ``k`` islands.

    Args:
        k (int): the number of islands, at least 3.
        backend (str): the backend.
        verbose_level (int): how much the solver prints.
        options (Any): other options of the solver, such as its tolerances.

    Returns:
        type: the solver class; parameters ``centers`` (k x 2) and ``radii`` (k); variables ``q``
        (k x 2), ``arrive`` (k - 1, of the islands after the first), ``leave`` (k - 2, of those
        between the first and the last) and ``t`` (k - 1); outputs, the variables and ``duration``.
    """
    centers, radii = tc.variable("centers", k, 2), tc.variable("radii", k)
    q = tc.variable("q", k, 2)
    arrive, leave = tc.variable("arrive", k - 1), tc.variable("leave", k - 2)
    t = tc.variable("t", k - 1)

    flight = q[1:] - q[:-1]
    duration = tc.sum(leave - arrive[:-1]) / CHARGE_RATE + tc.sum(t)
    return tc.optimize(
        objective=duration,
        variables=[q, arrive, leave, t],
        constraints=[
            tc.sum((q - centers) ** 2, 1) <= radii**2,
            # |flight| <= speed t, squared and divided by t: smooth where the flight is 0
            tc.quad_over_lin(flight, t, axis=1) <= SPEED**2 * t,
            t >= 0,
            DISCHARGE_RATE * t[0] == 1 - arrive[0],
            DISCHARGE_RATE * t[1:] == leave - arrive[1:],
            arrive >= 0,
            leave >= arrive[:-1],
            leave <= 1,
        ],
        parameters=[centers, radii],
        outputs={"q": q, "arrive": arrive, "leave": leave, "t": t, "duration": duration},
        # the affine step saves a few steps here, but the solves take 1.5 times as long
        options=tc.OptimizeOptions(
            **{"verbose_level": verbose_level, "affine_step": False, **options}
        ),
        backend=backend,
        classname=f"HelicopterPath{k}",
    )


def start(centers: np.ndarray) -> dict[str, np.ndarray]:
    """A start strictly inside the inequalities: the centers of the islands, flown slowly.

    Args:
        centers (np.ndarray): of the islands of the chain (shape: (k, 2)).

    Returns:
        dict[str, np.ndarray]: the values of the variables; the equalities do not hold yet.
    """
    k = len(centers)
    distances = np.linalg.norm(np.diff(centers, axis=0), axis=1)  # shape: (k - 1,)
    return {
        "q": centers,
        "arrive": np.full(k - 1, 0.2),
        "leave": np.full(k - 2, 0.8),
        "t": 1.5 * distances / SPEED,
    }


def make_map(islands: int = ISLANDS) -> tuple[np.ndarray, np.ndarray]:
    """Random islands, disks that do not touch, in a rectangle of 5 by 2.

    Args:
        islands (int): how many.

    Returns:
        tuple[np.ndarray, np.ndarray]: their centers (shape: (islands, 2)) and radii.
    """
    rng = np.random.default_rng(0)
    centers, radii = np.zeros((0, 2)), np.zeros(0)
    while len(radii) < islands:
        center, radius = rng.uniform([0, 0], [5, 2]), rng.uniform(0.02, 0.1)
        if np.all(np.linalg.norm(centers - center, axis=1) > radii + radius):
            centers, radii = np.vstack([centers, center]), np.append(radii, radius)
    return centers, radii


def make_chains(centers: np.ndarray, radii: np.ndarray, k: int, chains: int) -> list[list[int]]:
    """Chains of ``k`` islands: shortest paths, between random pairs, along flights that a full
    battery allows with some margin.

    Args:
        centers (np.ndarray): of the islands of the map.
        radii (np.ndarray): their radii.
        k (int): the number of islands of a chain.
        chains (int): how many chains.

    Returns:
        list[list[int]]: the islands of each chain.
    """
    distances = np.linalg.norm(centers[:, None] - centers[None], axis=2)
    reach = SPEED / DISCHARGE_RATE + 0.4 * (radii[:, None] + radii[None])
    flights = np.where(distances < reach, distances, 0)  # 0: no flight
    _, before = scipy.sparse.csgraph.shortest_path(flights, return_predecessors=True)
    found: list[list[int]] = []
    for pair in np.random.default_rng(1).permutation(len(radii) ** 2):
        first, last = divmod(int(pair), len(radii))
        chain = [last]
        while chain[-1] != first and before[first, chain[-1]] >= 0:
            chain.append(int(before[first, chain[-1]]))
        if chain[-1] == first and len(chain) == k:
            found.append(chain[::-1])
            if len(found) == chains:
                break
    return found


def main(plots: plotting.Plots | None = None) -> None:
    """Solve every chain, and plot the fastest and the slowest.

    Args:
        plots (plotting.Plots | None): the figures to save, or ``None`` for no plots.
    """
    centers, radii = make_map()
    chains = make_chains(centers, radii, K, CHAINS)
    solver = build_solver(K)()
    flown: list[tuple[float, list[int], dict[str, Any]]] = []
    seconds = []
    for chain in chains:
        begin = time.perf_counter()
        solver.set(centers=centers[chain], radii=radii[chain], **start(centers[chain]))
        result = solver.solve(mu0=0.1)
        outputs = solver.get_outputs()
        seconds.append(time.perf_counter() - begin)
        if result.success:  # some chains need more than a full battery
            flown.append((float(outputs["duration"]), chain, outputs))
    flown.sort(key=lambda flight: flight[0])
    print(f"{len(flown)} of {len(chains)} chains of {K} islands can be flown")
    print(f"time per chain: {1e6 * np.median(seconds):.0f} us (median)")
    for name, (duration, chain, _) in (("fastest", flown[0]), ("slowest", flown[-1])):
        print(f"{name}: {duration:.3f}, islands {' '.join(str(i) for i in chain)}")

    if plots is not None and plots.enabled:
        plot(plots, centers, radii, flown[0], flown[-1])
        plots.finish()


def plot(
    plots: plotting.Plots,
    centers: np.ndarray,
    radii: np.ndarray,
    fastest: tuple[float, list[int], dict[str, Any]],
    slowest: tuple[float, list[int], dict[str, Any]],
) -> None:
    """The map, with two of the flights.

    Args:
        plots (plotting.Plots): where the figures go.
        centers (np.ndarray): of the islands; shape: (islands, 2).
        radii (np.ndarray): their radii.
        fastest (tuple[float, list[int], dict[str, Any]]): a duration, its chain and the outputs.
        slowest (tuple[float, list[int], dict[str, Any]]): the same, for another chain.
    """
    figure, axes = plots.subplots(figsize=(8, 3.6))
    angles = np.linspace(0, 2 * np.pi, 40)
    for center, radius in zip(centers, radii, strict=True):
        edge = center + radius * np.column_stack([np.cos(angles), np.sin(angles)])
        axes.fill(edge[:, 0], edge[:, 1], facecolor="0.88", edgecolor="0.6", linewidth=0.5)
    for name, (duration, _, outputs) in (("fastest", fastest), ("slowest", slowest)):
        q = np.asarray(outputs["q"])
        axes.plot(q[:, 0], q[:, 1], ".-", label=f"{name}, {duration:.2f}")
    axes.set_xlabel("x")
    axes.set_ylabel("y")
    axes.set_aspect("equal")
    axes.grid(True)
    axes.legend()
    plots.save(figure, "flights")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    plotting.add_arguments(parser)
    arguments = parser.parse_args()
    main(plotting.Plots("helicopter_path", arguments.plot, arguments.show))
