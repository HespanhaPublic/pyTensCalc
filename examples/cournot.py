"""How much should two competing firms produce? A game in which each player has its own cost.

Two firms make the same product and sell it in 3 markets. In market ``j``, the price falls when the
firms sell more::

    price[j] = a[j] - b[j] (q1[j] + q2[j])

Firm ``i`` chooses the quantities ``qi`` that it sells, makes each unit at the cost ``ci[j]``
(production and transport to market ``j``), and cannot make more than ``capacity_i`` in all. Each firm
wants the largest profit of its own::

    maximize    sum((price - ci) qi)
    subject to  qi >= 0,  sum(qi) <= capacity_i

The profit of each depends on what the other sells. We look for a Nash equilibrium: quantities from
which neither firm gains by changing only its own (this is Cournot's model of 1838). One player's gain
is not the other's loss, so the game is not zero-sum, and ``tc.equilibrium`` is the solver for it.

The script solves the game twice with one solver:

- with capacities that do not limit the firms, where the solution is known,
  ``q1 = (a - 2 c1 + c2) / (3 b)`` and ``q2 = (a - 2 c2 + c1) / (3 b)``;
- with a small capacity for firm 1. The solver does not check that each player's point is its best
  one, so the script does, for each firm, with SciPy's ``minimize``.

Run from the repository root with::

    uv run python examples/cournot.py
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.optimize

import pytenscalc as tc

PRICE = np.array([10.0, 8.0, 12.0])  # a: the price in each market when nothing is sold
SLOPE = np.array([1.0, 0.5, 2.0])  # b: how much a unit sold lowers the price
COST_1 = np.array([1.0, 2.0, 3.0])  # of a unit of firm 1 in each market
COST_2 = np.array([2.0, 1.0, 3.0])  # of a unit of firm 2 in each market
START = 0.1  # the quantities at the start, strictly inside the inequalities


def build_solver(markets: int, backend: str = "python", verbose_level: int = 1) -> type:
    """Generate the solver.

    Args:
        markets (int): the number of markets.
        backend (str): the backend.
        verbose_level (int): how much the solver prints.

    Returns:
        type: the solver class; parameters ``a``, ``b``, ``c1``, ``c2`` (one value per market),
        ``capacity1`` and ``capacity2``; variables ``q1`` and ``q2``; outputs ``q1``, ``q2``,
        ``price``, ``profit1`` and ``profit2``.
    """
    a = tc.variable("a", markets)
    b = tc.variable("b", markets)
    c1 = tc.variable("c1", markets)
    c2 = tc.variable("c2", markets)
    capacity1 = tc.variable("capacity1")
    capacity2 = tc.variable("capacity2")
    q1 = tc.variable("q1", markets)
    q2 = tc.variable("q2", markets)

    price = a - b * (q1 + q2)
    profit1 = tc.sum((price - c1) * q1)
    profit2 = tc.sum((price - c2) * q2)
    return tc.equilibrium(
        objective1=-profit1,  # each player minimizes its objective
        objective2=-profit2,
        variables1=[q1],
        variables2=[q2],
        constraints1=[q1 >= 0, tc.sum(q1) <= capacity1],
        constraints2=[q2 >= 0, tc.sum(q2) <= capacity2],
        parameters=[a, b, c1, c2, capacity1, capacity2],
        outputs={"q1": q1, "q2": q2, "price": price, "profit1": profit1, "profit2": profit2},
        options=tc.EquilibriumOptions(verbose_level=verbose_level),
        backend=backend,
        classname="Cournot",
    )


def best_profit(cost: np.ndarray, capacity: float, other: np.ndarray) -> float:
    """The largest profit of a firm when the quantities of the other are given.

    Args:
        cost (np.ndarray): the cost of a unit in each market; shape: (markets,).
        capacity (float): the most that the firm can make.
        other (np.ndarray): the quantities of the other firm; shape: (markets,).

    Returns:
        float: the profit.
    """
    best = scipy.optimize.minimize(
        lambda q: -np.sum((PRICE - SLOPE * (q + other) - cost) * q),
        np.full(len(cost), START),
        method="SLSQP",
        bounds=[(0, None)] * len(cost),
        constraints=[{"type": "ineq", "fun": lambda q: capacity - q.sum()}],
        options={"ftol": 1e-12},
    )
    return -float(best.fun)


def solve(solver: Any, capacity1: float, capacity2: float) -> dict[str, np.ndarray]:
    """Solve the game for given capacities, and check that no firm gains by changing.

    Args:
        solver (Any): the solver.
        capacity1 (float): the most that firm 1 can make.
        capacity2 (float): the most that firm 2 can make.

    Returns:
        dict[str, np.ndarray]: the outputs of the solver.

    Raises:
        RuntimeError: if the solver fails.
    """
    start = np.full(len(PRICE), START)
    solver.set(a=PRICE, b=SLOPE, c1=COST_1, c2=COST_2, q1=start, q2=start)
    solver.set(capacity1=capacity1, capacity2=capacity2)
    result = solver.solve()
    if not result.success:
        raise RuntimeError(result.message)
    outputs = solver.get_outputs()
    for firm, cost, capacity in ((1, COST_1, capacity1), (2, COST_2, capacity2)):
        quantities, profit = outputs[f"q{firm}"], float(outputs[f"profit{firm}"])
        gain = best_profit(cost, capacity, outputs[f"q{3 - firm}"]) - profit
        print(
            f"  firm {firm}: sells {np.round(quantities, 3)}, {quantities.sum():.3f} in all, "
            f"profit {profit:.3f}; most that it could gain alone: {gain:.1e}"
        )
        assert gain < 1e-4
    print(f"  prices: {np.round(outputs['price'], 3)}")
    return outputs


def main() -> None:
    solver_class = build_solver(len(PRICE))
    solver = solver_class()

    print("Capacities that do not limit the firms:")
    outputs = solve(solver, 100.0, 100.0)
    for firm, own, other in ((1, COST_1, COST_2), (2, COST_2, COST_1)):
        known = (PRICE - 2 * own + other) / (3 * SLOPE)
        error = np.max(np.abs(outputs[f"q{firm}"] - known))
        print(f"  distance of firm {firm}'s quantities to the known ones: {error:.1e}")
        assert error < 1e-3

    print("Firm 1 can make only 3 units:")
    solve(solver, 3.0, 100.0)


if __name__ == "__main__":
    main()
