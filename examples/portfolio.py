"""How to split money among investments: an allocation under limits.

There are 20 investments, with expected returns ``r`` and a covariance matrix ``C`` of the returns,
which measures their risk. The unknown ``x`` holds the fraction of the money in each. An investor who
accepts more risk for a larger return solves::

    maximize    r' x - aversion x' C x
    subject to  sum(x) == 1,  0 <= x <= most

where ``x' C x`` is the variance of the return, ``aversion`` says how much the investor dislikes it, and
no investment may get more than the fraction ``most`` of the money. The same problem splits a budget
among projects or a load among machines: a cost, a total to share and a limit for each part.

One solver is generated and called for 25 values of ``aversion``. This gives the *efficient frontier*:
the largest expected return for each level of risk. The solution of the middle one is checked against
SciPy's ``minimize`` (SLSQP).

The data are made up: each return is the sum of the effects of 3 common factors, which make the
investments move together, and of a variation of its own.

Run from the repository root with::

    uv run python examples/portfolio.py [--plot [FOLDER]] [--show]
"""

from __future__ import annotations

import argparse

import numpy as np
import plotting
import scipy.optimize

import pytenscalc as tc

N = 20  # investments
MOST = 0.15  # the largest fraction of the money in one investment
AVERSIONS = np.logspace(2, -1, 25)


def build_solver(n: int, backend: str = "python", verbose_level: int = 1) -> type:
    """Generate the solver.

    Args:
        n (int): the number of investments.
        backend (str): the backend.
        verbose_level (int): how much the solver prints.

    Returns:
        type: the solver class; parameters ``r`` (n), ``C`` (n x n), ``aversion`` and ``most``;
        variable ``x`` (n); outputs ``x``, ``expected`` (the expected return) and ``variance``.
    """
    r = tc.variable("r", n)
    C = tc.variable("C", n, n)
    aversion = tc.variable("aversion")
    most = tc.variable("most")
    x = tc.variable("x", n)

    expected = r @ x
    variance = x @ C @ x
    return tc.optimize(
        objective=aversion * variance - expected,  # minimized, so the signs change
        variables=[x],
        constraints=[tc.sum(x) == 1, x >= 0, x <= most],
        parameters=[r, C, aversion, most],
        outputs={"x": x, "expected": expected, "variance": variance},
        options=tc.OptimizeOptions(verbose_level=verbose_level),
        backend=backend,
        classname="Portfolio",
    )


def make_data(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Expected yearly returns and their covariance, made up.

    Args:
        n (int): the number of investments.

    Returns:
        tuple[np.ndarray, np.ndarray]: the expected returns (shape: (n,)) and the covariance matrix
        (shape: (n, n)).
    """
    rng = np.random.default_rng(0)
    effects = 0.1 * rng.standard_normal((n, 3))  # of the 3 common factors on each investment
    own = rng.uniform(0.05, 0.25, n)  # the standard deviation of each one's own variation
    covariance = effects @ effects.T + np.diag(own**2)
    risk = np.sqrt(np.diag(covariance))
    returns = 0.02 + 0.3 * risk + 0.02 * rng.standard_normal(n)  # more risk, more return
    return returns, covariance


def main(plots: plotting.Plots | None = None) -> None:
    """Compute the efficient frontier, check one point of it, and plot it.

    Args:
        plots (plotting.Plots | None): the figures to save, or ``None`` for no plots.
    """
    returns, covariance = make_data(N)
    solver_class = build_solver(N)
    solver = solver_class()
    solver.set(r=returns, C=covariance, most=MOST, x=np.full(N, 1 / N))
    fractions, expected, risks, steps = [], [], [], []
    for aversion in AVERSIONS:
        solver.set(aversion=aversion)
        result = solver.solve()
        if not result.success:
            raise RuntimeError(f"aversion {aversion:.3g}: {result.message}")
        outputs = solver.get_outputs()
        fractions.append(outputs["x"])
        expected.append(float(outputs["expected"]))
        risks.append(float(np.sqrt(outputs["variance"])))
        steps.append(result.iterations)
    print("aversion  risk (%)  expected return (%)  investments with more than 1 %")
    for k in range(0, len(AVERSIONS), 6):
        used = int(np.sum(fractions[k] > 0.01))
        print(f"{AVERSIONS[k]:8.3g}  {100 * risks[k]:8.2f}  {100 * expected[k]:19.2f}  {used:30d}")
    print(f"Newton steps: {min(steps)} to {max(steps)}")

    middle = len(AVERSIONS) // 2
    reference = scipy.optimize.minimize(
        lambda x: AVERSIONS[middle] * x @ covariance @ x - returns @ x,
        np.full(N, 1 / N),
        method="SLSQP",
        bounds=[(0, MOST)] * N,
        constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}],
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    cost = AVERSIONS[middle] * risks[middle] ** 2 - expected[middle]
    print(f"cost at aversion {AVERSIONS[middle]:.3g}: {cost:.6f}, SciPy's: {reference.fun:.6f}")
    assert abs(cost - reference.fun) < 1e-4

    if plots is not None and plots.enabled:
        plot(plots, returns, covariance, np.array(risks), np.array(expected), np.array(fractions))
        plots.finish()


def plot(
    plots: plotting.Plots,
    returns: np.ndarray,
    covariance: np.ndarray,
    risks: np.ndarray,
    expected: np.ndarray,
    fractions: np.ndarray,
) -> None:
    """The efficient frontier with the investments, and how the money is split along it.

    Args:
        plots (plotting.Plots): where the figures go.
        returns (np.ndarray): the expected returns; shape: (n,).
        covariance (np.ndarray): their covariance; shape: (n, n).
        risks (np.ndarray): the standard deviation of the return of each solution; shape: (points,).
        expected (np.ndarray): its expected return; shape: (points,).
        fractions (np.ndarray): the solutions; shape: (points, n).
    """
    figure, (left, right) = plots.subplots(1, 2, figsize=(9, 3.6))
    single = 100 * np.sqrt(np.diag(covariance))
    left.plot(single, 100 * returns, "o", color="0.6", label="one investment")
    left.plot(100 * risks, 100 * expected, "C0.-", label="efficient frontier")
    left.set_xlabel("risk: standard deviation (%)")
    left.set_ylabel("expected return (%)")
    left.legend()
    right.stackplot(100 * risks, 100 * fractions.T, edgecolor="white", linewidth=0.3)
    right.set_xlabel("risk: standard deviation (%)")
    right.set_ylabel("part of the money (%)")
    right.set_xlim(100 * risks.min(), 100 * risks.max())
    right.set_ylim(0, 100)
    plots.save(figure, "frontier")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    plotting.add_arguments(parser)
    arguments = parser.parse_args()
    main(plotting.Plots("portfolio", arguments.plot, arguments.show))
