"""Tests of the filter line search (option ``line_search="filter"``)."""

import numpy as np
import pytest

import pytenscalc as tc

FILTER = {"line_search": "filter", "verbose_level": 0}


def solve(objective, constraints, start, backend="python", **options):
    """Solve a problem in ``x`` with the filter; the instance and its result."""
    x = tc.variable("x", len(start))
    solver_class = tc.optimize(
        objective(x),
        [x],
        constraints(x),
        outputs={"x": x},
        options=tc.OptimizeOptions(**(FILTER | options)),
        backend=backend,
    )
    solver = solver_class()
    solver.set(x=np.array(start))
    return solver, solver.solve(max_iter=200)


@pytest.mark.parametrize("backend", ["python", "python-sparse", "python-scipy", "c"])
def test_equalities_and_inequalities(backend: str) -> None:
    """Minimize ``x1^2 + x2`` with ``x1 x2 = 1``: ``2 x1 = 1 / x1^2``."""
    solver, result = solve(
        lambda x: x[0] ** 2 + x[1],
        lambda x: [x[0] * x[1] == 1, x >= 0.1],
        [3.0, 3.0],
        backend,
    )
    assert result.success
    first = 0.5 ** (1 / 3)
    np.testing.assert_allclose(solver.get_outputs()["x"], [first, 1 / first], atol=1e-4)


def test_curved_valley() -> None:
    """Rosenbrock's function with a bound: the filter follows the curved valley to the same point as
    the default line search, in as few steps."""

    def objective(x):
        return (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2

    solver, result = solve(objective, lambda x: [x <= 0.8], [-1.2, 0.5])
    other, reference = solve(objective, lambda x: [x <= 0.8], [-1.2, 0.5], line_search="distance")
    assert result.success and reference.success
    assert result.iterations <= reference.iterations
    np.testing.assert_allclose(solver.get_outputs()["x"], other.get_outputs()["x"], atol=1e-3)


def test_step_out_of_the_domain_is_shortened() -> None:
    """A full Newton step for ``x - log(x)`` from 3 goes to -3, where the logarithm has no value:
    the search halves it."""
    solver, result = solve(lambda x: x[0] - tc.log(x[0]), lambda x: [], [3.0])
    assert result.success
    np.testing.assert_allclose(solver.get_outputs()["x"], [1.0], atol=1e-4)
    _, reference = solve(lambda x: x[0] - tc.log(x[0]), lambda x: [], [3.0], line_search="distance")
    assert not reference.success


def test_only_equalities() -> None:
    """A linear cost on the unit circle, from a point off it."""
    solver, result = solve(lambda x: -x[0] - x[1], lambda x: [x @ x == 1], [0.5, -0.3])
    assert result.success
    np.testing.assert_allclose(solver.get_outputs()["x"], [0.5**0.5] * 2, atol=1e-5)


def test_what_the_filter_does_not_accept() -> None:
    """The options, the loops, the solvers and the constraints that it is not written for."""
    with pytest.raises(ValueError, match="line_search must be one of"):
        tc.OptimizeOptions(line_search="exact")
    with pytest.raises(ValueError, match="needs affine_step=False"):
        tc.OptimizeOptions(line_search="filter", affine_step=True)
    with pytest.raises(ValueError, match="needs affine_step=False"):
        tc.OptimizeOptions(line_search="filter", regularization="curvature")
    for options in (tc.EquilibriumOptions, tc.MinmaxOptions):
        with pytest.raises(ValueError, match="only for tc.optimize"):
            options(line_search="filter")
    x = tc.variable("x", 2)
    with pytest.raises(ValueError, match="matrix inequalities"):
        tc.optimize(
            tc.tensor_sum(x),
            [x],
            [tc.matrix_ge(tc.diag(x), tc.eye(2, 2))],
            outputs={"x": x},
            options=tc.OptimizeOptions(**FILTER),
            backend="python",
        )
    solver = tc.optimize(
        x @ x, [x], [x >= 1], outputs={"x": x}, options=tc.OptimizeOptions(**FILTER), backend="c"
    )()
    solver.set(x=np.array([2.0, 3.0]))
    with pytest.raises(ValueError, match='needs loop="python"'):
        solver.solve(loop="c")
    assert solver.solve().success


@pytest.mark.parametrize("backend", ["python", "python-scipy", "c", "c-blocks"])
def test_restoration_of_the_equalities(backend: str) -> None:
    """The example of Wächter and Biegler (2000), where Newton steps cut at the bounds stall away
    from the equalities. The solution is ``(1, 0, 0.5)``; at ``(-1, 0, 0)``, the violation has a
    local minimum: a step in ``x1`` reduces that of one equality and increases twice as much that
    of the other."""
    solver, result = solve(
        lambda x: x[0],
        lambda x: [x[0] ** 2 - x[1] == 1, x[0] - x[2] == 0.5, x[1:] >= 0],
        [0.1, 1.0, 1.0],
        backend,
    )
    assert result.success
    np.testing.assert_allclose(solver.get_outputs()["x"], [1, 0, 0.5], atol=1e-4)
    # nothing is left of a restoration: the same solver solves again in the same steps
    again = solver.solve(max_iter=200)
    assert again.success and again.iterations == result.iterations
    solver.set(x=np.array([-2.0, 3.0, 1.0]))
    assert solver.solve().reason == tc.ExitReason.LOCALLY_INFEASIBLE
    np.testing.assert_allclose(solver.get_outputs()["x"], [-1, 0, 0], atol=1e-3)


@pytest.mark.parametrize("backend", ["python", "python-sparse", "c"])
def test_locally_infeasible(backend: str) -> None:
    """``x1^2 + x2^2 + 1 = 0`` has no solution, and the violation is least at 0."""
    solver, result = solve(lambda x: x @ x, lambda x: [x @ x + 1 == 0], [2.0, 1.0], backend)
    assert result.reason == tc.ExitReason.LOCALLY_INFEASIBLE
    assert "violates the equalities less" in result.message
    np.testing.assert_allclose(solver.get_outputs()["x"], [0, 0], atol=1e-4)
    np.testing.assert_allclose(result.equalities, 1, atol=1e-6)


def test_restoration_with_parameters_and_scaled_inequalities() -> None:
    """The restoration sees the parameters' values and the scales of the inequalities: an infeasible
    problem for one value, feasible for the next."""
    x = tc.variable("x", 2)
    level = tc.variable("level")
    solver = tc.optimize(
        x[0],
        [x],
        [x[0] ** 2 + x[1] ** 2 == level, x >= 1, x <= 10],
        parameters=[level],
        outputs={"x": x},
        options=tc.OptimizeOptions(**FILTER, scale_inequalities=True),
    )()
    solver.set(x=np.array([5.0, 4.0]), level=1.0)
    result = solver.solve()
    assert result.reason == tc.ExitReason.LOCALLY_INFEASIBLE
    np.testing.assert_allclose(solver.get_outputs()["x"], [1, 1], atol=1e-3)
    solver.set(level=5.0)
    assert solver.solve().success
    np.testing.assert_allclose(solver.get_outputs()["x"], [1, 2], atol=1e-3)


def test_huge_slope() -> None:
    """The tests of a step raise the slope of the barrier function to a power that can overflow."""
    solver, result = solve(lambda x: 1e150 * tc.sum_squares(x - 1), lambda x: [], [0.0, 0.0])
    assert result.success
    np.testing.assert_allclose(solver.get_outputs()["x"], [1, 1])
