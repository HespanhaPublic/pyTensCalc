"""The duality gap that rounding keeps above ``gap_tolerance`` when the cost is large."""

import numpy as np
import pytest

import pytenscalc as tc

BACKENDS = ["python", "python-scipy", "c", "c-blocks"]


def distance_solver(backend, folder, offset):
    """The point of a half-space nearest to another, with a constant added to the cost."""
    x = tc.variable("x", 3)
    target = tc.variable("target", 3)
    return tc.optimize(
        objective=tc.sum_squares(x - target) + offset,
        variables=[x],
        constraints=[tc.sum(x) >= 1, x >= 0],
        parameters=[target],
        outputs={"x": x},
        options=tc.OptimizeOptions(verbose_level=0),
        backend=backend,
        folder=folder,
    )()


@pytest.mark.parametrize("backend", BACKENDS)
def test_large_cost_accepts_the_gap_of_rounding(backend, tmp_path):
    solver = distance_solver(backend, tmp_path, 1e9)
    loops = ["c", "python"] if backend.startswith("c") else ["python"]
    results = []
    for loop in loops:
        solver.set(target=np.zeros(3), x=np.ones(3))
        results.append(solver.solve(loop=loop))
    for result in results:
        assert result.success
        assert result.gap <= result.gap_tolerance
        # relative to the cost only when the gap does not meet the option
        assert result.gap_tolerance == pytest.approx(1e-5 if result.gap <= 1e-5 else 1e-3)
        assert result.unmet == ()
    assert results[0].iterations == results[-1].iterations
    assert results[0].gap == results[-1].gap
    assert results[0].gap > 1e-5  # it stopped earlier than with the option alone
    np.testing.assert_allclose(solver.get_outputs()["x"], np.full(3, 1 / 3), atol=1e-2)


@pytest.mark.parametrize("backend", ["python", "c"])
def test_ordinary_cost_keeps_the_option(backend, tmp_path):
    solver = distance_solver(backend, tmp_path, 0.0)
    solver.set(target=np.zeros(3), x=np.ones(3))
    result = solver.solve()
    assert result.success
    assert result.gap <= result.gap_tolerance == 1e-5
    stopped = solver.solve(max_iter=1)
    assert stopped.gap_tolerance == 1e-5
    assert "gap" in stopped.unmet


@pytest.mark.parametrize("line_search", ["distance", "filter"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_large_cost_and_variables_stay_inside_the_bounds(backend, line_search, tmp_path):
    """With the option alone, the distance to the bound would fall below one rounding of the
    variables, and the inequality would be 0 (``VIOLATED_INEQUALITIES``)."""
    x = tc.variable("x", 3)
    bound = tc.variable("bound")
    solver = tc.optimize(
        objective=1e6 * tc.sum(x),
        variables=[x],
        constraints=[x >= bound],
        parameters=[bound],
        outputs={"x": x},
        options=tc.OptimizeOptions(verbose_level=0, line_search=line_search),
        backend=backend,
        folder=tmp_path,
    )()
    solver.set(bound=1e6, x=np.full(3, 1e6 + 1))
    assert solver.solve().success
    np.testing.assert_allclose(solver.get_outputs()["x"], 1e6, rtol=1e-11)
