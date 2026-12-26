"""Tests of the option ``slack_inequalities``: starts that violate the inequalities."""

import importlib.util
import shutil

import numpy as np
import pytest

import pytenscalc as tc
from pytenscalc.debugging import second_order_directions

BACKENDS = ["python", "python-sparse", "python-scipy"]
if shutil.which("cc"):
    BACKENDS += ["c", "c-blocks"]
if importlib.util.find_spec("jax"):
    BACKENDS += ["jax"]


def projection(backend: str, by_hand: bool = False, **options: object):
    """The solver of the projection of ``c`` on the part of the unit disk above 0.1, whose slacks
    are written by hand or not."""
    x, c = tc.variable("x", 2), tc.variable("c", 2)
    s, t = tc.variable("s", 2), tc.variable("t", ())
    cost = tc.sum_squares(x - c)
    disk = 1 - tc.sum_squares(x)
    if by_hand:
        variables, constraints = [x, s, t], [s >= 0, t >= 0, x - 0.1 == s, disk == t]
    else:
        variables, constraints = [x], [x >= 0.1, disk >= 0]
    lambda1, lambda2 = tc.variable("lambda1_", 2), tc.variable("lambda2_", ())
    outputs = {"x": x, "lambda1": lambda1, "lambda2": lambda2}
    if not by_hand:
        outputs["slack2"] = tc.variable("slack2_", ())
    solver_class = tc.optimize(
        cost,
        variables,
        constraints,
        [c],
        outputs=outputs,
        options=tc.OptimizeOptions(verbose_level=0, slack_inequalities=not by_hand, **options),
        backend=backend,
    )
    return solver_class()


@pytest.mark.parametrize("line_search", ["distance", "filter"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_start_that_violates_the_inequalities(backend: str, line_search: str) -> None:
    """From (-1, 3), outside both constraints, the solver takes the steps of the slacks written by
    hand, to the same solution and duals; the user sets no value for the slacks."""
    start, center = np.array([-1.0, 3.0]), np.array([-1.0, 2.0])
    solver = projection(backend, line_search=line_search)
    assert solver.value_names == ("x", "c")
    assert solver.sizes == (5, 3, 3)
    solver.set(c=center, x=start)
    result = solver.solve()
    assert result.success, result.reason
    outputs = solver.get_outputs()
    solution = np.array([0.1, np.sqrt(0.99)])
    np.testing.assert_allclose(outputs["x"], solution, atol=1e-4)
    np.testing.assert_allclose(outputs["slack2"], 0, atol=1e-4)

    other = projection(backend, by_hand=True, line_search=line_search)
    other.set(c=center, x=start, s=np.maximum(start - 0.1, 0.01), t=0.01)
    reference = other.solve()
    assert result.iterations == reference.iterations
    np.testing.assert_allclose(outputs["lambda1"], other.get_outputs()["lambda1"], atol=1e-6)
    np.testing.assert_allclose(outputs["lambda2"], other.get_outputs()["lambda2"], atol=1e-6)


def test_without_the_option_the_start_is_refused() -> None:
    """The same start stops at once by default."""
    x = tc.variable("x", 2)
    solver_class = tc.optimize(
        tc.sum_squares(x), [x], [x >= 0.1], options=tc.OptimizeOptions(verbose_level=0)
    )
    solver = solver_class()
    solver.set(x=np.array([-1.0, 3.0]))
    assert solver.solve().reason == tc.ExitReason.VIOLATED_INEQUALITIES


def test_linear_inequalities_stay_convex() -> None:
    """With linear inequalities the problem with slacks is still proved convex; a curved one makes
    a curved equality, so it is not, and the inertia is counted."""
    x = tc.variable("x", 2)
    options = tc.OptimizeOptions(verbose_level=0, slack_inequalities=True)
    linear = tc.optimize(tc.sum_squares(x), [x], [x >= 0.1], options=options)
    assert linear.convexity.convex and linear.options.affine_step
    curved = projection("python")
    assert not curved.convexity.convex and curved.options.check_inertia


def test_second_order_directions_name_the_slacks() -> None:
    """The check of the curvature covers the slacks too."""
    x = tc.variable("x", 2)
    hessian = tc.variable("Hess_", (8, 8))
    solver_class = tc.optimize(
        tc.sum_squares(x),
        [x],
        [x >= 0.1],
        outputs={"Hess": hessian},
        options=tc.OptimizeOptions(verbose_level=0, slack_inequalities=True),
    )
    assert solver_class.sizes == (4, 2, 2)
    assert solver_class.slacks == {"slack1_": [2]}
    solver = solver_class()
    solver.set(x=np.array([-1.0, 3.0]))
    assert solver.solve().success
    (curvature,) = second_order_directions(solver)
    assert curvature.variables == ["x[0]", "x[1]", "slack1_[0]", "slack1_[1]"]


def test_refused_options() -> None:
    """Games do not have the option, nor problems assumed convex with a curved inequality: the
    error names it (the disk, the second one) and says what to do."""
    with pytest.raises(ValueError, match=r"only for tc\.optimize"):
        tc.MinmaxOptions(slack_inequalities=True)
    with pytest.raises(ValueError, match=r"only for tc\.optimize"):
        tc.EquilibriumOptions(slack_inequalities=True)
    with pytest.raises(ValueError, match=r"as linear: 2 .*by hand.*#optimization-slack-start"):
        projection("python", convexity="assume")


def test_linear_inequalities_assumed_convex() -> None:
    """With linear inequalities, slacks keep a problem convex, so ``convexity="assume"`` is
    accepted, and gives the solution from a start outside them."""
    x, c, A = tc.variable("x", 2), tc.variable("c", 2), tc.variable("A", 2, 2)
    solver = tc.optimize(
        tc.sum_squares(x - c),
        [x],
        [A @ x >= 0.1, x <= 1],
        [c, A],
        outputs={"x": x},
        options=tc.OptimizeOptions(verbose_level=0, slack_inequalities=True, convexity="assume"),
        backend="python",
    )()
    assert solver.options.convexity == "assume"
    solver.set(A=np.eye(2), c=np.array([-1.0, 2.0]), x=np.array([-1.0, 3.0]))
    result = solver.solve()
    assert result.success, result.reason
    np.testing.assert_allclose(solver.get_outputs()["x"], [0.1, 1.0], atol=1e-4)
