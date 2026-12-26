"""Tests of ``second_order_directions``: the curvatures of each player's reduced Hessian against
those computed from the problem's own Hessian, and the hint printed after a wrong inertia."""

import numpy as np
import pytest
import scipy.linalg

import pytenscalc as tc
from pytenscalc.debugging import describe_second_order, second_order_directions
from pytenscalc.debugging.second_order import _reduced

BACKENDS = ["python", "c"]


def _folder(backend: str, tmp_path):
    return tmp_path if backend.startswith("c") else None


@pytest.mark.parametrize("scale_cost", [0.0, 10.0])
@pytest.mark.parametrize("backend", BACKENDS)
def test_optimize_saddle(backend, scale_cost, tmp_path, capsys):
    """``x0^2 - x1^2`` from (0.5, 0), which converges to (0, 0): a stationary point, not a minimum. The wrong direction is
    ``x[1]``, with curvature -2 whatever the cost's scale; the summary names the function. (The
    default rule does not stop there: :func:`test_default_rule_refuses_a_saddle`.)"""
    x = tc.variable("x", 2)
    newton = tc.variable("Hess_", 2, 2)
    solver_class = tc.optimize(
        x[0] ** 2 - x[1] ** 2, [x], outputs={"Hess": newton},
        options=tc.OptimizeOptions(
            verbose_level=2, check_inertia=True, scale_cost=scale_cost, regularization="curvature"
        ),
        backend=backend, classname="second_order_saddle", folder=_folder(backend, tmp_path),
    )  # fmt: skip
    solver = solver_class()
    solver.set_x(np.array([0.5, 0.0]))
    capsys.readouterr()
    result = solver.solve(max_iter=30)
    assert result.reason == tc.ExitReason.WRONG_INERTIA
    if backend == "python":  # the C loop prints from C, which capsys does not see
        assert "second_order_directions(solver)" in capsys.readouterr().out
    (minimizer,) = second_order_directions(solver)
    assert minimizer.player == "minimizer"
    assert minimizer.wrong == 1
    assert minimizer.curvatures == pytest.approx([-2, 2], abs=1e-6)
    assert abs(minimizer.directions[:, 0]) == pytest.approx([0, 1], abs=1e-8)
    assert minimizer.variables == ["x[0]", "x[1]"]
    assert "x[1] " in minimizer.describe()


@pytest.mark.parametrize("backend", BACKENDS)
def test_default_rule_refuses_a_saddle(backend, tmp_path):
    """The same start with the default ``regularization``: the multiple of the Hessian stays large
    at the saddle, so the solver does not report success (nor leaves it: the gradient along
    ``x[1]`` is exactly 0). From a start next to it, the cost decreases without bound."""
    x = tc.variable("x", 2)
    solver = tc.optimize(
        x[0] ** 2 - x[1] ** 2, [x], outputs={"x": x, "Hess": tc.variable("Hess_", 2, 2)},
        options=tc.OptimizeOptions(verbose_level=0),
        backend=backend, classname="default_saddle", folder=_folder(backend, tmp_path),
    )()  # fmt: skip
    solver.set_x(np.array([0.5, 0.0]))
    result = solver.solve(max_iter=30)
    assert result.reason == tc.ExitReason.MAX_ITERATIONS and "regularization" in result.unmet
    # the curvatures are those of the problem, without the large multiple that the solver added
    (minimizer,) = second_order_directions(solver)
    assert minimizer.curvatures == pytest.approx([-2, 2], abs=1e-6)
    solver.set_x(np.array([0.5, 1e-6]))
    solver.solve(max_iter=30)
    assert abs(solver.get_outputs()["x"][1]) > 1e-3


@pytest.mark.parametrize("backend", BACKENDS)
def test_optimize_equalities_and_inequalities(backend, tmp_path):
    """``x0^2 - x1^2 + 5 x2^2`` with ``x1 = x2`` and ``x0 >= -1``: a minimum. On the directions
    that keep ``x1 = x2`` the curvatures are 2 (``x0``, plus the barrier's, small) and 4
    (``(x1 + x2) / sqrt(2)``)."""
    x = tc.variable("x", 3)
    newton = tc.variable("Hess_", 5, 5)
    solver_class = tc.optimize(
        x[0] ** 2 - x[1] ** 2 + 5 * x[2] ** 2, [x], [x[1] == x[2], x[0] >= -1],
        outputs={"Hess": newton}, options=tc.OptimizeOptions(verbose_level=0),
        backend=backend, classname="second_order_constrained", folder=_folder(backend, tmp_path),
    )  # fmt: skip
    solver = solver_class()
    solver.set_x(np.array([0.5, 0.2, 0.2]))
    assert solver.solve().success
    (minimizer,) = second_order_directions(solver)
    assert minimizer.wrong == 0
    assert minimizer.curvatures == pytest.approx([2, 4], abs=1e-5)
    assert abs(minimizer.directions[:, 1]) == pytest.approx([0, 2**-0.5, 2**-0.5], abs=1e-6)


def _minmax_expected(Q: np.ndarray, n: int, Gu: np.ndarray, Gd: np.ndarray):
    """The curvatures of a quadratic min-max ``z'Q z / 2`` with linear equalities, from ``Q``:
    the maximizer's on the null space of ``Gd``; the minimizer's with ``d`` maximized on it,
    on the null space of ``Gu``."""
    Nd = scipy.linalg.null_space(Gd)
    Nu = scipy.linalg.null_space(Gu)
    Q_uu, Q_ud, Q_dd = Q[:n, :n], Q[:n, n:], Q[n:, n:]
    maximizer = np.linalg.eigvalsh(Nd.T @ Q_dd @ Nd)
    effective = Q_uu - Q_ud @ Nd @ np.linalg.solve(Nd.T @ Q_dd @ Nd, Nd.T @ Q_ud.T)
    minimizer = np.linalg.eigvalsh(Nu.T @ effective @ Nu)
    return maximizer, minimizer


@pytest.mark.parametrize("wrong", [False, True])
@pytest.mark.parametrize("backend", BACKENDS)
def test_minmax(backend, wrong, tmp_path):
    """A quadratic min-max in 3 + 3 variables with one equality per player and inactive bounds:
    the curvatures match those computed from the cost's Hessian; with a negative weight on
    ``u[2]^2``, the minimizer's reduced Hessian is indefinite and its wrong direction is found."""
    n = 3
    rng = np.random.default_rng(3)
    coupling = rng.standard_normal((n, n)) * 0.3
    weights = np.array([1.0, 1.0, -1.0 if wrong else 1.0])
    Q = np.block([[2 * np.diag(weights), coupling], [coupling.T, -2 * np.eye(n)]])
    Gu = np.ones((1, n))
    Gd = np.array([[1.0, -1.0, 0.0]])
    u = tc.variable("u", n)
    d = tc.variable("d", n)
    objective = tc.tensor_sum(tc.constant(weights) * u * u) - tc.sum_squares(d)
    objective = objective + u @ tc.constant(coupling) @ d
    newton = tc.variable("Hess_", 2 * n + 2 + 2, 2 * n + 2 + 2)
    solver_class = tc.minmax(
        objective, [u], [d],
        min_constraints=[tc.tensor_sum(u) == 1, u[0] >= -10],
        max_constraints=[d[0] == d[1], d[2] <= 10],
        outputs={"Hess": newton},
        options=tc.MinmaxOptions(verbose_level=0, regularization="fixed"),
        backend=backend, classname=f"second_order_minmax_{wrong:d}",
        folder=_folder(backend, tmp_path),
    )  # fmt: skip
    solver = solver_class()
    solver.set_u(np.full(n, 1 / n))
    solver.set_d(np.zeros(n))
    assert solver.solve(max_iter=50).reason in (tc.ExitReason.SUCCESS, tc.ExitReason.WRONG_INERTIA)
    maximizer, minimizer = second_order_directions(solver)
    expected_max, expected_min = _minmax_expected(Q, n, Gu, Gd)
    # the inactive bounds add their barrier curvature, small at the solution
    assert np.sort(maximizer.curvatures) == pytest.approx(expected_max, abs=1e-4)
    assert np.sort(minimizer.curvatures) == pytest.approx(expected_min, abs=1e-4)
    assert maximizer.wrong == 0
    assert minimizer.wrong == int(np.sum(expected_min <= 0))
    assert (minimizer.wrong > 0) == wrong
    assert maximizer.variables == ["d[0]", "d[1]", "d[2]"]
    text = describe_second_order(solver)
    assert text.startswith("maximizer: 0 of 2 curvatures not negative")


def test_nearly_active_inequalities():
    """The curvature ``lambda / F`` of an inequality at its bound (here 1e13) must not hide the small
    ones of the block that is eliminated: the maximizer's response to ``u`` has a curvature of 1e-3
    along ``d[1]``, and the minimizer's reduced curvature is ``1 - 0.1**2 / -1e-3 = 11``."""
    matrix = np.array(  # in u, d[0], d[1]
        [[1.0, 0.0, 0.1], [0.0, -1e13, 0.0], [0.1, 0.0, -1e-3]]
    )
    keep, eliminated = np.array([0]), np.array([1, 2])
    none = np.array([], dtype=int)
    complement, _ = _reduced(matrix, (keep, keep), (eliminated, eliminated), none)
    assert complement[0, 0] == pytest.approx(11.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_equilibrium_with_latent_variables(backend, tmp_path):
    """Player 1 minimizes ``u^2 + x^2 + u d`` over ``(u, x)``, player 2 ``d^2 - 3 x^2`` over
    ``(d, x)``, with ``x = u + d``: along ``(1, 1) / sqrt(2)``, the only direction that keeps
    the latent constraint, player 1's curvature is 2 and player 2's is -2 (not a minimum)."""
    u = tc.variable("u")
    d = tc.variable("d")
    x = tc.variable("x")
    # rows: Lf_u, Lg_d, Lf_x, Lg_x, Gu (0), Gd (0), H, Fu; size 1 + 1 + 1 + 1 + 1 + 1 = 6
    newton = tc.variable("Hess_", 6, 6)
    solver_class = tc.equilibrium(
        objective1=u**2 + x**2 + u * d, objective2=d**2 - 3 * x**2,
        variables1=[u], variables2=[d], latent_variables=[x],
        latent_constraints=[x == u + d], constraints1=[u >= -10],
        outputs={"Hess": newton}, options=tc.EquilibriumOptions(verbose_level=0),
        backend=backend, classname="second_order_equilibrium", folder=_folder(backend, tmp_path),
    )  # fmt: skip
    solver = solver_class()
    solver.set(u=0.1, d=0.1, x=0.2)
    assert solver.solve(max_iter=50).success
    player1, player2 = second_order_directions(solver)
    assert (player1.player, player2.player) == ("player 1", "player 2")
    assert player1.curvatures == pytest.approx([2], abs=1e-5)
    assert player2.curvatures == pytest.approx([-2], abs=1e-5)
    assert (player1.wrong, player2.wrong) == (0, 1)
    assert player1.variables == ["u", "x"]
    assert abs(player2.directions[:, 0]) == pytest.approx([2**-0.5, 2**-0.5], abs=1e-6)


def test_without_the_newton_matrix():
    x = tc.variable("x", 2)
    solver_class = tc.optimize(
        tc.sum_squares(x), [x], options=tc.OptimizeOptions(verbose_level=0), cache=False
    )
    solver = solver_class()
    solver.set_x(np.ones(2))
    solver.solve()
    with pytest.raises(ValueError, match="no output Hess_"):
        second_order_directions(solver)
    (minimizer,) = second_order_directions(solver, newton_matrix=2 * np.eye(2))
    assert minimizer.curvatures == pytest.approx([2, 2])
