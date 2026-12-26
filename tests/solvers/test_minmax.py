"""Min-max solver: port of TensCalc's ``minmaxTest.m`` and a min-max with equality constraints on
both sides, checked against closed forms on both backends.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_optimize import BACKENDS

import pytenscalc as tc

u = tc.variable("u")
d = tc.variable("d")
x = tc.variable("x")
a = tc.variable("a")

# minmaxTest.m: name -> (objective, minimizer's constraints, maximizer's constraints, whether x is
# a maximizer's variable, (u, d) at the saddle point, value)
CASES = {
    "1": (u**2 - 2 * d**2, [], [], False, (0, 0), 0),
    "2": ((u + d + 1) ** 2 - 2 * (d - 1) ** 2, [], [], False, (-2, 1), 0),
    "2.5": ((x + 1) ** 2 - 2 * (d - 1) ** 2, [], [x == u + d], True, (-2, 1), 0),
    "3": ((u + d) ** 2 - 2 * (d + 2) ** 2, [], [d > -1, d < 1], False, (1, -1), -2),
    "3.5": (x**2 - 2 * (d + 2) ** 2, [], [d > -1, d < 1, x == u + d], True, (1, -1), -2),
    "4": ((u + d + 1) ** 2 - 2 * d**2, [u > -0.25, u < 0.25], [], False, (-0.25, 0.75), 1.125),
    "5": ((u + d) ** 2 - 2 * (d + 2) ** 2, [u > -2, u < 2], [d > -1, d < 1], False, (1, -1), -2),
    "5.5": (
        x**2 - 2 * (d + 2) ** 2,
        [u > -2, u < 2],
        [d > -1, d < 1, x == u + d],
        True,
        (1, -1),
        -2,
    ),
}


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("regularization", ["inertia_refinement", "inertia"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_minmax_test_cases(backend, regularization, case, tmp_path):
    objective, min_constraints, max_constraints, with_x, (u_star, d_star), value = CASES[case]
    solver_class = tc.minmax(
        objective, [u], [d, x] if with_x else [d], min_constraints, max_constraints,
        parameters=[a], outputs={"u": u, "d": d, "J": objective},
        options=tc.MinmaxOptions(
            verbose_level=0, scale_inequalities=False,
            regularization=regularization,
        ),
        backend=backend, classname=f"minmax_{case.replace('.', '_')}",
        folder=tmp_path if backend.startswith("c") else None,
    )  # fmt: skip
    solver = solver_class()
    solver.set_a(3.0)
    solver.set_u(0.1)
    solver.set_d(0.1)
    if with_x:
        solver.set_x(0.1)
    assert solver.solve(mu0=1.0, max_iter=30).success
    outputs = solver.get_outputs()
    assert outputs["u"] == pytest.approx(u_star, abs=1e-5)
    assert outputs["d"] == pytest.approx(d_star, abs=1e-5)
    assert outputs["J"] == pytest.approx(value, abs=1e-5)


@pytest.mark.parametrize("case", ["3.5", "4", "5.5"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_minmax_affine_step(backend, case, tmp_path):
    """The cases of ``minmaxTest.m`` with inequalities, with the affine step (not in TensCalc's
    min-max solver)."""
    if backend == "jax":
        pytest.skip("the JAX loop has no affine step")
    objective, min_constraints, max_constraints, with_x, (u_star, d_star), value = CASES[case]
    solver_class = tc.minmax(
        objective, [u], [d, x] if with_x else [d], min_constraints, max_constraints,
        parameters=[a], outputs={"u": u, "d": d, "J": objective},
        options=tc.MinmaxOptions(
            verbose_level=0, regularization="inertia_refinement", scale_inequalities=False,
            affine_step=True,
        ),
        backend=backend, classname=f"minmax_affine_{case.replace('.', '_')}",
        folder=tmp_path if backend.startswith("c") else None,
    )  # fmt: skip
    solver = solver_class()
    solver.set_a(3.0)
    solver.set_u(0.1)
    solver.set_d(0.1)
    if with_x:
        solver.set_x(0.1)
    assert solver.solve(mu0=1.0, max_iter=30).success
    outputs = solver.get_outputs()
    assert outputs["u"] == pytest.approx(u_star, abs=1e-5)
    assert outputs["d"] == pytest.approx(d_star, abs=1e-5)
    assert outputs["J"] == pytest.approx(value, abs=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_minmax_with_equalities_on_both_sides(backend, tmp_path):
    """``min_u max_d |u - c|^2 + u'B d - |d|^2`` with ``sum(u) = 1`` and ``sum(d) = 0``: the saddle
    point solves the (linear) KKT conditions. TensCalc builds ``[Gu,Gd]`` here, not ``[Gu;Gd]``
    (an error of TensCalc)."""
    n, m = 4, 3
    rng = np.random.default_rng(6)
    c0, B0 = rng.standard_normal(n), rng.standard_normal((n, m))
    uu = tc.variable("uu", n)
    dd = tc.variable("dd", m)
    c = tc.variable("c", n)
    B = tc.variable("B", n, m)
    objective = tc.sum_squares(uu - c) + uu @ B @ dd - tc.sum_squares(dd)
    solver_class = tc.minmax(
        objective, [uu], [dd], [tc.sum(uu) == 1], [tc.sum(dd) == 0], parameters=[c, B],
        outputs={"u": uu, "d": dd, "nuU": tc.variable("minimizernu1_")},
        options=tc.MinmaxOptions(verbose_level=0), backend=backend, classname="minmax_eq",
        folder=tmp_path if backend.startswith("c") else None,
    )  # fmt: skip
    solver = solver_class()
    solver.set_c(c0)
    solver.set_B(B0)
    solver.set_uu(np.full(n, 1 / n))
    solver.set_dd(np.zeros(m))
    assert solver.solve(max_iter=50).success
    outputs = solver.get_outputs()
    # 2 (u - c) + B d + nuU 1 = 0, B'u - 2 d + nuD 1 = 0, sum(u) = 1, sum(d) = 0
    kkt = np.block(
        [
            [2 * np.eye(n), B0, np.ones((n, 1)), np.zeros((n, 1))],
            [B0.T, -2 * np.eye(m), np.zeros((m, 1)), np.ones((m, 1))],
            [np.ones((1, n)), np.zeros((1, m + 2))],
            [np.zeros((1, n)), np.ones((1, m)), np.zeros((1, 2))],
        ]
    )
    solution = np.linalg.solve(kkt, np.concatenate([2 * c0, np.zeros(m), [1, 0]]))
    np.testing.assert_allclose(outputs["u"], solution[:n], atol=1e-6)
    np.testing.assert_allclose(outputs["d"], solution[n : n + m], atol=1e-6)
    assert outputs["nuU"] == pytest.approx(solution[n + m], abs=1e-5)


# name -> (objective, check_inertia, expected reason)
INERTIA_CASES = {
    "saddle": (u**2 - d**2, True, tc.ExitReason.SUCCESS),
    "min": (-(u**2) + d**2, True, tc.ExitReason.WRONG_INERTIA),
    "max": (u**2 + d**2, True, tc.ExitReason.WRONG_INERTIA),
    "min, unchecked": (-(u**2) + d**2, False, tc.ExitReason.SUCCESS),
}


@pytest.mark.parametrize("case", list(INERTIA_CASES))
@pytest.mark.parametrize("backend", BACKENDS)
def test_check_inertia(backend, case, tmp_path):
    """``check_inertia``: the stationary point (0, 0) of ``u^2 - d^2`` is a local min-max; that of
    ``-u^2 + d^2`` is not (the minimizer's Hessian is negative), nor is that of ``u^2 + d^2`` (the
    maximizer's is positive). With the multiples fixed, the solver reaches (0, 0) in all of them; with the check it reports ``WRONG_INERTIA`` in the last two, without it a
    success (TensCalc)."""
    objective, check, reason = INERTIA_CASES[case]
    solver_class = tc.minmax(
        objective, [u], [d], outputs={"u": u, "d": d},
        options=tc.MinmaxOptions(
            verbose_level=0, regularization="fixed", check_inertia=check
        ),
        backend=backend, classname=f"minmax_inertia_{case.replace(', ', '_')}",
        folder=tmp_path if backend.startswith("c") else None,
    )  # fmt: skip
    solver = solver_class()
    solver.set_u(0.3)
    solver.set_d(-0.2)
    result = solver.solve(max_iter=30)
    assert result.reason == reason
    outputs = solver.get_outputs()
    assert outputs["u"] == pytest.approx(0, abs=1e-6)
    assert outputs["d"] == pytest.approx(0, abs=1e-6)


@pytest.mark.filterwarnings("ignore::pytenscalc.StructureWarning")
@pytest.mark.parametrize("curvature", [-0.1, 0.1])
@pytest.mark.parametrize("backend", BACKENDS)
def test_check_inertia_large_pivot(backend, curvature, tmp_path):
    """The maximizer's equality on a variable without curvature gives a pivot of 1 / (the multiple
    of the identity) = 1e9, next to which the positive curvature of ``v[1]`` must not count as 0
    (``examples/disturbance_attenuation.py`` had such false successes)."""
    v = tc.variable("v", 3)
    solver_class = tc.minmax(
        u**2 - v[0] ** 2 + curvature * v[1] ** 2, [u], [v],
        max_constraints=[v[0] + v[2] == 0],
        options=tc.MinmaxOptions(verbose_level=0, regularization="fixed"),
        backend=backend, classname="minmax_inertia_large_pivot",
        folder=tmp_path if backend.startswith("c") else None,
    )  # fmt: skip
    solver = solver_class()
    solver.set_u(0.0)
    solver.set_v(np.zeros(3))
    expected = tc.ExitReason.SUCCESS if curvature < 0 else tc.ExitReason.WRONG_INERTIA
    assert solver.solve(max_iter=30).reason == expected


def test_minmax_errors():
    with pytest.raises(ValueError, match="cannot depend on the maximizer"):
        tc.minmax(u**2 - d**2, [u], [d], min_constraints=[u >= d])
    with pytest.raises(ValueError, match="at least one variable"):
        tc.minmax(u**2, [u], [])


@pytest.mark.parametrize("backend", BACKENDS)
def test_scaling_is_transparent(backend, tmp_path):
    """``min_u max_d |u - c|^2 + u'B d - |d|^2`` with ``sum(u) = 1``, ``u >= 0`` and ``d <= -0.1``:
    the duals are those of the constraints as written, whatever the scaling."""
    n, m = 4, 3
    rng = np.random.default_rng(7)
    c0, B0 = np.array([1.0, 0.8, -0.6, 0.1]), rng.standard_normal((n, m))
    uu = tc.variable("uu", n)
    dd = tc.variable("dd", m)
    c = tc.variable("c", n)
    B = tc.variable("B", n, m)
    objective = tc.sum_squares(uu - c) + uu @ B @ dd - tc.sum_squares(dd)
    outputs = {
        "u": uu,
        "d": dd,
        "lambdaU": tc.variable("minimizerlambda1_", n),
        "nuU": tc.variable("minimizernu1_"),
        "lambdaD": tc.variable("maximizerlambda1_", m),
    }
    results = []
    for scale_cost in (0.0, 0.1, 100.0):
        for scale_inequalities in (False, True):
            options = tc.MinmaxOptions(
                verbose_level=0,
                scale_cost=scale_cost,
                scale_inequalities=scale_inequalities,
                gradient_tolerance=1e-10,
                gap_tolerance=1e-10,
            )
            solver_class = tc.minmax(
                objective, [uu], [dd], [tc.sum(uu) == 1, uu >= 0], [dd <= -0.1],
                parameters=[c, B], outputs=outputs, options=options, backend=backend,
                classname=f"scaling_{len(results)}", folder=tmp_path if backend.startswith("c") else None,
            )  # fmt: skip
            solver = solver_class()
            solver.set_c(c0)
            solver.set_B(B0)
            solver.set_uu(np.full(n, 1 / n))
            solver.set_dd(np.full(m, -0.5))
            result = solver.solve(max_iter=100)
            assert result.success, (scale_cost, scale_inequalities)
            values = solver.get_outputs()
            u1, d1 = values["u"], values["d"]
            # stationarity in u of |u - c|^2 + u'B d - lambdaU'u + nuU (sum(u) - 1)
            np.testing.assert_allclose(
                2 * (u1 - c0) + B0 @ d1 - values["lambdaU"] + values["nuU"], 0, atol=1e-7
            )
            # and in d, with the maximizer's dual of -0.1 - d >= 0
            np.testing.assert_allclose(B0.T @ u1 - 2 * d1 - values["lambdaD"], 0, atol=1e-7)
            results.append(values)
    assert np.any(results[0]["lambdaU"] > 1e-3) and np.any(results[0]["lambdaD"] > 1e-3)
    for values in results[1:]:
        for key in outputs:
            np.testing.assert_allclose(values[key], results[0][key], atol=1e-6, err_msg=key)


@pytest.mark.parametrize("backend", BACKENDS)
def test_bilinear_game_without_add_eye(backend, tmp_path):
    """A zero-sum matrix game (bilinear cost: the Newton matrix has zero diagonal blocks) without
    the multiples of the identity: the LDL must postpone the zero pivots (QDLDL, which orders on
    its own, fails on python-scipy, which then takes the C backend's ordering), and on c-blocks
    the stage factorization must see that the rows coupled to the border change along the chain
    of the inequality duals (it failed to generate the code)."""
    if backend == "jax":
        pytest.skip("the JAX loop pivots at run time")
    rows, columns = 12, 6
    A0 = np.random.default_rng(0).random((rows, columns))
    A1 = tc.variable("A1", rows, columns)
    u = tc.variable("u", rows)
    d = tc.variable("d", columns)
    J1 = u @ A1 @ d
    solver = tc.minmax(
        objective=J1,
        min_variables=[u],
        max_variables=[d],
        min_constraints=[tc.sum(u) == 1, u >= 0],
        max_constraints=[tc.sum(d) == 1, d >= 0],
        parameters=[A1],
        outputs={"J": J1, "u": u, "d": d},
        options=tc.MinmaxOptions(verbose_level=0, regularization="none"),
        backend=backend,
        classname="bilinear_game",
        folder=tmp_path if backend.startswith("c") else None,
    )()
    solver.set_A1(A0)
    solver.set_u(np.full(rows, 1 / rows))
    solver.set_d(np.full(columns, 1 / columns))
    assert solver.solve(mu0=1.0, max_iter=30).success
    outputs = solver.get_outputs()
    # neither player gains by deviating
    assert np.max(A0.T @ outputs["u"]) == pytest.approx(outputs["J"], abs=1e-5)
    assert np.min(A0 @ outputs["d"]) == pytest.approx(outputs["J"], abs=1e-5)
