"""Equilibrium solver: ports of TensCalc's ``TCgames.m`` (reduced sizes) and a game with latent
variables, checked against SciPy and closed forms on both backends.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.optimize
from test_optimize import BACKENDS

import pytenscalc as tc

QUIET = tc.EquilibriumOptions(verbose_level=0)


def _make_solver(backend: str, tmp_path, name: str, **kwargs) -> object:
    kwargs.setdefault("options", QUIET)
    folder = tmp_path if backend.startswith("c") else None
    return tc.equilibrium(backend=backend, classname=name, folder=folder, **kwargs)()


@pytest.mark.parametrize("backend", BACKENDS)
def test_matrix_game(backend, tmp_path):
    """``TCgames.m``: mixed policies of a zero-sum matrix game, against the value of the linear
    program."""
    rows, columns = 12, 6
    A0 = np.random.default_rng(0).random((rows, columns))
    A1 = tc.variable("A1", rows, columns)
    u = tc.variable("u", rows)
    d = tc.variable("d", columns)
    J1 = u @ A1 @ d
    solver = _make_solver(
        backend, tmp_path, "matrix_game", objective1=J1, objective2=-J1, variables1=[u],
        variables2=[d], constraints1=[tc.sum(u) == 1, u >= 0],
        constraints2=[tc.sum(d) == 1, d >= 0], parameters=[A1],
        outputs={"u": u, "d": d, "J": J1, "P1lambda": tc.variable("P1lambda1_", rows)},
    )  # fmt: skip
    solver.set_A1(A0)
    solver.set_u(np.full(rows, 1 / rows))
    solver.set_d(np.full(columns, 1 / columns))
    result = solver.solve(mu0=1.0, max_iter=30)
    assert result.status == 0
    outputs = solver.get_outputs()
    value = scipy.optimize.linprog(
        np.r_[np.zeros(rows), 1.0],
        A_ub=np.c_[A0.T, -np.ones(columns)],
        b_ub=np.zeros(columns),
        A_eq=np.r_[np.ones(rows), 0.0][None, :],
        b_eq=[1.0],
        bounds=[(0, None)] * rows + [(None, None)],
    ).fun
    assert outputs["J"] == pytest.approx(value, abs=1e-5)
    # neither player gains by deviating
    assert np.max(A0.T @ outputs["u"]) == pytest.approx(value, abs=1e-5)
    assert np.min(A0 @ outputs["d"]) == pytest.approx(value, abs=1e-5)
    assert np.all(outputs["P1lambda"] > 0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_quadratic_saddle(backend, tmp_path):
    """``TCgames.m``: quadratic game with box constraints; closed form ``u = 1``, ``d = -1/9``."""
    N = 20
    u = tc.variable("u", N)
    d = tc.variable("d", N)
    Ju = tc.norm2(u + d - 2) - 10 * tc.norm2(d)
    solver = _make_solver(
        backend, tmp_path, "quadratic_saddle", objective1=Ju, objective2=-Ju, variables1=[u],
        variables2=[d], constraints1=[u >= -1, u <= 1], constraints2=[d >= -1, d <= 1],
        outputs={"u": u, "d": d, "J": Ju},
    )  # fmt: skip
    solver.set_u(np.full(N, 0.5))
    solver.set_d(np.full(N, 0.5))
    assert solver.solve(mu0=1.0, max_iter=30).status == 0
    outputs = solver.get_outputs()
    np.testing.assert_allclose(outputs["u"], 1.0, atol=1e-6)
    np.testing.assert_allclose(outputs["d"], -1 / 9, atol=1e-6)
    assert outputs["J"] == pytest.approx(N * 10 / 9, rel=1e-6)


@pytest.mark.parametrize("use_ldl", [False, True])
@pytest.mark.parametrize("backend", BACKENDS)
def test_latent_variables(backend, use_ldl, tmp_path):
    """Latent ``x = u + d``; player 1 minimizes ``|x - 1|^2 + |u|^2``, player 2
    ``|x + 1|^2 + |d|^2``: the equilibrium is ``u = 1``, ``d = -1``, ``x = 0``."""
    n = 3
    u = tc.variable("u", n)
    d = tc.variable("d", n)
    x = tc.variable("x", n)
    solver = _make_solver(
        backend, tmp_path, "latent", objective1=tc.norm2(x - 1) + tc.norm2(u),
        objective2=tc.norm2(x + 1) + tc.norm2(d), variables1=[u], variables2=[d],
        latent_variables=[x], latent_constraints=[x == u + d],
        outputs={"u": u, "d": d, "x": x, "nu1": tc.variable("P1xnu1_", n)},
        options=tc.EquilibriumOptions(verbose_level=0, use_ldl=use_ldl),
    )  # fmt: skip
    solver.set_u(np.zeros(n))
    solver.set_d(np.zeros(n))
    solver.set_x(np.zeros(n))
    assert solver.solve(max_iter=30).status == 0
    outputs = solver.get_outputs()
    np.testing.assert_allclose(outputs["u"], 1.0, atol=1e-6)
    np.testing.assert_allclose(outputs["d"], -1.0, atol=1e-6)
    np.testing.assert_allclose(outputs["x"], 0.0, atol=1e-6)
    # stationarity of player 1 in x: 2 (x - 1) + nu = 0 with H = x - u - d
    np.testing.assert_allclose(outputs["nu1"], 2.0, atol=1e-6)


def test_equilibrium_errors():
    u = tc.variable("u", 2)
    d = tc.variable("d", 2)
    x = tc.variable("x", 2)
    with pytest.raises(ValueError, match="latent constraints cannot be inequalities"):
        tc.equilibrium(
            tc.norm2(u), tc.norm2(d), [u], [d], latent_variables=[x], latent_constraints=[x >= u]
        )
    with pytest.raises(ValueError, match="must match"):
        tc.equilibrium(
            tc.norm2(u), tc.norm2(d), [u], [d], latent_variables=[x],
            latent_constraints=[x[0] == u[0]],
        )  # fmt: skip
    with pytest.raises(ValueError, match="player 2"):
        tc.equilibrium(tc.norm2(u), d, [u], [d])
    with pytest.raises(NotImplementedError):
        tc.EquilibriumOptions(smaller_newton_matrix=True)
    with pytest.raises(ValueError):
        tc.EquilibriumOptions(lu_pivot_threshold=-1.0)
    with pytest.raises(ValueError):
        tc.EquilibriumOptions(lu_refinement_steps=-1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_scaling_is_transparent(backend, tmp_path):
    """The duals of each player are those of the constraints as written, whatever the scaling:
    they satisfy each player's stationarity condition and agree across the scaling options."""
    rows, columns = 5, 3
    A0 = np.random.default_rng(1).random((rows, columns))
    A1 = tc.variable("A1", rows, columns)
    u = tc.variable("u", rows)
    d = tc.variable("d", columns)
    J1 = u @ A1 @ d
    outputs = {
        "u": u,
        "d": d,
        "P1lambda": tc.variable("P1lambda1_", rows),
        "P1nu": tc.variable("P1nu1_"),
        "P2lambda": tc.variable("P2lambda1_", columns),
        "P2nu": tc.variable("P2nu1_"),
    }
    results = []
    for scale_cost in (0.0, 0.1, 100.0):
        for scale_inequalities in (False, True):
            options = tc.EquilibriumOptions(
                verbose_level=0,
                scale_cost=scale_cost,
                scale_inequalities=scale_inequalities,
                grad_tolerance=1e-9,
                desired_duality_gap=1e-9,
            )
            solver = _make_solver(
                backend, tmp_path, f"scaling_{len(results)}", objective1=J1, objective2=-J1,
                variables1=[u], variables2=[d], constraints1=[tc.sum(u) == 1, u >= 0],
                constraints2=[tc.sum(d) == 1, d >= 0], parameters=[A1], outputs=outputs,
                options=options,
            )  # fmt: skip
            solver.set_A1(A0)
            solver.set_u(np.full(rows, 1 / rows))
            solver.set_d(np.full(columns, 1 / columns))
            result = solver.solve(mu0=1.0, max_iter=100)
            assert result.status == 0, (scale_cost, scale_inequalities)
            values = solver.get_outputs()
            # stationarity of each player's Lagrangian J - lambda'u + nu (sum(u) - 1)
            np.testing.assert_allclose(
                A0 @ values["d"] - values["P1lambda"] + values["P1nu"], 0, atol=1e-7
            )
            np.testing.assert_allclose(
                -A0.T @ values["u"] - values["P2lambda"] + values["P2nu"], 0, atol=1e-7
            )
            results.append(values)
    for values in results[1:]:
        for key in outputs:
            np.testing.assert_allclose(values[key], results[0][key], atol=1e-6, err_msg=key)
