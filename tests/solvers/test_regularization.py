"""The option ``regularization="inertia_refinement"``: the multiples of the identity of the Newton matrix, the
Hessian's from the inertia and the equalities' from the barrier parameter and the accuracy."""

from __future__ import annotations

import numpy as np
import pytest
from test_minmax import CASES as MINMAX_CASES
from test_optimize import BACKENDS

import pytenscalc as tc
from pytenscalc.solvers.ipm_solver import DELTA_G_FLOOR, MINMAX_DELTA_FLOOR

# (convexity="ignore": the rule with its counts of the pivots, also on convex problems)
OPTIONS = tc.OptimizeOptions(
    verbose_level=0, regularization="inertia_refinement", convexity="ignore"
)
MINMAX_OPTIONS = tc.MinmaxOptions(verbose_level=0, regularization="inertia_refinement")
N_VARIABLES, N_EQUALITIES = 6, 2


def _folder(backend: str, tmp_path):
    return tmp_path if backend.startswith("c") else None


@pytest.mark.parametrize("scale", [1.0, 1e3])
@pytest.mark.parametrize("backend", BACKENDS)
def test_equalities(backend, scale, tmp_path):
    """Least squares with equalities, in two units of the equalities: the solution of its linear
    KKT conditions, with no multiple on the Hessian, whose curvature is right."""
    rng = np.random.default_rng(3)
    c0 = rng.standard_normal(N_VARIABLES)
    A0 = rng.standard_normal((N_EQUALITIES, N_VARIABLES))
    b0 = rng.standard_normal(N_EQUALITIES)
    x = tc.variable("x", N_VARIABLES)
    c = tc.variable("c", N_VARIABLES)
    A = tc.variable("A", N_EQUALITIES, N_VARIABLES)
    b = tc.variable("b", N_EQUALITIES)
    size = 2 * N_VARIABLES + N_EQUALITIES
    solver_class = tc.optimize(
        tc.sum_squares(x - c), [x], [scale * (A @ x) == scale * b, x >= -10], parameters=[c, A, b],
        outputs={
            "x": x,
            "Hess": tc.variable("Hess_", size, size),
            "delta_u": tc.variable("addEye2HessianU_"),
            "delta_g": tc.variable("addEye2HessianEq_"),
        },
        options=OPTIONS, backend=backend, classname=f"inertia_qp_{int(scale)}",
        folder=_folder(backend, tmp_path),
    )  # fmt: skip
    solver = solver_class()
    solver.set(c=c0, A=A0, b=b0, x=np.zeros(N_VARIABLES))
    assert solver.solve(mu0=1.0, max_iter=50).success
    outputs = solver.get_outputs()
    kkt = np.block([[2 * np.eye(N_VARIABLES), A0.T], [A0, np.zeros((N_EQUALITIES,) * 2)]])
    solution = np.linalg.solve(kkt, np.concatenate([2 * c0, b0]))[:N_VARIABLES]
    np.testing.assert_allclose(outputs["x"], solution, atol=1e-5)
    assert outputs["delta_u"] == 0
    assert outputs["delta_g"] >= DELTA_G_FLOOR
    rows = slice(N_VARIABLES, N_VARIABLES + N_EQUALITIES)
    np.testing.assert_allclose(
        np.diag(outputs["Hess"][rows, rows]),
        -outputs["delta_g"] * scale**2 * (A0**2).sum(axis=1),
        rtol=1e-9,
    )
    # the pivots' signs are the eigenvalues' (Sylvester's law of inertia)
    eigenvalues = np.linalg.eigvalsh(outputs["Hess"])
    counts = [int(v) for v in solver._get_hessian_inertia()]
    assert counts == [np.sum(eigenvalues > 0), np.sum(eigenvalues < 0)]
    assert counts == [N_VARIABLES, N_VARIABLES + N_EQUALITIES]


def _double_well(backend: str, tmp_path):
    """``min sum(x^4 - x^2)`` with ``-2 <= x <= 2``: a maximum at 0, minima at +-1/sqrt(2)."""
    x = tc.variable("x", 2)
    return tc.optimize(
        tc.sum(x**4 - x**2), [x], [x >= -2, x <= 2],
        outputs={"x": x, "delta_u": tc.variable("addEye2HessianU_")},
        options=OPTIONS, backend=backend, classname="inertia_double_well",
        folder=_folder(backend, tmp_path),
    )()  # fmt: skip


@pytest.mark.parametrize("backend", BACKENDS)
def test_negative_curvature(backend, tmp_path):
    """Next to a maximum, the multiple of the Hessian grows until the inertia is that of a
    minimum; the solver reaches a minimum, where the multiple is 0 or small."""
    solver = _double_well(backend, tmp_path)
    start = np.array([0.1, -0.1])
    solver.set_x(start)
    solver.solve(mu0=1e-3, max_iter=1)
    assert solver.get_outputs()["delta_u"] > 0
    assert int(solver._get_hessian_inertia()[0]) == 2
    solver.set_x(start)
    assert solver.solve(mu0=1e-3, max_iter=100).success
    outputs = solver.get_outputs()
    np.testing.assert_allclose(np.abs(outputs["x"]), np.sqrt(0.5), atol=1e-3)
    assert outputs["delta_u"] <= OPTIONS.regularization_tolerance


@pytest.mark.parametrize("backend", BACKENDS)
def test_redundant_equalities(backend, tmp_path):
    """An equality written twice: the multiple of the equalities, never 0, keeps the Newton
    matrix regular."""
    x = tc.variable("x", 3)
    solver_class = tc.optimize(
        tc.sum_squares(x), [x], [tc.sum(x) == 3, 2 * tc.sum(x) == 6, x >= 0], outputs={"x": x},
        options=OPTIONS, backend=backend, classname="inertia_redundant",
        folder=_folder(backend, tmp_path),
    )  # fmt: skip
    solver = solver_class()
    solver.set_x(np.array([0.5, 0.7, 0.9]))
    assert solver.solve(mu0=1.0, max_iter=50).success
    np.testing.assert_allclose(solver.get_outputs()["x"], np.ones(3), atol=1e-4)


@pytest.mark.parametrize("affine_step", [False, True])
def test_python_and_c_loops(affine_step, tmp_path):
    """The Python and C loops take the same steps, with and without the affine step."""
    rng = np.random.default_rng(3)
    Q0 = rng.standard_normal((5, 5))
    Q0 = Q0 + Q0.T  # indefinite
    x = tc.variable("x", 5)
    Q = tc.variable("Q", 5, 5)
    results = []
    for backend in ("python-sparse", "c"):
        solver_class = tc.optimize(
            x @ Q @ x, [x], [tc.sum(x) == 1, x >= 0, x <= 1], parameters=[Q], outputs={"x": x},
            options=tc.OptimizeOptions(
                verbose_level=0, regularization="inertia_refinement", affine_step=affine_step
            ),
            backend=backend, classname=f"inertia_loops_{int(affine_step)}",
            folder=_folder(backend, tmp_path),
        )  # fmt: skip
        solver = solver_class()
        solver.set(Q=Q0, x=np.full(5, 0.2) + 0.01 * np.arange(5))
        result = solver.solve(mu0=1.0, max_iter=100)
        assert result.success
        results.append((result.iterations, solver.get_outputs()["x"]))
    assert results[0][0] == results[1][0]
    np.testing.assert_allclose(results[0][1], results[1][1], atol=1e-6)


@pytest.mark.parametrize("backend", ["python", "c"])  # JAX: double precision only
def test_single_precision(backend, tmp_path):
    """The option with ``precision="single"``."""
    x = tc.variable("x", 4)
    solver_class = tc.optimize(
        tc.sum_squares(x - 1), [x], [tc.sum(x) == 2, x >= 0], outputs={"x": x},
        options=tc.OptimizeOptions(
            verbose_level=0, regularization="inertia_refinement", precision="single",
            gradient_tolerance=1e-3, equalities_tolerance=1e-3, gap_tolerance=1e-3,
        ),
        backend=backend, classname="inertia_single", folder=_folder(backend, tmp_path),
    )  # fmt: skip
    solver = solver_class()
    solver.set_x(np.full(4, 0.1))
    assert solver.solve(mu0=1.0, max_iter=50).success
    np.testing.assert_allclose(solver.get_outputs()["x"], 0.5, atol=2e-3)


MINMAX_OUTPUTS = {
    "delta_u": tc.variable("addEye2HessianU_"),
    "delta_d": tc.variable("addEye2HessianD_"),
    "delta_g": tc.variable("addEye2HessianEq_"),
}


def _counts(matrix: np.ndarray) -> list[int]:
    """The numbers of positive and negative eigenvalues of a symmetric matrix."""
    eigenvalues = np.linalg.eigvalsh(matrix)
    return [int(np.sum(eigenvalues > 0)), int(np.sum(eigenvalues < 0))]


@pytest.mark.parametrize("backend", BACKENDS)
def test_minmax_equalities(backend, tmp_path):
    """A convex-concave quadratic game with equalities of both players, the maximizer's coupled
    with the minimizer's variables: the solution of its linear KKT conditions, no multiple on the
    Hessians, and the equalities' multiples with the signs of each player's pivots."""
    n, m = 4, 3
    rng = np.random.default_rng(6)
    c0, B0, C0 = rng.standard_normal(n), rng.standard_normal((n, m)), rng.standard_normal(n)
    u, d = tc.variable("u", n), tc.variable("d", m)
    c, B, C = tc.variable("c", n), tc.variable("B", n, m), tc.variable("C", n)
    size = n + m + 2 + n
    solver_class = tc.minmax(
        tc.sum_squares(u - c) + u @ B @ d - tc.sum_squares(d), [u], [d],
        [10 * tc.sum(u) == 10, u >= -10], [tc.sum(d) == C @ u], parameters=[c, B, C],
        outputs={
            "u": u, "d": d, "Hess": tc.variable("Hess_", size, size),
            "HessD": tc.variable("HessD_", m + 1, m + 1), **MINMAX_OUTPUTS,
        },
        options=MINMAX_OPTIONS, backend=backend, classname="separate_minmax_qp",
        folder=_folder(backend, tmp_path),
    )  # fmt: skip
    solver = solver_class()
    solver.set(c=c0, B=B0, C=C0, u=np.zeros(n), d=np.zeros(m))
    assert solver.solve(mu0=1.0, max_iter=50).success
    outputs = solver.get_outputs()
    # 2 (u - c) + B d + nuU 1 - nuD C = 0, B'u - 2 d + nuD 1 = 0, sum(u) = 1, sum(d) = C'u
    G = np.vstack([np.r_[np.ones(n), np.zeros(m)], np.r_[-C0, np.ones(m)]])
    kkt = np.block(
        [[np.block([[2 * np.eye(n), B0], [B0.T, -2 * np.eye(m)]]), G.T], [G, np.zeros((2, 2))]]
    )
    solution = np.linalg.solve(kkt, np.concatenate([2 * c0, np.zeros(m), [1, 0]]))
    np.testing.assert_allclose(outputs["u"], solution[:n], atol=1e-5)
    np.testing.assert_allclose(outputs["d"], solution[n : n + m], atol=1e-5)
    assert outputs["delta_u"] == outputs["delta_d"] == MINMAX_DELTA_FLOOR
    assert outputs["delta_g"] >= DELTA_G_FLOOR
    rows = slice(n + m, n + m + 2)
    size_d = m + C0 @ C0
    np.testing.assert_allclose(
        np.diag(outputs["Hess"][rows, rows]), outputs["delta_g"] * np.array([-100 * n, size_d]),
        rtol=1e-9,
    )  # fmt: skip
    # the maximizer's block is a block of the Newton matrix
    keep = [*range(n, n + m), n + m + 1]
    np.testing.assert_allclose(outputs["HessD"], outputs["Hess"][np.ix_(keep, keep)], rtol=1e-12)
    # the pivots' signs are the eigenvalues'
    assert [int(v) for v in solver._get_hessian_inertia()] == _counts(outputs["Hess"])
    assert [int(v) for v in solver._get_hessian_d_inertia()] == _counts(outputs["HessD"])
    assert _counts(outputs["Hess"]) == [n + 1, m + 1 + n]
    assert _counts(outputs["HessD"]) == [1, m]


@pytest.mark.parametrize("backend", BACKENDS)
def test_minmax_wrong_curvature(backend, tmp_path):
    """Next to a point where both players' curvatures are wrong, both multiples grow until the two
    inertias are those of a local min-max, and the solver reaches one."""
    u, d = tc.variable("u", 2), tc.variable("d", 2)
    objective = tc.sum(u**4 - u**2) - tc.sum(d**4 - d**2) + 0.1 * u @ d
    solver = tc.minmax(
        objective, [u], [d], [u >= -2, u <= 2], [d >= -2, d <= 2],
        outputs={"u": u, "d": d, **MINMAX_OUTPUTS},
        options=MINMAX_OPTIONS, backend=backend, classname="separate_minmax_wells",
        folder=_folder(backend, tmp_path),
    )()  # fmt: skip
    start = {"u": np.array([0.1, -0.1]), "d": np.array([0.1, 0.12])}
    solver.set(**start)
    solver.solve(mu0=1e-3, max_iter=1)
    outputs = solver.get_outputs()
    assert outputs["delta_u"] > 0 and outputs["delta_d"] > 0
    assert int(solver._get_hessian_inertia()[0]) == solver.inertia_desired[0]
    assert int(solver._get_hessian_d_inertia()[1]) == solver.inertia_desired[1]
    solver.set(**start)
    assert solver.solve(mu0=1e-3, max_iter=100).success
    outputs = solver.get_outputs()
    # stationary, away from the center: |4 x^3 - 2 x| = 0.1 |y|, near 1 / sqrt(2)
    np.testing.assert_allclose(np.abs(outputs["u"]), np.sqrt(0.5), atol=0.05)
    np.testing.assert_allclose(np.abs(outputs["d"]), np.sqrt(0.5), atol=0.05)


@pytest.mark.parametrize("rule", ["inertia_refinement", "inertia", "fixed"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_minmax_redundant_equalities(backend, rule, tmp_path):
    """Each player's equality written twice: the multiples, with each player's sign, keep the
    Newton matrix regular and with the inertia of a min-max, with both rules and without the
    adjustment (``"fixed"``). With TensCalc's sign, the maximizer's repeated equality left a pivot of
    the wrong sign."""
    options = MINMAX_OPTIONS
    if rule != "inertia_refinement":
        options = tc.MinmaxOptions(verbose_level=0, regularization=rule)
    u, d = tc.variable("u", 3), tc.variable("d", 3)
    solver = tc.minmax(
        tc.sum_squares(u) + u @ d - tc.sum_squares(d), [u], [d],
        [tc.sum(u) == 3, 2 * tc.sum(u) == 6, u >= 0],
        [tc.sum(d) == 3, 2 * tc.sum(d) == 6, d >= 0],
        outputs={"u": u, "d": d, **MINMAX_OUTPUTS}, options=options, backend=backend,
        classname=f"{rule}_minmax_redundant", folder=_folder(backend, tmp_path),
    )()  # fmt: skip
    solver.set(u=np.array([0.5, 0.7, 0.9]), d=np.array([0.9, 0.5, 0.7]))
    assert solver.solve(mu0=1.0, max_iter=50).success
    outputs = solver.get_outputs()
    np.testing.assert_allclose(outputs["u"], np.ones(3), atol=1e-4)
    np.testing.assert_allclose(outputs["d"], np.ones(3), atol=1e-4)
    if rule == "inertia_refinement":
        assert outputs["delta_u"] == outputs["delta_d"] == MINMAX_DELTA_FLOOR
    else:
        assert max(outputs["delta_u"], outputs["delta_d"]) <= 1e-9


@pytest.mark.parametrize("backend", BACKENDS)
def test_minmax_inertia_zero_pivot(backend, tmp_path):
    """With ``"inertia"``, a pivot of the Newton matrix that is exactly 0 counts as missing: the
    minimizer's Hessian is ``x^2 - 2 = -1`` at the start, and its multiple 1 makes it 0."""
    u, d = tc.variable("u", 1), tc.variable("d", 1)
    solver = tc.minmax(
        tc.sum(u**4 / 12 - u**2) - tc.sum_squares(d - 1), [u], [d], outputs={"u": u, "d": d},
        options=tc.MinmaxOptions(
            verbose_level=0, regularization="inertia"
        ),
        backend=backend, classname="inertia_minmax_zero_pivot", folder=_folder(backend, tmp_path),
    )()  # fmt: skip
    solver.set(u=np.ones(1), d=np.zeros(1))
    assert solver.solve(max_iter=100, initial_regularization=1.0).success
    outputs = solver.get_outputs()
    np.testing.assert_allclose(np.abs(outputs["u"]), np.sqrt(6), rtol=1e-4)
    np.testing.assert_allclose(outputs["d"], 1, atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_minmax_zero_pivot_of_a_matrix_game(backend, tmp_path):
    """A zero pivot, and the NaN after it, does not tell a wrong curvature: with the default pivot
    order of ``python-scipy``, raising the minimizer's multiple up to 1e20 did not remove the one
    that ``"inertia_refinement"`` meets close to the solution of some of these games."""
    u, d = tc.variable("u", 5), tc.variable("d", 4)
    R = tc.variable("R", 5, 4)
    solver = tc.minmax(
        u @ (R @ d), [u], [d], [tc.sum(u) == 1, u >= 0], [tc.sum(d) == 1, d >= 0],
        parameters=[R], outputs={"u": u, "d": d},
        options=tc.MinmaxOptions(verbose_level=0, regularization="inertia_refinement"),
        backend=backend, classname="matrix_game", folder=_folder(backend, tmp_path),
    )()  # fmt: skip
    for seed in range(20):
        rng = np.random.default_rng(seed)
        matrix = rng.standard_normal((5, 4))
        rng.uniform(-1, 1, 9)  # as benchmarks/bench_games.py, where 6 of the 20 failed
        solver.set(R=matrix, u=rng.dirichlet(np.ones(5)), d=rng.dirichlet(np.ones(4)))
        assert solver.solve(max_iter=50).success
        outputs = solver.get_outputs()
        u_value, d_value = np.asarray(outputs["u"]), np.asarray(outputs["d"])
        # neither player gains with another policy
        gap = np.max(u_value @ matrix) - np.min(matrix @ d_value)
        assert abs(gap) < 1e-4


@pytest.mark.parametrize("player", ["optimize", "minimizer", "maximizer"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_check_inertia_with_equalities(backend, player, tmp_path):
    """Quadratic costs with equalities, minimized or, with the opposite sign, maximized:
    ``check_inertia`` reports exactly those whose curvature on the equalities is wrong. A pivot
    order fixed in advance may eliminate an equality first: its small pivot, the multiple, has a
    sign that counts (without it, ``c`` reported every wrong point as a success)."""
    n, k = 4, 2
    x, y = tc.variable("x", n), tc.variable("y", 1)
    Q, E, e = tc.variable("Q", n, n), tc.variable("E", k, n), tc.variable("e", k)
    common = {
        "parameters": [Q, E, e], "outputs": {"x": x}, "backend": backend,
        "classname": f"check_{player}", "folder": _folder(backend, tmp_path),
    }  # fmt: skip
    if player == "optimize":
        options = tc.OptimizeOptions(verbose_level=0, regularization="fixed")
        solver_class = tc.optimize(x @ Q @ x, [x], [E @ x == e], options=options, **common)
    elif player == "minimizer":
        solver_class = tc.minmax(
            x @ Q @ x - tc.sum_squares(y), [x], [y], [E @ x == e], [],
            options=tc.MinmaxOptions(verbose_level=0, regularization="fixed"), **common,
        )  # fmt: skip
    else:
        solver_class = tc.minmax(
            tc.sum_squares(y) - x @ Q @ x, [y], [x], [], [E @ x == e],
            options=tc.MinmaxOptions(verbose_level=0, regularization="fixed"), **common,
        )  # fmt: skip
    reasons = {True: set(), False: set()}
    for seed in range(12):
        rng = np.random.default_rng(seed)
        Q0 = rng.standard_normal((n, n))
        Q0 = Q0 + Q0.T + 2 * (seed % 2) * np.eye(n)
        E0 = rng.standard_normal((k, n))
        null_space = np.linalg.svd(E0)[2][k:].T  # shape: (n, n - k)
        convex = bool(np.linalg.eigvalsh(null_space.T @ Q0 @ null_space).min() > 0)
        solver = solver_class()
        solver.set(x=rng.random(n), Q=Q0, E=E0, e=rng.random(k))
        if player != "optimize":
            solver.set(y=np.ones(1))
        reasons[convex].add(solver.solve(max_iter=50).reason)
    assert reasons == {True: {tc.ExitReason.SUCCESS}, False: {tc.ExitReason.WRONG_INERTIA}}


@pytest.mark.parametrize("backend", BACKENDS)
def test_check_inertia_with_a_large_hessian(backend, tmp_path):
    """From a stationary start, quadratic costs with one direction of negative, zero or positive
    curvature on the equalities, and a Hessian 1, 1e3 and 1e6 times their Jacobian. Comparing the
    pivots with the scale of the matrix, the check accepted 23 of 60 saddles at 1e3 and all at 1e6."""
    n, k = 8, 3
    x = tc.variable("x", n)
    Q, E = tc.variable("Q", n, n), tc.variable("E", k, n)
    solver = tc.optimize(
        0.5 * (x @ (Q @ x)), [x], [E @ x == 0], parameters=[Q, E], outputs={"x": x},
        options=OPTIONS, backend=backend, classname="large_hessian",
        folder=_folder(backend, tmp_path),
    )()  # fmt: skip
    rng = np.random.default_rng(0)
    for scale in (1.0, 1e3, 1e6):
        for curvature in (-0.1, 0.0, 0.1):
            expected = tc.ExitReason.WRONG_INERTIA if curvature < 0 else tc.ExitReason.SUCCESS
            for _ in range(10):
                E0 = rng.standard_normal((k, n))
                direction = np.linalg.svd(E0)[2][k:].T @ rng.standard_normal(n - k)  # shape: (n,)
                direction /= np.linalg.norm(direction)
                others = np.eye(n) - np.outer(direction, direction)
                root = others @ rng.standard_normal((n, n))
                hessian = root @ root.T + 0.1 * others + curvature * np.outer(direction, direction)
                solver.set(Q=scale * hessian, E=E0, x=np.zeros(n))
                assert solver.solve().reason == expected, (scale, curvature)


@pytest.mark.parametrize("bounds", [False, True])
@pytest.mark.parametrize("backend", BACKENDS)
def test_stops_at_the_minimum_with_flat_directions(backend, bounds, tmp_path):
    """Convex quadratic costs of rank 4 in 8 variables with 2 equalities, not declared convex: two
    directions are flat, the rounding errors choose the signs of their pivots, and the Hessian's
    multiple stays above its tolerance at the solution (3 of 4 such solves reached the iteration
    limit). With bounds, the default rule stops, but ``check_inertia`` took the rounding errors for a
    wrong inertia in 1 of 20 solves."""
    n, k, rank = 8, 2, 4
    x = tc.variable("x", n)
    Q, q = tc.variable("Q", n, n), tc.variable("q", n)
    E, e = tc.variable("E", k, n), tc.variable("e", k)
    solver = tc.optimize(
        0.5 * (x @ (Q @ x)) + q @ x, [x], [E @ x == e] + ([x >= -5, x <= 5] if bounds else []), parameters=[Q, q, E, e], outputs={"x": x},
        options=tc.OptimizeOptions(verbose_level=0, convexity="ignore"), backend=backend,
        classname="flat_directions", folder=_folder(backend, tmp_path),
    )()  # fmt: skip
    rng = np.random.default_rng(0)
    for _ in range(100 if bounds else 12):
        root = rng.standard_normal((rank, n)) * 10 ** rng.uniform(-0.5, 1.5)
        q0 = root.T @ rng.standard_normal(rank)
        E0 = rng.standard_normal((k, n))
        solver.set(Q=root.T @ root, q=q0, E=E0, e=E0 @ rng.random(n), x=rng.random(n))
        result = solver.solve(max_iter=30)
        assert result.success and result.regularization <= 1e-6
        if bounds:
            continue  # the gradient is not zero where a bound is active
        gradient = root.T @ (root @ solver.get_outputs()["x"]) + q0
        null_space = np.linalg.svd(E0)[2][k:]  # shape: (n - k, n)
        np.testing.assert_allclose(null_space @ gradient, 0, atol=1e-3)


TIGHT = {"gradient_tolerance": 1e-8, "equalities_tolerance": 1e-8, "gap_tolerance": 1e-8}


@pytest.mark.parametrize("curvature", [-1e-1, -1e-5])
@pytest.mark.parametrize("backend", BACKENDS)
def test_refuses_a_saddle_at_tight_tolerances(backend, curvature, tmp_path):
    """A small negative curvature next to active inequalities: the check at the exit, which removes
    their rounding errors, still finds it. The start is at the saddle along ``x[3]``, where the
    gradient is 0. The other variables are rotated, for rounding errors."""
    rotation = np.eye(4)
    rotation[:3, :3] = np.linalg.qr(np.random.default_rng(5).standard_normal((3, 3)))[0]
    x = tc.variable("x", 4)
    z = tc.constant(rotation) @ x
    solver_class = tc.optimize(
        z[0] + 2 * z[1] + z[2] ** 2 + curvature * x[3] ** 2, [x],
        [z[:2] >= 0, x[3] <= 1, x[3] >= -1],
        outputs={"z": z}, backend=backend, options=tc.OptimizeOptions(verbose_level=0, **TIGHT),
        classname=f"tight_saddle_{round(-1 / curvature)}", folder=_folder(backend, tmp_path),
    )  # fmt: skip
    solver = solver_class()
    solver.set(x=rotation.T @ np.array([0.5, 0.5, 0.3, 0.0]))
    result = solver.solve(mu0=0.1, max_iter=60)
    # rounding errors may take the iterates away from the saddle, to a minimum at a bound
    distance = abs(solver.get_outputs()["z"][3])
    assert not result.success or distance == pytest.approx(1, abs=1e-3)


@pytest.mark.parametrize("rule", ["inertia_refinement", "fixed"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_minmax_stops_with_flat_directions(backend, rule, tmp_path):
    """Convex-concave games with equalities, flat for both players: at the saddle, rounding can give
    a pivot of a flat direction the wrong sign (on ``c``, half of these solves failed)."""
    n, m, k = 5, 4, 2
    u, d = tc.variable("u", n), tc.variable("d", m)
    P, Q, R = tc.variable("P", n, n), tc.variable("Q", m, m), tc.variable("R", n, m)
    p, q = tc.variable("p", n), tc.variable("q", m)
    E, e, H, h = (
        tc.variable("E", k, n),
        tc.variable("e", k),
        tc.variable("H", k, m),
        tc.variable("h", k),
    )
    cost = 0.5 * (u @ (P @ u)) - 0.5 * (d @ (Q @ d)) + u @ (R @ d) + p @ u + q @ d
    solver = tc.minmax(
        cost, [u], [d], [E @ u == e], [H @ d == h], parameters=[P, Q, R, p, q, E, e, H, h],
        outputs={"u": u, "d": d}, options=tc.MinmaxOptions(verbose_level=0, regularization=rule),
        backend=backend, classname=f"flat_games_{rule}", folder=_folder(backend, tmp_path),
    )()  # fmt: skip
    for seed in range(20):
        rng = np.random.default_rng(seed)
        root_p, root_q = rng.standard_normal((2, n)), rng.standard_normal((2, m))
        P0, Q0 = root_p.T @ root_p / n, root_q.T @ root_q / m  # of rank 2
        R0 = P0 @ rng.standard_normal((n, m)) @ Q0
        p0, q0 = P0 @ rng.standard_normal(n), Q0 @ rng.standard_normal(m)
        E0, H0 = rng.standard_normal((k, n)), rng.standard_normal((k, m))
        e0, h0 = E0 @ rng.uniform(-1, 1, n), H0 @ rng.uniform(-1, 1, m)
        solver.set(P=P0, Q=Q0, R=R0, p=p0, q=q0, E=E0, e=e0, H=H0, h=h0)
        solver.set(u=np.zeros(n), d=np.zeros(m))
        assert solver.solve(max_iter=50).success, seed
        outputs = solver.get_outputs()
        u0, d0 = np.asarray(outputs["u"]), np.asarray(outputs["d"])
        null_u, null_d = np.linalg.svd(E0)[2][k:], np.linalg.svd(H0)[2][k:]
        np.testing.assert_allclose(null_u @ (P0 @ u0 + R0 @ d0 + p0), 0, atol=1e-3)
        np.testing.assert_allclose(null_d @ (R0.T @ u0 - Q0 @ d0 + q0), 0, atol=1e-3)


@pytest.mark.parametrize("case", list(MINMAX_CASES))
@pytest.mark.parametrize("backend", BACKENDS)
def test_minmax_test_cases(backend, case, tmp_path):
    """The cases of ``minmaxTest.m``. In 2.5 and 3.5 the cost does not depend on the minimizer's
    variable, whose pivot is exactly 0 with no multiple: a factorization that failed must not count
    as one with the right inertia (in C, NaN pivots counted as one half did)."""
    objective, min_constraints, max_constraints, with_x, (u_star, d_star), _ = MINMAX_CASES[case]
    u, d, x = (tc.variable(name) for name in "udx")
    solver = tc.minmax(
        objective, [u], [d, x] if with_x else [d], min_constraints, max_constraints,
        outputs={"u": u, "d": d}, options=MINMAX_OPTIONS, backend=backend,
        classname=f"separate_minmax_{case.replace('.', '_')}", folder=_folder(backend, tmp_path),
    )()  # fmt: skip
    solver.set(u=0.1, d=0.1, **({"x": 0.1} if with_x else {}))
    assert solver.solve(mu0=1.0, max_iter=30).success
    outputs = solver.get_outputs()
    assert outputs["u"] == pytest.approx(u_star, abs=1e-5)
    assert outputs["d"] == pytest.approx(d_star, abs=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_zero_hessian(backend, tmp_path):
    """A linear program with free variables (Chebyshev approximation), whose Hessian is 0."""
    x, t = tc.variable("x", 3), tc.variable("t")
    rng = np.random.default_rng(0)
    A0, b0 = rng.standard_normal((6, 3)), rng.standard_normal(6)
    residual = tc.constant(A0) @ x - tc.constant(b0)
    solver = tc.optimize(
        t, [x, t], [residual <= t * tc.ones(6), residual >= -t * tc.ones(6)],
        outputs={"x": x, "t": t}, options=OPTIONS, backend=backend,
        classname="separate_chebyshev", folder=_folder(backend, tmp_path),
    )()  # fmt: skip
    solver.set(x=np.zeros(3), t=10.0)
    assert solver.solve(mu0=1.0, max_iter=50).success
    outputs = solver.get_outputs()
    errors = np.sort(np.abs(A0 @ outputs["x"] - b0))
    # the minimax error is attained at (at least) n + 1 = 4 of the residuals
    np.testing.assert_allclose(errors[-4:], outputs["t"], atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_minmax_states(backend, tmp_path):
    """A game over a linear system, whose states, the maximizer's variables, have no curvature of
    their own but the first: the multiples of the Hessians stay at their floor (with 0, rounding
    gave the wrong signs of the pivots)."""
    N = 12
    v, w, x = tc.variable("v", N), tc.variable("w", N), tc.variable("x", N)
    previous = tc.concatenate([tc.constant(np.ones(1)), x[:-1]], axis=0)
    solver = tc.minmax(
        tc.sum_squares(v) + x[-1] - 4 * tc.sum_squares(w), [v], [w, x], [v >= -1, v <= 1],
        [x == 0.9 * previous + v + w, w >= -1, w <= 1], outputs={"v": v, "w": w, **MINMAX_OUTPUTS},
        options=MINMAX_OPTIONS, backend=backend, classname="separate_minmax_states",
        folder=_folder(backend, tmp_path),
    )()  # fmt: skip
    solver.set(v=np.zeros(N), w=np.zeros(N), x=0.9 ** np.arange(1, N + 1))
    assert solver.solve(mu0=0.1, max_iter=50).success
    outputs = solver.get_outputs()
    # x(N) = sum of 0.9^(N-1-i) (v(i) + w(i)) + constant, so v = -weights / 2, w = weights / 8
    weights = 0.9 ** np.arange(N - 1, -1, -1)
    np.testing.assert_allclose(outputs["v"], -weights / 2, atol=1e-4)
    np.testing.assert_allclose(outputs["w"], weights / 8, atol=1e-4)
    assert outputs["delta_u"] == outputs["delta_d"] == MINMAX_DELTA_FLOOR


@pytest.mark.parametrize("precision", ["single", "mixed"])
@pytest.mark.parametrize("backend", ["python", "c"])
def test_minmax_single_precision(backend, precision, tmp_path):
    """The smallest multiple of the Hessians in single precision is not above the tolerance that
    lets the solver stop (it was, so no such solve ended)."""
    u, d = tc.variable("u", 3), tc.variable("d", 3)
    solver = tc.minmax(
        tc.sum_squares(u) + u @ d - tc.sum_squares(d), [u], [d], [tc.sum(u) == 3, u >= 0],
        [tc.sum(d) == 3, d >= 0], outputs={"u": u, "d": d},
        options=tc.MinmaxOptions(
            verbose_level=0, regularization="inertia_refinement", precision=precision,
            gradient_tolerance=1e-3, equalities_tolerance=1e-3, gap_tolerance=1e-3,
        ),
        backend=backend, classname=f"minmax_{precision}", folder=_folder(backend, tmp_path),
    )()  # fmt: skip
    solver.set(u=np.array([0.5, 0.7, 0.9]), d=np.array([0.9, 0.5, 0.7]))
    assert solver.solve(mu0=1.0, max_iter=50).success
    np.testing.assert_allclose(solver.get_outputs()["u"], np.ones(3), atol=1e-2)


@pytest.mark.parametrize("affine_step", [False, True])
def test_minmax_python_and_c_loops(affine_step, tmp_path):
    """The Python and C loops take the same steps on a game with indefinite Hessians, constraints
    of both players and a matrix inequality, with and without the affine step."""
    rng = np.random.default_rng(5)
    Q0, R0 = (M + M.T for M in rng.standard_normal((2, 3, 3)))
    u, d = tc.variable("u", 3), tc.variable("d", 3)
    Q, R = tc.variable("Q", 3, 3), tc.variable("R", 3, 3)
    solver = tc.minmax(
        u @ Q @ u + u @ d - d @ R @ d, [u], [d],
        [tc.sum(u) == 1, u >= 0, tc.matrix_ge(tc.diag(u) + tc.eye(3, 3), 0)],
        [tc.sum(d) == 1, d >= 0], parameters=[Q, R], outputs={"u": u, "d": d, **MINMAX_OUTPUTS},
        options=tc.MinmaxOptions(
            verbose_level=0, regularization="inertia_refinement",
            affine_step=affine_step,
        ),
        backend="c", classname=f"separate_minmax_loops_{int(affine_step)}", folder=tmp_path,
    )()  # fmt: skip
    results = []
    for loop in ("python", "c"):
        solver.set(Q=Q0, R=R0, u=[0.3, 0.33, 0.37], d=[0.36, 0.33, 0.31])
        result = solver.solve(mu0=1.0, max_iter=100, loop=loop)
        assert result.success
        results.append((result.iterations, solver.get_outputs()))
    assert results[0][0] == results[1][0]
    for name, value in results[0][1].items():
        np.testing.assert_array_equal(value, results[1][1][name])


@pytest.mark.parametrize("backend", ["python", "c", "c-blocks"])
def test_repel_wrong_inertia(backend, tmp_path):
    """The option raises the minimizer's multiple where the iterates would stay at an equilibrium
    that is not a min-max, changes nothing at a min-max, and the Python and C loops agree."""
    x, y = tc.variable("x"), tc.variable("y")
    functions = {
        # Example 2 of Chinchilla, Yang and Hespanha (2024): its only equilibrium, 0, is no min-max
        "none": 1.5 * x**2 - 4 * x * y + y**2,
        "one": -0.25 * x**2 + x * y - 0.5 * y**2,
    }
    for name, function in functions.items():
        solutions = {}
        for repel in (False, True):
            solver = tc.minmax(
                function, [x], [y], outputs={"x": x, "y": y},
                options=tc.MinmaxOptions(
                    verbose_level=0, regularization="inertia_refinement", repel_wrong_inertia=repel
                ),
                backend=backend, classname=f"Repel_{name}_{int(repel)}",
                folder=tmp_path / f"{name}{int(repel)}" if backend != "python" else None,
            )()  # fmt: skip
            solver.set(x=0.7, y=-0.4)
            for loop in ("python",) if backend == "python" else ("python", "c"):
                result = solver.solve(max_iter=20, loop=loop)
                point = np.array([float(v) for v in solver.get_outputs().values()])
                if loop == "python":
                    solutions[repel] = (result.reason, result.iterations, point)
                assert solutions[repel][:2] == (result.reason, result.iterations)
                np.testing.assert_allclose(point, solutions[repel][2], rtol=1e-6, atol=1e-12)
        if name == "none":
            assert solutions[False][0] != 0 and solutions[True][0] != 0
            assert np.abs(solutions[False][2]).max() < 1e-3  # stays at the wrong point
            assert np.abs(solutions[True][2]).min() > 1  # leaves it, in both variables
        else:
            assert solutions[False][0] == solutions[True][0] == 0
            np.testing.assert_allclose(solutions[True][2], 0, atol=1e-6)


def test_refusals():
    """The combinations that the option does not support, and invalid values."""
    with pytest.raises(ValueError, match="regularization must be one of"):
        tc.OptimizeOptions(regularization="separate")
    assert tc.OptimizeOptions().inertia_refinement
    assert not tc.OptimizeOptions(regularization="fixed").inertia_refinement
    with pytest.raises(ValueError, match="repel_wrong_inertia=True needs"):
        tc.MinmaxOptions(repel_wrong_inertia=True, regularization="fixed")
    with pytest.raises(ValueError, match="refinement_steps"):
        tc.OptimizeOptions(refinement_steps=-1)
    with pytest.raises(ValueError, match="refinement_tolerance"):
        tc.OptimizeOptions(refinement_tolerance=-1.0)
    # tc.minmax adjusts them by default too; tc.equilibrium has none
    assert tc.MinmaxOptions().inertia_refinement
    with pytest.raises(ValueError, match="regularization must be one of"):
        tc.MinmaxOptions(regularization="curvature")
    assert tc.EquilibriumOptions().regularization == "none"
    with pytest.raises(ValueError, match="regularization must be one of"):
        tc.EquilibriumOptions(regularization="fixed")
