"""The option ``precision="single"``: solvers whose computations are in float32 (the C backends'
``float``, the Python backends' float32 arrays), against the same solvers in double."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

import pytenscalc as tc
from pytenscalc.solvers import cache as solver_cache
from pytenscalc.solvers.ipm_solver import MAX_DIRECTION_ERROR
from pytenscalc.solvers.options import precision_threshold

needs_cc = pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
BACKENDS = [
    "python",
    "python-sparse",
    "python-scipy",
    pytest.param("c", marks=needs_cc),
    pytest.param("c-blocks", marks=needs_cc),
]

c = tc.variable("c", 3)
x = tc.variable("x", 3)


def _projection(backend: str, precision: str, cache=False):
    """The projection on the probability simplex of the guide (docs/guide/optimization.rst)."""
    return tc.optimize(
        objective=tc.sum_squares(x - c), variables=[x], constraints=[tc.sum(x) == 1, x >= 0],
        parameters=[c], outputs={"x": x, "J": tc.sum_squares(x - c)},
        options=tc.OptimizeOptions(verbose_level=0, precision=precision), backend=backend,
        classname="Projection", cache=cache,
    )  # fmt: skip


@pytest.mark.parametrize("backend", BACKENDS)
def test_projection_matches_double(backend: str) -> None:
    solutions = {}
    for precision in ("double", "single", "mixed"):
        solver = _projection(backend, precision)()
        solver.set_c(np.array([0.8, 0.6, -0.5]))
        solver.set_x(np.full(3, 1 / 3))
        result = solver.solve(max_iter=50)
        assert result.success, precision
        outputs = solver.get_outputs()
        assert outputs["x"].dtype == np.float64
        solutions[precision] = outputs["x"]
    np.testing.assert_allclose(solutions["single"], solutions["double"], atol=1e-3)
    np.testing.assert_allclose(solutions["mixed"], solutions["double"], atol=1e-3)
    np.testing.assert_allclose(solutions["single"], [0.6, 0.4, 0.0], atol=1e-3)


u = tc.variable("u", 6)
d = tc.variable("d", 4)
A = tc.variable("A", 6, 4)
A0 = np.random.default_rng(3).standard_normal((6, 4))


@pytest.mark.filterwarnings("ignore::pytenscalc.solvers.equilibrium_solver.ZeroSumWarning")
@pytest.mark.parametrize("factorization", ["lu", "normal_equations"], ids=["lu", "ldl"])
@pytest.mark.parametrize("backend", ["python", pytest.param("c", marks=needs_cc)])
def test_matrix_game_matches_double(backend: str, factorization: str) -> None:
    """The equilibrium solver on a matrix game (LU with its pivot guard and refinement, whose
    thresholds follow the precision, or LDL of the normal equations)."""
    solutions = {}
    for precision in ("double", "single", "mixed"):
        Game = tc.equilibrium(
            objective1=u @ A @ d, objective2=-(u @ A @ d), variables1=[u], variables2=[d],
            constraints1=[tc.sum(u) == 1, u >= 0], constraints2=[tc.sum(d) == 1, d >= 0],
            parameters=[A], outputs={"u": u, "d": d},
            options=tc.EquilibriumOptions(verbose_level=0, factorization=factorization, precision=precision),
            backend=backend, classname="Game", cache=False,
        )  # fmt: skip
        solver = Game()
        solver.set(A=A0, u=np.full(6, 1 / 6), d=np.full(4, 1 / 4))
        assert solver.solve(max_iter=100).success, precision
        outputs = solver.get_outputs()
        solutions[precision] = np.concatenate([outputs["u"], outputs["d"]])
    np.testing.assert_allclose(solutions["single"], solutions["double"], atol=1e-3)
    np.testing.assert_allclose(solutions["mixed"], solutions["double"], atol=1e-3)


def test_cache_keeps_precisions_apart(tmp_path) -> None:
    double = _projection("python", "double", tmp_path)
    single = _projection("python", "single", tmp_path)
    assert double.cache_entry != single.cache_entry
    assert len(solver_cache.cache_entries(tmp_path)) == 2
    assert _projection("python", "single", tmp_path).cache_entry == single.cache_entry
    assert single.options.precision == "single"


def test_jax_and_unknown_precision_are_refused() -> None:
    with pytest.raises(NotImplementedError, match="JAX"):
        _projection("jax", "single")
    with pytest.raises(ValueError, match="precision"):
        tc.OptimizeOptions(precision="half")


def test_thresholds_follow_the_precision() -> None:
    assert precision_threshold(MAX_DIRECTION_ERROR, "double") == MAX_DIRECTION_ERROR
    assert precision_threshold(1e-7, "single") == 8e-4
    assert precision_threshold(1e-9, "single") == 1e-4
    assert precision_threshold(0.0, "single") == 0.0
    options = tc.EquilibriumOptions(precision="single")
    assert options.threshold(options.lu_pivot_threshold) == 3e-4


@pytest.mark.parametrize("backend", BACKENDS)
def test_mixed_reaches_tight_tolerances(backend: str) -> None:
    """With ``precision="mixed"``, the variables and the right-hand side are in double, so the
    solver reaches tolerances below the resolution of single precision."""
    solutions = {}
    for precision in ("double", "mixed"):
        solver = tc.optimize(
            objective=tc.sum_squares(x - c), variables=[x], constraints=[tc.sum(x) == 1, x >= 0],
            parameters=[c], outputs={"x": x},
            options=tc.OptimizeOptions(
                verbose_level=0, precision=precision, gradient_tolerance=1e-10,
                equalities_tolerance=1e-11, gap_tolerance=1e-10,
            ),
            backend=backend, classname=f"Tight{precision}", cache=False,
        )()  # fmt: skip
        solver.set_c(np.array([0.8, 0.6, -0.5]))
        solver.set_x(np.full(3, 1 / 3))
        assert solver.solve(max_iter=80).success, precision
        solutions[precision] = solver.get_outputs()["x"]
    np.testing.assert_allclose(solutions["mixed"], solutions["double"], atol=1e-9)


def test_mixed_minmax() -> None:
    """The min-max solver with ``precision="mixed"``, on the C backends and Python."""
    p, q = tc.variable("p", 3), tc.variable("q", 2)
    M0 = np.random.default_rng(1).standard_normal((3, 2))
    solutions = {}
    backends = ["python"] + (["c", "c-blocks"] if shutil.which("cc") else [])
    for backend in backends:
        for precision in ("double", "mixed"):
            solver = tc.minmax(
                tc.sum_squares(p - 1) + p @ M0 @ q - tc.sum_squares(q), [p], [q], [tc.sum(p) == 1, p >= 0],
                [q <= 0.3], outputs={"p": p, "q": q},
                options=tc.MinmaxOptions(verbose_level=0, precision=precision),
                backend=backend, classname="MixedMinmax", cache=False,
            )()  # fmt: skip
            solver.set(p=np.full(3, 1 / 3), q=np.zeros(2))
            assert solver.solve(max_iter=100).success, (backend, precision)
            outputs = solver.get_outputs()
            solutions[backend, precision] = np.concatenate([outputs["p"], outputs["q"]])
    for solution in solutions.values():
        np.testing.assert_allclose(solution, solutions["python", "double"], atol=1e-5)
