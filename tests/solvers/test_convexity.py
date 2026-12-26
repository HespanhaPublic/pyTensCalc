"""The proof that an optimization is convex, and the solvers that leave out the inertia."""

from __future__ import annotations

from collections.abc import Sequence
from importlib.util import find_spec

import numpy as np
import pytest
from test_optimize import BACKENDS

import pytenscalc as tc
from pytenscalc.solvers.convexity import prove_convex
from pytenscalc.solvers.problem import parse_constraints

x, X = tc.variable("x", 3), tc.variable("X", 3, 3)
A, b = tc.variable("A", 4, 3), tc.variable("b", 4)
w, t, s = tc.variable("w"), tc.variable("t"), tc.variable("s", 3)
weight, weights = tc.variable("weight", nonneg=True), tc.variable("weights", 4, nonneg=True)
rng = np.random.default_rng(0)
ROOT = rng.standard_normal((3, 3))
POSITIVE, INDEFINITE = ROOT @ ROOT.T, np.diag([1.0, 1.0, -1.0])
S = (X + X.T) / 2


def _prove(cost, *constraints, variables=(x,)):
    parsed = parse_constraints(constraints)
    return prove_convex(
        cost, variables, parsed.equalities, parsed.inequalities, parsed.matrix_inequalities
    )


CONVEX = {
    "linear": lambda: _prove(tc.sum(x), x >= 0),
    "least squares": lambda: _prove(tc.sum_squares(A @ x - b), x >= 0, tc.sum(x) == 1),
    "weight": lambda: _prove(tc.sum_squares(A @ x - b) + weight * tc.sum_squares(x)),
    "weights": lambda: _prove(tc.sum(weights * (A @ x) ** 2)),
    "product of weights": lambda: _prove(tc.sum(weights) * weight * tc.sum_squares(x) / 2),
    "squared parameter": lambda: _prove(w**2 * tc.sum_squares(x)),
    "quadratic form": lambda: _prove(x @ tc.constant(POSITIVE) @ x),
    "ball": lambda: _prove(tc.sum(x), tc.sum_squares(x) <= 1),
    "norm": lambda: _prove(tc.sqrt(1 + tc.sum_squares(A @ x - b))),
    "smooth 1-norm": lambda: _prove(tc.sum(tc.sqrt(1 + (A @ x - b) ** 2))),
    "exponentials": lambda: _prove(tc.sum(tc.exp(A @ x)) - tc.sum(tc.log(x)), x >= 0.1),
    "maximum": lambda: _prove(tc.max(A @ x)),
    "logdet": lambda: _prove(tc.trace(S) - tc.logdet(tc.ldl(S)), tc.matrix_ge(S, 0), variables=[X]),
    "cone": lambda: _prove(t, tc.quad_over_lin(x, t) <= t, t >= 0, variables=[x, t]),
    "quadratic over linear": lambda: _prove(
        tc.sum(weights[:3] * tc.quad_over_lin(X, s, axis=1)) + 1 / t,
        s >= t,
        t >= 1,
        variables=[X, s, t],
    ),
    "over a concave": lambda: _prove(tc.quad_over_lin(x, tc.log(t)), t >= 2, variables=[x, t]),
}
# not convex, or not proved: none may be recognized
NOT_PROVED = {
    "concave": lambda: _prove(-tc.sum_squares(x)),
    "saddle": lambda: _prove(x[0] ** 2 - x[1] ** 2),
    "weight of unknown sign": lambda: _prove(w * tc.sum_squares(x)),
    "minus a weight": lambda: _prove(tc.sum(x) - weight * tc.sum_squares(x)),
    "indefinite form": lambda: _prove(x @ tc.constant(INDEFINITE) @ x),
    "form of a parameter": lambda: _prove(x @ tc.variable("Q", 3, 3) @ x),
    "product": lambda: _prove(x[0] * x[1]),
    "outside a ball": lambda: _prove(tc.sum(x), tc.sum_squares(x) >= 1),
    "sphere": lambda: _prove(tc.sum(x), tc.sum_squares(x) == 1),
    "sine": lambda: _prove(tc.sum(tc.sin(x))),
    "cube": lambda: _prove(tc.sum(x**3)),
    "square of a square": lambda: _prove((tc.sum_squares(x) - 1) ** 2),
    "distance": lambda: _prove((tc.sqrt(tc.sum_squares(x)) - 1) ** 2),
    "root": lambda: _prove(tc.sum(tc.sqrt(x)), x >= 0.1),
    "root of a difference": lambda: _prove(tc.sqrt(2 + x[0] ** 2 - x[1] ** 2)),
    "minimum": lambda: _prove(tc.min(A @ x)),
    "quotient": lambda: _prove(x[0] / x[1], x >= 0.1),
    "cone without its sign": lambda: _prove(t, tc.quad_over_lin(x, t) <= t, variables=[x, t]),
    "sign from an equality": lambda: _prove(tc.quad_over_lin(x, t), t == 1, variables=[x, t]),
    "one sign of two": lambda: _prove(
        tc.sum(tc.quad_over_lin(X, s, axis=1)), s[:2] >= 0, variables=[X, s]
    ),
    "over a convex": lambda: _prove(tc.quad_over_lin(x, tc.exp(t)), t >= 0, variables=[x, t]),
    "linear over linear": lambda: _prove(x[0] / t, x >= 0, t >= 0, variables=[x, t]),
    "minus quadratic over linear": lambda: _prove(
        -tc.quad_over_lin(x, t), t >= 0, variables=[x, t]
    ),
    "logdet without its constraint": lambda: _prove(-tc.logdet(tc.ldl(S)), variables=[X]),
    "plus logdet": lambda: _prove(tc.logdet(tc.ldl(S)), tc.matrix_ge(S, 0), variables=[X]),
    "bilinear matrix inequality": lambda: _prove(
        tc.trace(S), tc.matrix_ge(S @ S, 0), variables=[X]
    ),
}


@pytest.mark.parametrize("name", list(CONVEX))
def test_convex_problems_are_recognized(name) -> None:
    found = CONVEX[name]()
    assert found.convex, found.reasons


@pytest.mark.parametrize("name", list(NOT_PROVED))
def test_other_problems_are_not(name) -> None:
    found = NOT_PROVED[name]()
    assert not found.convex
    assert found.reasons


def test_reason_names_the_parameters() -> None:
    other = tc.variable("other")
    (reason,) = _prove(w * tc.sum_squares(x) + weight * other * tc.sum_squares(A @ x)).reasons
    assert reason.endswith("nonneg=True: other, w")


def test_reason_names_the_missing_sign() -> None:
    (reason,) = _prove(tc.quad_over_lin(x, t), variables=[x, t]).reasons
    assert "add the constraint that it is >= 0" in reason


def test_random_expressions_that_are_proved_are_convex() -> None:
    """Random sums, scalings and compositions: whenever the rules prove one convex, it is, by the
    midpoint inequality at random points."""
    random = np.random.default_rng(1)

    def draw(depth: int):
        if depth == 0:
            return tc.constant(random.standard_normal(3)) @ x + random.standard_normal()
        first = draw(depth - 1)
        operation = random.integers(9)
        if operation == 0:
            return first + draw(depth - 1)
        if operation == 1:
            return first - draw(depth - 1)
        if operation == 2:
            return float(random.standard_normal()) * first
        if operation == 3:
            return first * draw(depth - 1)
        if operation == 4:
            return tc.maximum(first, draw(depth - 1))
        if operation == 5:
            return tc.minimum(first, draw(depth - 1))
        if operation == 6:
            return tc.sqrt(1 + first**2)
        return [tc.abs, tc.softplus][operation - 7](first) if operation < 9 else first**2

    proved = 0
    for _ in range(600):
        expression = draw(int(random.integers(1, 5)))
        if not _prove(expression).convex:
            continue
        proved += 1
        for scale in (0.3, 3.0):
            p, q = scale * random.standard_normal((2, 3))
            ends = [float(tc.evaluate(expression, {"x": v})) for v in (p, q)]
            middle = float(tc.evaluate(expression, {"x": (p + q) / 2}))
            assert middle <= sum(ends) / 2 + 1e-9 * (1 + abs(ends[0]) + abs(ends[1]))
    assert proved > 100


def _folder(backend: str, tmp_path):
    return tmp_path if backend.startswith("c") else None


@pytest.mark.parametrize("backend", BACKENDS)
def test_solver_without_the_inertia(backend, tmp_path) -> None:
    """A quadratic program with a weight declared nonnegative: recognized, the same solution as with
    the inertia; and the weight's setter refuses a negative value."""
    c = tc.variable("c", 3)
    outputs = []
    for convexity in ("detect", "ignore"):
        solver_class = tc.optimize(
            tc.sum_squares(x - c) + weight * tc.sum(x), [x], [tc.sum(x) == 1, x >= 0],
            parameters=[c, weight], outputs={"x": x},
            options=tc.OptimizeOptions(verbose_level=0, convexity=convexity), backend=backend,
            classname=f"convex_{convexity}", folder=_folder(backend, tmp_path),
        )  # fmt: skip
        assert (solver_class.convexity is None) == (convexity == "ignore")
        assert convexity == "ignore" or solver_class.convexity.convex
        solver = solver_class()
        assert hasattr(solver, "_get_wrong_inertia") == (convexity == "ignore")
        with pytest.raises(ValueError, match="nonneg"):
            solver.set_weight(-1.0)
        solver.set(c=[0.8, 0.6, -0.5], weight=0.3, x=np.full(3, 1 / 3))
        assert solver.solve(max_iter=50).success
        outputs.append(solver.get_outputs()["x"])
    np.testing.assert_allclose(outputs[0], [0.6, 0.4, 0.0], atol=1e-5)
    np.testing.assert_allclose(outputs[0], outputs[1], atol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_linear_program_with_free_variables(backend, tmp_path) -> None:
    """A singular Hessian (the Chebyshev approximation): without the counts, the multiple of the
    Hessian starts at a small value, not at 0."""
    t = tc.variable("t")
    A0, b0 = rng.standard_normal((6, 3)), rng.standard_normal(6)
    residual = tc.constant(A0) @ x - tc.constant(b0)
    solver_class = tc.optimize(
        t, [x, t], [residual <= t * tc.ones(6), residual >= -t * tc.ones(6)],
        outputs={"x": x, "t": t}, options=tc.OptimizeOptions(verbose_level=0), backend=backend,
        classname="convex_chebyshev", folder=_folder(backend, tmp_path),
    )  # fmt: skip
    assert solver_class.convexity.convex
    solver = solver_class()
    solver.set(x=np.zeros(3), t=10.0)
    assert solver.solve(max_iter=50).success
    outputs = solver.get_outputs()
    errors = np.sort(np.abs(A0 @ outputs["x"] - b0))
    np.testing.assert_allclose(errors[-4:], outputs["t"], atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_cone_with_quad_over_lin(backend, tmp_path) -> None:
    """The distance from a point to a halfspace, as a norm written with quad_over_lin: recognized as
    convex, and solved to a tight tolerance; also when the distance is 0."""
    c = tc.variable("c", 3)
    solver_class = tc.optimize(
        t, [x, t], [tc.quad_over_lin(x - c, t) <= t, t >= 0, tc.sum(x) >= 3],
        parameters=[c], outputs={"x": x, "t": t}, backend=backend,
        options=tc.OptimizeOptions(
            verbose_level=0, gradient_tolerance=1e-8, equalities_tolerance=1e-8, gap_tolerance=1e-8
        ),
        classname="convex_cone", folder=_folder(backend, tmp_path),
    )  # fmt: skip
    assert solver_class.convexity.convex, solver_class.convexity.reasons
    solver = solver_class()
    for point, distance in ((np.zeros(3), np.sqrt(3)), (np.full(3, 2.0), 0.0)):
        solver.set(c=point, x=np.full(3, 1.5), t=5.0)
        assert solver.solve(max_iter=100).success
        outputs = solver.get_outputs()
        np.testing.assert_allclose(outputs["t"], distance, atol=1e-6)


def test_reported_and_printed(tmp_path, capsys) -> None:
    """The outcome is in the dictionaries of the solver and of the result, and printed when the solver
    is built or loaded, with the progress of the build; silent below ``verbose_level`` 2."""

    def build(cost, verbose_level: int = 2, **options):
        solver_class = tc.optimize(
            cost, [x], [x >= -1], parameters=[w, weight], classname="Reported", cache=tmp_path,
            options=tc.OptimizeOptions(verbose_level=verbose_level, **options),
        )  # fmt: skip
        solver = solver_class()
        solver.set(x=np.ones(3), w=1.0, weight=1.0)
        printed = capsys.readouterr().out
        convex = solver.solve().as_dict()["convex"]
        capsys.readouterr()
        return printed, convex, solver.get_parameters()["convexity"]

    printed, convex, found = build(weight * tc.sum_squares(x))
    lines = printed.splitlines()
    assert all(line.startswith("info: Reported: ") for line in lines)
    assert "generating" in lines[0] and "ready in" in lines[-1]
    assert "convex (proved)" in printed and convex is True and found["convex"]
    printed, convex, _ = build(weight * tc.sum_squares(x))
    assert "loaded from the cache" in printed and "convex (proved)" in printed and convex is True
    printed, convex, found = build(w * tc.sum_squares(x))
    assert "not proved convex: weights of unknown sign" in printed
    assert convex is False and found["reasons"]
    assert build(w * tc.sum_squares(x), convexity="ignore")[1:] == (None, None)
    assert build(tc.sum_squares(x), verbose_level=1)[0] == ""


def test_declarations_and_options() -> None:
    assert weight.nonneg and not w.nonneg
    assert not tc.variable("weight").same_as(weight)
    with pytest.raises(ValueError, match="variable to optimize"):
        tc.optimize(tc.sum(weights), [weights], cache=False)
    with pytest.raises(ValueError, match="convexity"):
        tc.OptimizeOptions(convexity="maybe")
    with pytest.raises(ValueError, match="only for tc.optimize"):
        tc.MinmaxOptions(convexity="assume")
    assumed = tc.optimize(
        w * tc.sum_squares(x), [x], parameters=[w], cache=False,
        options=tc.OptimizeOptions(verbose_level=0, convexity="assume"),
    )  # fmt: skip
    assert assumed.convexity.convex and not assumed.options.check_inertia


def test_the_affine_step_is_the_default_of_convex_problems() -> None:
    """``affine_step=None`` becomes ``True`` only where the problem is known to be convex and the
    loop has the step; a value given is kept."""
    x = tc.variable("x", 2)
    convex, nonconvex = tc.sum_squares(x - 2), tc.sum(tc.cos(x))

    def affine_step(
        objective: tc.Expression, extra: Sequence[object] = (), **options: object
    ) -> bool:
        solver = tc.optimize(
            objective,
            [x],
            [x >= 0, x <= 1, *extra],
            outputs={"x": x},
            options=tc.OptimizeOptions(verbose_level=0, **options),
        )
        return solver.options.affine_step

    assert affine_step(convex) is True
    assert affine_step(convex, affine_step=False) is False
    assert affine_step(convex, convexity="ignore") is False
    assert affine_step(convex, line_search="filter") is False
    assert affine_step(nonconvex) is False
    matrix = tc.matrix_ge(tc.diag(x), tc.eye(2, 2) * 0.1)
    assert affine_step(convex, extra=[matrix]) is True
    assert affine_step(nonconvex, affine_step=True) is True
    assert affine_step(nonconvex, convexity="assume") is True
    assert tc.MinmaxOptions().affine_step is False
    assert tc.EquilibriumOptions().affine_step is False


@pytest.mark.skipif(not find_spec("jax"), reason="needs JAX")
def test_the_jax_backend_has_no_affine_step_by_default() -> None:
    """Its loop has none, so a convex problem is solved without it."""
    x = tc.variable("x", 2)
    solver_class = tc.optimize(
        tc.sum_squares(x - 2),
        [x],
        [x >= 0, x <= 1],
        outputs={"x": x},
        options=tc.OptimizeOptions(verbose_level=0),
        backend="jax",
    )
    assert solver_class.options.affine_step is False
    solver = solver_class()
    solver.set(x=np.full(2, 0.5))
    assert solver.solve().success
