"""A pivot of the Newton matrix that is exactly 0: the curvature of its direction is NaN, and the
loops raise the multiples of the identity and factor again, instead of stepping to NaN."""

from __future__ import annotations

import shutil

import numpy as np
import pytest
from test_optimize import BACKENDS

import pytenscalc as tc


@pytest.mark.parametrize("regularization", ["curvature", "inertia"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_zero_pivot_raises_the_multiples(backend: str, regularization: str) -> None:
    """The Hessian ``x^2 - 2`` is -1 at the start, and the multiple 1 makes the pivot 0. The
    minimum is ``sqrt(6)``."""
    x = tc.variable("x", 1)
    solver = tc.optimize(
        tc.sum(x**4 / 12 - x**2), [x], outputs={"x": x},
        options=tc.OptimizeOptions(verbose_level=0, regularization=regularization),
        backend=backend, classname=f"ZeroPivot{regularization}", cache=False,
    )()  # fmt: skip
    solver.set_x(np.ones(1))
    result = solver.solve(max_iter=100, initial_regularization=1.0)
    assert result.success
    np.testing.assert_allclose(np.abs(solver.get_outputs()["x"]), np.sqrt(6), rtol=1e-4)
    if not backend.startswith("python"):  # its own loop takes the same steps
        other = solver.solve(max_iter=100, initial_regularization=1.0, loop="python")
        assert (other.reason, other.iterations) == (result.reason, result.iterations)


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
def test_linear_programs_in_single_precision() -> None:
    """Random linear programs with equalities on ``c-blocks`` in single precision, from multiples
    of 1e-9: the last pivots are rounding errors, often exactly 0, most at the first step. (Only the
    first steps are checked: the default tolerances are near the resolution of single precision,
    and some solves do not converge.)"""
    n, m, k = 12, 20, 3
    c, x = tc.variable("c", n), tc.variable("x", n)
    A, b = tc.variable("A", m, n), tc.variable("b", m)
    E, e = tc.variable("E", k, n), tc.variable("e", k)
    solver_class = tc.optimize(
        c @ x, [x], [A @ x <= b, x >= 0, E @ x == e], parameters=[c, A, b, E, e],
        outputs={"x": x}, options=tc.OptimizeOptions(verbose_level=0, precision="single"),
        backend="c-blocks", classname="SingleProgram", cache=False,
    )  # fmt: skip
    for seed in range(20):
        rng = np.random.default_rng(seed)
        A0, x0 = rng.standard_normal((m, n)), rng.random(n) + 0.1
        b0 = A0 @ x0 + rng.random(m) + 0.1
        c0 = rng.random(n) - A0.T @ rng.random(m)
        E0 = rng.standard_normal((k, n))
        solver = solver_class()
        solver.set(A=A0, b=b0, c=c0, x=x0, E=E0, e=E0 @ (x0 + 0.1 * rng.random(n)))
        result = solver.solve(max_iter=20, initial_regularization=1e-9)
        assert result.reason != tc.ExitReason.NAN, seed


def test_default_start_of_the_multiples() -> None:
    """1e-9 in double, and 1e-6 when the factors are in single precision, which lose 1e-9."""
    x = tc.variable("x", 2)
    for precision, start in (("double", 1e-9), ("single", 1e-6), ("mixed", 1e-6)):
        solver = tc.optimize(
            tc.sum_squares(x - 1), [x], outputs={"x": x},
            options=tc.OptimizeOptions(verbose_level=0, precision=precision),
            backend="python", classname="Start", cache=False,
        )()  # fmt: skip
        solver.set_x(np.zeros(2))
        assert solver.solve().success
        assert solver.get_parameters()["solve"]["initial_regularization"] == start
