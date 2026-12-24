"""Warnings about functions whose arguments may leave their domain
(:mod:`pytenscalc.solvers.domain`)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import pytenscalc as tc
from pytenscalc.solvers.domain import describe, unsafe_arguments
from pytenscalc.solvers.problem import parse_constraints


def _unsafe(cost, variables, constraints=()) -> list[tuple[str, str, list[tuple[int, ...]]]]:
    """The unsafe arguments of a minimization, as (function, argument, entries)."""
    parsed = parse_constraints(constraints)
    found = unsafe_arguments(
        [cost, *parsed.equalities],
        variables,
        parsed.inequalities,
        parsed.matrix_inequalities,
    )
    return [(u.function, describe(u.argument), u.entries) for u in found]


x = tc.variable("x", 3)
y = tc.variable("y")
z = tc.variable("z")
p = tc.variable("p")
q = tc.variable("q", nonneg=True)
S = tc.variable("S", 2, 2)
Q = np.array([[2.0, 1.0], [1.0, 2.0]])
v = tc.variable("v", 2)

SAFE = {
    "bound": (tc.sum(tc.log(x)), [x], [x >= 0]),
    "bounds on parts": (tc.sum(tc.log(x)), [x], [x[0] >= 0, x[1:] >= 1]),
    "one entry of a bounded vector": (tc.log(x[1]), [x], [x >= 0]),
    "scaled bound": (tc.log(y), [y], [2 * y >= 1]),
    "upper bound": (tc.log(2 - y), [y], [y <= 1]),
    "two bounds": (tc.sqrt(1 - y**2), [y], [y >= -1, y <= 1]),
    "the argument itself": (tc.log(y - z), [y, z], [y - z >= 0]),
    "the argument, with a margin": (tc.log(y - z), [y, z], [y >= z + 0.1]),
    "the argument, the other way": (tc.log(y - z), [y, z], [z - y <= -0.1]),
    "bound through another variable": (tc.log(y), [y, z], [y >= z, z >= 1]),
    "norm": (tc.sqrt(tc.sum(x**2)), [x], []),
    "smoothed norm": (tc.sqrt(tc.sum_squares(x) + 1e-3), [x], []),
    "quadratic form": (tc.sqrt(v @ tc.constant(Q) @ v + 1), [v], []),
    "exponential": (tc.log(1 + tc.exp(y)), [y], []),
    "nonnegative parameter": (tc.log(1 + q * y**2), [y], []),
    "only parameters": (y**2 * tc.log(p), [y], []),
    "ratio": (tc.log(y / z), [y, z], [y >= 1, z >= 1]),
    "diagonal of a definite matrix": (tc.log(S[0, 0]), [S], [tc.matrix_ge(S, np.eye(2))]),
    "in an inequality": (y + tc.log(y), [y], [tc.log(y) >= -1]),
    "integer power": (y**3 + y**4, [y], []),
}

UNSAFE = {
    "free": (tc.sum(tc.log(x)), [x], [], ("log", "x", [(0,), (1,), (2,)])),
    "one free entry": (tc.sum(tc.log(x)), [x], [x[:2] >= 0], ("log", "x", [(2,)])),
    "equality only": (tc.log(y), [y, z], [y == 1, z >= 0], ("log", "y", [()])),
    "wrong bound": (tc.sqrt(y), [y], [y <= 1], ("sqrt", "y", [()])),
    "bound too low": (tc.sqrt(y + 1), [y], [y >= -2], ("sqrt", "y + 1", [()])),
    "difference": (tc.log(y - z), [y, z], [y >= 0, z >= 0], ("log", "y - z", [()])),
    "ratio": (tc.log(y / z), [y, z], [y >= 1], ("log", "y/z", [()])),
    "power": (y**1.5, [y], [], ("power", "y", [()])),
    "entry": (tc.log(x[1]), [x], [x[0] >= 0], ("log", "x[1]", [()])),
}


@pytest.mark.parametrize("name", SAFE)
def test_safe(name):
    assert _unsafe(*SAFE[name]) == []


@pytest.mark.parametrize("name", UNSAFE)
def test_unsafe(name):
    *problem, expected = UNSAFE[name]
    assert _unsafe(*problem) == [expected]


def test_ranges_contain_the_values():
    """The entries that are not reported are nonnegative wherever the inequalities hold."""
    rng = np.random.default_rng(0)
    A = rng.normal(size=(4, 3))
    low, high = np.array([-1.0, 0.5, 0.0]), np.array([0.5, 2.0, 3.0])
    offsets = np.linspace(0, 8, 4)
    argument = tc.constant(A) @ x * x[0] + offsets
    found = _unsafe(tc.sum(tc.log(argument)), [x], [x >= low, x <= high])
    reported = {index for _, _, entries in found for index in entries}
    samples = [tc.evaluate(argument, {"x": low + (high - low) * rng.random(3)}) for _ in range(500)]
    negative = {(int(i),) for i in np.flatnonzero(np.min(samples, axis=0) < 0)}
    assert negative <= reported and len(reported) < 4


def test_warning_and_its_fix():
    """The solver generator warns, and the constraint that it asks for removes the warning and makes
    the solve succeed."""

    def build(constraints):
        return tc.optimize(
            y - 10 * tc.log(y) + (z - 1) ** 2,
            [y, z],
            constraints,
            outputs={"y": y},
            options=tc.OptimizeOptions(verbose_level=0),
            backend="python-sparse",
            cache=False,
        )()

    with pytest.warns(tc.DomainWarning, match="y, of a logarithm"):
        build([])
    with warnings.catch_warnings():
        warnings.simplefilter("error", tc.DomainWarning)
        solver = build([y >= 0])
    solver.set(y=1.0, z=0.0)
    result = solver.solve(max_iter=100)
    assert result.reason.name == "SUCCESS"
    np.testing.assert_allclose(solver.get_outputs()["y"], 10.0, rtol=1e-5)


@pytest.mark.parametrize("line_search", ["distance", "filter"])
def test_warning_with_every_line_search(line_search):
    with pytest.warns(tc.DomainWarning, match="y, of a logarithm"):
        tc.optimize(
            y - tc.log(y),
            [y],
            options=tc.OptimizeOptions(verbose_level=0, line_search=line_search),
            backend="python",
            cache=False,
        )


@pytest.mark.parametrize("function", [tc.log, tc.sqrt])
def test_declared_nonnegative(function):
    """The declaration prevents the warning, also after a substitution and in the other functions of
    the same argument, and is not part of the identity of the expression."""
    declared = function(y - z, nonneg=True)
    assert declared.same_as(function(y - z))
    assert _unsafe(declared, [y, z]) == []
    assert _unsafe(function(y - z) + 2 * declared, [y, z]) == []
    assert _unsafe(tc.substitute(declared, z, 2 * p), [y]) == []
    assert _unsafe(function(y - z), [y, z]) != []
    assert _unsafe(declared + tc.log(z), [y, z]) == [("log", "z", [()])]
