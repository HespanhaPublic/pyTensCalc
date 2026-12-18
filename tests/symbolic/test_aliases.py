"""The CVXPY and CasADi names (pytenscalc.symbolic.aliases): the same expressions as pytenscalc's."""

from __future__ import annotations

import numpy as np

import pytenscalc as tc


def test_aliases_are_the_same_expressions() -> None:
    x = tc.variable("x", (3,))
    y = tc.variable("y", (3,))
    P = tc.variable("P", (3, 3))
    assert tc.quad_form(x, P).same_as(tc.norm2(x, P))
    assert tc.sumsqr(x).same_as(tc.sum_squares(x))
    assert tc.dot(x, y).same_as(tc.sum(x * y))
    assert tc.multiply(x, y).same_as(x * y)
    assert tc.square(x).same_as(x * x)
    assert tc.fmax(x, y).same_as(tc.maximum(x, y))
    assert tc.fmin(x, y).same_as(tc.minimum(x, y))
    assert tc.vertcat(x, y).same_as(tc.concatenate([x, y], axis=0))
    assert tc.horzcat(x, y).same_as(tc.concatenate([x, y], axis=1))


def test_vertcat_and_horzcat_follow_casadi() -> None:
    """CasADi's vectors are columns: vertcat makes a longer vector, horzcat the columns of a
    matrix; scalars count as vectors of length 1."""
    rng = np.random.default_rng(0)
    values = {"x": rng.standard_normal(3), "y": rng.standard_normal(3), "s": 2.0}
    values["M"] = rng.standard_normal((2, 3))
    x, y = tc.variable("x", (3,)), tc.variable("y", (3,))
    s, M = tc.variable("s", ()), tc.variable("M", (2, 3))
    np.testing.assert_allclose(
        tc.evaluate(tc.vertcat(x, s, y), values),
        np.concatenate([values["x"], [2.0], values["y"]]),
    )
    np.testing.assert_allclose(
        tc.evaluate(tc.horzcat(x, y), values), np.column_stack([values["x"], values["y"]])
    )
    np.testing.assert_allclose(
        tc.evaluate(tc.vertcat(M, M), values), np.vstack([values["M"], values["M"]])
    )
    np.testing.assert_allclose(
        tc.evaluate(tc.horzcat(M, M), values), np.hstack([values["M"], values["M"]])
    )
