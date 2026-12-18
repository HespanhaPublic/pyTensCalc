"""Helpers for the tests: random values and finite-difference checks of gradients."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

import pytenscalc as tc


def random_values(
    variables: list[tc.Expression], seed: int = 0, positive: bool = False
) -> dict[str, np.ndarray]:
    """Random values for variables.

    Args:
        variables (list[tc.Expression]): the variables.
        seed (int): seed of the generator.
        positive (bool): draw values in [0.5, 1.5] instead of standard normal.

    Returns:
        dict[str, np.ndarray]: value of each variable, by name.
    """
    rng = np.random.default_rng(seed)
    values = {}
    for variable in variables:
        if positive:
            values[variable.name] = rng.uniform(0.5, 1.5, size=variable.shape)
        else:
            values[variable.name] = rng.normal(size=variable.shape)
    return values


def numerical_gradient(
    f: tc.Expression, x: tc.Expression, values: Mapping[str, np.ndarray], step: float = 1e-6
) -> np.ndarray:
    """Central-difference gradient of ``f`` with respect to the variable ``x``.

    Args:
        f (tc.Expression): the expression.
        x (tc.Expression): the variable.
        values (Mapping[str, np.ndarray]): values of all variables.
        step (float): finite-difference step.

    Returns:
        np.ndarray: array of shape ``f.shape + x.shape``.
    """
    x0 = np.asarray(values[x.name], dtype=float)
    result = np.zeros(f.shape + x.shape)  # shape: f.shape + x.shape
    for index in np.ndindex(*x.shape):
        plus = x0.copy()
        minus = x0.copy()
        plus[index] += step
        minus[index] -= step
        f_plus = tc.evaluate(f, {**values, x.name: plus})
        f_minus = tc.evaluate(f, {**values, x.name: minus})
        result[(Ellipsis,) + index] = (f_plus - f_minus) / (2 * step)
    return result


def check_gradient(
    f: tc.Expression,
    x: tc.Expression,
    values: Mapping[str, np.ndarray],
    tolerance: float = 1e-6,
    second_order: bool = True,
) -> None:
    """Assert that the symbolic gradient (and Hessian) match finite differences.

    Args:
        f (tc.Expression): the expression.
        x (tc.Expression): the variable.
        values (Mapping[str, np.ndarray]): values of all variables.
        tolerance (float): relative and absolute tolerance.
        second_order (bool): also check the gradient of the gradient.
    """
    g = tc.gradient(f, x)
    assert g.shape == f.shape + x.shape
    symbolic = tc.evaluate(g, values)
    numeric = numerical_gradient(f, x, values)
    np.testing.assert_allclose(symbolic, numeric, rtol=tolerance, atol=tolerance)
    if second_order:
        h = tc.gradient(g, x)
        assert h.shape == f.shape + x.shape + x.shape
        np.testing.assert_allclose(
            tc.evaluate(h, values),
            numerical_gradient(g, x, values),
            rtol=1e-5,
            atol=1e-5,
        )
