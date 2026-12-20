"""Slices sunk below entry-by-entry functions (:func:`pytenscalc.symbolic.slices.sink_slices`):
which nodes are rewritten, the values, and the graph every backend generates code from."""

from __future__ import annotations

import numpy as np
import pytest

import pytenscalc as tc
from pytenscalc.codegen.core.csparse import CSparse
from pytenscalc.symbolic.slices import sink_slices

x = tc.variable("x", 3, 8)
X0 = np.random.default_rng(0).standard_normal((3, 8))


def _evaluations(expressions: list[tc.Expression]) -> dict[str, int]:
    """Entries computed by each function in the graph of a computation."""
    code = CSparse()
    code.declare_set(x)
    code.declare_get(expressions, "get_all")
    counts: dict[str, int] = {}
    for node in code.graph().nodes:
        if node.kind == "componentwise":
            counts[node.parameters[0]] = counts.get(node.parameters[0], 0) + node.size
    return counts


@pytest.mark.parametrize(
    "expressions, rewritten, evaluations",
    [
        # shifted slices of one row (the unicycle's dynamics): one sin over the row
        ([tc.sin(x[2, 1:]) * tc.sin(x[2, :-1])], 2, {"sin": 8}),
        # slices apart along the row: nothing shared, left alone
        ([tc.sin(x[0, :3]) + tc.sin(x[0, 5:])], 0, {"sin": 6}),
        # different functions or parameters are not merged
        ([tc.sin(x[2, 1:]) * tc.cos(x[2, :-1])], 0, {"sin": 7, "cos": 7}),
        # f(x) itself is computed: the slice reads it
        ([tc.exp(x), tc.exp(x[1:, 2:5])], 1, {"exp": 24}),
        # overlapping blocks that differ along two axes: left alone
        ([tc.sin(x[:2, :5]) + tc.sin(x[1:, 3:])], 0, {"sin": 20}),
        # overlapping blocks along the first axis, the same columns
        ([tc.sin(x[:2, 1:4]) * tc.sin(x[1:, 1:4])], 2, {"sin": 9}),
    ],
)
def test_rewrite(expressions, rewritten, evaluations) -> None:
    result, count = sink_slices(expressions)
    assert count == rewritten
    values = tc.evaluate(expressions, {"x": X0})
    for expected, got in zip(values, tc.evaluate(result, {"x": X0})):
        np.testing.assert_allclose(got, expected, rtol=0, atol=0)
    assert _evaluations(expressions) == evaluations


def test_rewrite_below_other_nodes_and_gradients() -> None:
    """The slices are found inside larger expressions and their derivatives (the second
    derivatives of the unicycle-like cost read sin and cos of both slices)."""
    f = tc.sum(tc.sin(x[2, 1:]) * tc.cos(x[2, :-1]) + tc.cos(x[2, 1:]) * tc.sin(x[2, :-1]))
    expressions = [f, tc.gradient(f, x), tc.hessian(f, x)]
    result, count = sink_slices(expressions)
    assert count > 0
    for expected, got in zip(tc.evaluate(expressions, {"x": X0}), tc.evaluate(result, {"x": X0})):
        np.testing.assert_allclose(got, expected, rtol=1e-14, atol=1e-14)
    assert _evaluations(expressions) == {"sin": 8, "cos": 8}


def test_gather_with_repeated_entries() -> None:
    """sin of a symmetric matrix built from its free entries: once per free entry."""
    free, S = tc.symmetric("S", 4)
    code = CSparse()
    code.declare_set(free)
    code.declare_get([tc.sin(S)], "get_all")
    sizes = [n.size for n in code.graph().nodes if n.kind == "componentwise"]
    assert sizes == [10]
    values = {"S": np.arange(1.0, 11.0)}
    result, count = sink_slices([tc.sin(S)])
    assert count == 1
    np.testing.assert_array_equal(tc.evaluate(result[0], values), tc.evaluate(tc.sin(S), values))


def test_switched_off() -> None:
    code = CSparse()
    code.sink_slices = False
    code.declare_set(x)
    code.declare_get([tc.sin(x[2, 1:]) * tc.sin(x[2, :-1])], "get_all")
    sizes = [n.size for n in code.graph().nodes if n.kind == "componentwise"]
    assert sizes == [7, 7]
