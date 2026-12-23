"""Rewrite of the contractions of tensors of more than 2 dimensions for the SciPy format
(``codegen/backends/python/contractions.py``): the values are those of the graph as written, and
the Hessians of the solvers' kind are computed without tensors of 3 dimensions."""

from __future__ import annotations

import numpy as np
import pytest
from helpers import random_values

import pytenscalc as tc
from pytenscalc.codegen import Computation, compile_python
from pytenscalc.codegen.backends.python import VALUE_FORMATS
from pytenscalc.codegen.backends.python.contractions import rewrite_contractions

T = 5
w = tc.variable("w", 3 * T)  # the solver's vector of unknowns
lam = tc.variable("lam", T)  # multipliers
v = tc.variable("v", 3)
nu = tc.variable("nu", 2 * T)  # multipliers of two constraints, stacked
M = tc.variable("M", 4, 3)
N = tc.variable("N", 4, T)
s = tc.variable("s")  # a scalar
Z = tc.reshape(w, (3, T))  # a matrix variable, as the solvers substitute it
VARIABLES = [w, lam, v, nu, M, N, s]
VALUES = random_values(VARIABLES, seed=7)

norms = tc.sqrt(tc.sum(Z**2, axis=0) + 1)  # one per column, shape: (T,)
differences = Z[:, 1:] - Z[:, :-1]  # shape: (3, T - 1)
velocity = tc.concatenate([Z[:, :1], differences], axis=1)  # shape: (3, T)

EXPRESSIONS = {
    # sum over a split dimension: the Hessian of a weighted sum of column norms
    "column norms": tc.hessian(tc.tprod(lam, (-1,), norms, (-1,)), w),
    # outer products of rows of a Jacobian, weighted
    "squared norms": tc.hessian(tc.tprod(lam, (-1,), norms**2, (-1,)), w),
    # a concatenation along the summed dimension, and subscripts of the reshaped variable
    "velocity": tc.hessian(tc.tprod(lam, (-1,), tc.sum(velocity**3, axis=0), (-1,)), w),
    # a sum of Hessians, with a constraint-like contraction
    "lagrangian": tc.hessian(
        tc.sum(norms) + tc.tprod(lam, (-1,), tc.tprod(v, (-1,), Z**2, (-1, 1)), (-1,)), w
    ),
    # a contraction over dimensions merged by a reshape (of a concatenation)
    "merged": tc.hessian(
        tc.tprod(
            nu,
            (-1,),
            tc.reshape(tc.concatenate([norms.reshape(1, T), (norms**2).reshape(1, T)]), 2 * T),
            (-1,),
        ),
        w,
    ),
    # a matrix variable times a matrix: the merges and the splits of reshapes once looped forever
    "matrix product": tc.hessian(tc.sum_squares(M @ Z - N), w),
    # a Jacobian of a matrix contracted over part of the split dimension
    "jacobian": tc.gradient(tc.tprod(v, (-1,), Z**3, (-1, 1)), w),
    # divisions by scalars (mpc_unicycle's dynamics: v * (cos + cos) / 2) once kept 3-D tensors
    "divided by scalars": tc.hessian(
        tc.tprod(lam, (-1,), s * (tc.cos(Z[2, :]) + tc.sin(Z[1, :])) / 2 / s, (-1,)), w
    ),
}


def _compile(expression: tc.Expression, value_format: str) -> object:
    code = Computation()
    for variable in VARIABLES:
        code.declare_set(variable)
    code.declare_get([expression], "get_all")
    obj = compile_python(code, "Contractions", None, VALUE_FORMATS[value_format])()
    for variable in VARIABLES:
        getattr(obj, f"set_{variable.name}")(VALUES[variable.name])
    return obj


@pytest.mark.parametrize("value_format", VALUE_FORMATS)
@pytest.mark.parametrize("name", EXPRESSIONS)
def test_values_match_evaluate(name: str, value_format: str) -> None:
    expression = EXPRESSIONS[name]
    obj = _compile(expression, value_format)
    np.testing.assert_allclose(obj.get_all(), tc.evaluate(expression, VALUES), atol=1e-11)


# the rewrite stops there with one small 3-D operand: a reshape it may not split again, since it
# merged those dimensions itself (the two rules would undo each other)
PARTLY_REWRITTEN = {"matrix product"}


@pytest.mark.parametrize("name", sorted(set(EXPRESSIONS) - PARTLY_REWRITTEN))
def test_no_tensor_of_3_dimensions_is_contracted(name: str) -> None:
    """After the rewrite, no tprod reduces a tensor of more than 2 dimensions to a matrix."""
    code = Computation()
    for variable in VARIABLES:
        code.declare_set(variable)
    code.declare_get([EXPRESSIONS[name]], "get_all")
    rewritten = rewrite_contractions(code)
    graph = rewritten.graph()
    contracted = [
        node
        for node in graph.nodes
        if node.kind == "tprod" and node.ndim <= 2 and any(op.ndim > 2 for op in node.operands)
    ]
    assert contracted == []


def test_unchanged_without_such_contractions() -> None:
    code = Computation()
    for variable in VARIABLES:
        code.declare_set(variable)
    code.declare_get([tc.gradient(tc.sum_squares(w * w), w)], "get_all")
    assert rewrite_contractions(code) is code
