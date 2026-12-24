"""Every kind of node (``NODE_KINDS``) through every backend: one example of each kind, its value
against the reference evaluator, so that a new kind is tested in every layer that dispatches on
kinds."""

from __future__ import annotations

import importlib.util
import shutil

import numpy as np
import pytest
from helpers import random_values

import pytenscalc as tc
from pytenscalc.codegen import Computation, compile_c, compile_python
from pytenscalc.codegen.backends.python import VALUE_FORMATS
from pytenscalc.symbolic.node import (
    FACTOR_PARTS,
    FACTORIZATION_KINDS,
    FACTORIZATION_USES,
    NODE_KINDS,
    Expression,
)

x = tc.variable("x", 3)
y = tc.variable("y", 4)
A = tc.variable("A", 4, 3)
S = tc.variable("S", 3, 3)
M = tc.variable("M", 3, 3)
s = tc.variable("s")
VARIABLES = [x, y, A, S, M, s]
VALUES = dict(
    random_values([x, y, A, S, s], seed=3),
    M=np.array([[0.5, 2.0, 1.0], [1.0, 1.0, 0.0], [3.0, 0.0, 1.0]]),  # needs row swaps
)

SPD = S @ S.T + 3 * tc.eye(3)


def _log_abs_product(d: Expression) -> Expression:
    """The log of the absolute product of a vector's entries: the same for its entries in any
    order (the factors of the scalarized backends may be permuted)."""
    return tc.sum(tc.log(tc.abs(d)))


# an example of each kind (the kind is a node of the example, usually its root); the factors of
# a factorization enter only through values that do not depend on its pivot order
EXAMPLES: dict[str, Expression] = {
    "variable": x,
    "constant": tc.constant([[1.0, 4.0, 2.0], [5.0, 3.0, 6.0]]) @ x,
    "zeros": tc.concatenate([x, tc.zeros(2)]),
    "ones": tc.concatenate([tc.ones(2), x]),
    "eye": tc.eye(3) * s + S,
    "plus": x + 2 * x - S @ x,
    "tprod": A @ x,
    "rdivide": x / (1 + x * x),
    "componentwise": tc.exp(x),
    "min2": tc.minimum(x, s),
    "max2": tc.maximum(S, S.T),
    "where": tc.where(tc.sum(x * x) >= 0, S @ x, x)
    + tc.where(s - s, tc.log(-x * x), x)
    + tc.where(s * s, tc.diag(x * x), tc.diag(x)) @ y[:3],
    "subsref": A[1:3, ::2],
    "reshape": A.reshape(2, 6),
    "vec2tensor": tc.vec2tensor(x, (2, 2), [[0, 0], [1, 1], [0, 1]]),
    "cat": tc.concatenate([x, y]),
    "ctranspose": A.T,
    "as_dense": tc.as_dense(A) + 1,
    "sum_squares": tc.sum_squares(A @ x - y),
    "norminf": tc.norminf(S),
    "min": tc.min(S, 1),
    "max": tc.max(A, 0),
    "all": tc.all(A @ x - y, 0) + 0,
    "any": tc.any(A, 1) + 0,
    "largest_step": tc.largest_step(x * x + 1, -x),
    "iszero": (A @ x == y) + 0,
    "ispositive": (x >= s) + 0,
    "ispositivedefinite": tc.matrix_ge(SPD, tc.eye(3)) + 0,
    "ldl": tc.solve(tc.ldl(SPD), x),
    "lu": tc.solve(tc.lu(M), x),
    "lu_sym": tc.solve(tc.lu_sym(SPD), x),
    "chol": tc.solve(tc.chol(SPD), x),
    "solve": tc.solve(M, S),
    "mrdivide": tc.mrdivide(S, M),
    "inv": tc.inv(tc.lu(M)),
    "det": tc.det(tc.lu(M)),
    "logdet": tc.logdet(tc.ldl(SPD)),
    "traceinv": tc.traceinv(tc.lu(M)),
    "ldl_l": tc.ldl_l(tc.ldl(SPD)) @ tc.diag(tc.ldl_d(tc.ldl(SPD))) @ tc.ldl_l(tc.ldl(SPD)).T,
    "ldl_d": _log_abs_product(tc.ldl_d(tc.ldl(SPD))),
    "lu_l": tc.lu_l(tc.lu(M)) @ tc.lu_u(tc.lu(M)),
    "lu_u": tc.lu_l(tc.lu(M)) @ tc.lu_u(tc.lu(M)) + S,
    "lu_d": _log_abs_product(tc.lu_d(tc.lu(M))),
}

BACKENDS = list(VALUE_FORMATS) + ["c", "c-blocks"]

# kinds that a backend does not support, with the error it raises (naming the kind): chol is not
# scalarized
UNSUPPORTED: dict[tuple[str, str], type[Exception]] = {
    (kind, backend): NotImplementedError
    for kind in ("chol",)
    for backend in ("python-sparse", "c", "c-blocks")
}


def _kinds(expression: Expression) -> set[str]:
    """The kinds of the nodes of an expression."""
    found: set[str] = set()
    seen: set[int] = set()
    stack = [expression]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        found.add(node.kind)
        stack.extend(node.operands)
    return found


def test_catalog() -> None:
    assert set(EXAMPLES) == set(NODE_KINDS)
    for kind, example in EXAMPLES.items():
        assert kind in _kinds(example), kind
    assert FACTORIZATION_KINDS | FACTORIZATION_USES | FACTOR_PARTS <= set(NODE_KINDS)


def test_unknown_kind_is_an_error() -> None:
    with pytest.raises(ValueError, match="NODE_KINDS"):
        Expression("no such kind", ())


def _computation(kinds: list[str]) -> Computation:
    code = Computation()
    for variable in VARIABLES:
        code.declare_set(variable)
    for kind in kinds:
        code.declare_get(EXAMPLES[kind], f"get_{kind}")
    return code


def _instance(backend: str, kinds: list[str], folder) -> object:
    code = _computation(kinds)
    if backend in VALUE_FORMATS:
        cls = compile_python(code, "Kinds", None, VALUE_FORMATS[backend])
    else:
        cls = compile_c(code, "kinds", folder, blocks=backend == "c-blocks")
    obj = cls()
    for variable in VARIABLES:
        getattr(obj, f"set_{variable.name}")(VALUES[variable.name])
    return obj


@pytest.fixture(scope="module")
def instances(tmp_path_factory) -> dict[str, object]:
    """One instance per backend, with a get for each supported kind."""
    result = {}
    for backend in BACKENDS:
        if backend.startswith("c") and shutil.which("cc") is None:
            continue
        kinds = [k for k in EXAMPLES if (k, backend) not in UNSUPPORTED]
        result[backend] = _instance(backend, kinds, tmp_path_factory.mktemp(backend))
    return result


@pytest.mark.parametrize("kind", list(EXAMPLES))
@pytest.mark.parametrize("backend", BACKENDS)
def test_matches_evaluate(instances, backend: str, kind: str, tmp_path) -> None:
    if backend.startswith("c") and shutil.which("cc") is None:
        pytest.skip("needs a C compiler")
    if (kind, backend) in UNSUPPORTED:
        with pytest.raises(UNSUPPORTED[kind, backend], match=kind):
            _instance(backend, [kind], tmp_path)
        return
    got = getattr(instances[backend], f"get_{kind}")()
    want = tc.evaluate(EXAMPLES[kind], VALUES)
    np.testing.assert_allclose(np.asarray(got), want, rtol=1e-10, atol=1e-12)


@pytest.mark.skipif(importlib.util.find_spec("jax") is None, reason="needs JAX")
def test_jax_matches_evaluate() -> None:
    from pytenscalc.codegen.backends.jax import JaxFormat

    obj = compile_python(_computation(list(EXAMPLES)), "Kinds", None, JaxFormat)()
    for variable in VARIABLES:
        getattr(obj, f"set_{variable.name}")(VALUES[variable.name])
    for kind, example in EXAMPLES.items():
        got = np.asarray(getattr(obj, f"get_{kind}")())
        np.testing.assert_allclose(got, tc.evaluate(example, VALUES), rtol=1e-8, atol=1e-10)
