"""Structured matrices in generated code: every backend matches ``evaluate``, takes the free
entries or the full matrix, and refuses a matrix without the structure."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

import pytenscalc as tc
from pytenscalc.codegen.backends.c import build_c, load_c
from pytenscalc.codegen.backends.python.formats import VALUE_FORMATS
from pytenscalc.codegen.backends.python.python_backend import compile_python
from pytenscalc.codegen.core.computation import Computation
from pytenscalc.codegen.core.scalarization import scalarize

N = 4
x, X = tc.symmetric("X", N)
d, D = tc.diagonal("D", N)
y = tc.variable("y", N)
F = tc.sum_squares(X @ y) + tc.logdet(tc.ldl(X)) + tc.sum(D @ y)
EXPRESSIONS = [X, X @ y, D, tc.gradient(F, x), tc.hessian(F, y), tc.hessian(F, x)]
RNG = np.random.default_rng(1)
_M = RNG.standard_normal((N, N))
X0 = _M @ _M.T + N * np.eye(N)  # shape: (N, N)
Y0 = RNG.standard_normal(N)
D0 = RNG.standard_normal(N)
EXPECTED = tc.evaluate(EXPRESSIONS, {"X": X0, "y": Y0, "D": D0})

needs_cc = pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
BACKENDS = [
    *VALUE_FORMATS,
    pytest.param("c", marks=needs_cc),
    pytest.param("c-blocks", marks=needs_cc),
]


def _code() -> Computation:
    code = Computation()
    code.declare_set(x)
    code.declare_set(d)
    code.declare_set(y)
    code.declare_get(EXPRESSIONS, "get_all")
    return code


@pytest.mark.parametrize("backend", BACKENDS)
def test_matches_evaluate(backend: str, tmp_path) -> None:
    if backend in VALUE_FORMATS:
        cls = compile_python(_code(), "Structured", None, VALUE_FORMATS[backend])
    else:
        build_c(_code(), "Structured", tmp_path, blocks=backend == "c-blocks")
        cls = load_c(tmp_path, "Structured")
    obj = cls()
    obj.set_y(Y0)
    obj.set_D(np.diag(D0))  # the full matrix
    for value in (X0, X0[np.tril_indices(N)]):  # the full matrix, then the free entries
        obj.set_X(value)
        for got, expected in zip(obj.get_all(), EXPECTED):
            np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="does not have its structure"):
        obj.set_X(_M)
    with pytest.raises(ValueError, match="shape"):
        obj.set_X(np.ones(N))


def test_only_free_entries_are_stored() -> None:
    """One ``set`` instruction per free entry, and ``(i, j)`` above the diagonal reads the
    instruction of ``(j, i)``."""
    code = Computation()
    code.declare_set(x)
    code.declare_get(X, "get_X")
    scalarization = scalarize(code)
    assert scalarization.table.types.count("set") == N * (N + 1) // 2
    instructions = scalarization.sparsity_of(X).instructions.reshape(N, N)
    np.testing.assert_array_equal(instructions, instructions.T)


def test_structure_must_match() -> None:
    code = Computation()
    code.declare_set(tc.variable("X", N * (N + 1) // 2))
    code.declare_get(tc.trace(X), "get_trace")
    with pytest.raises(ValueError, match="different structures"):
        code.graph()


@pytest.mark.parametrize("backend", BACKENDS)
def test_symmetric_from(backend: str, tmp_path) -> None:
    """A symmetric matrix from a variable below the diagonal and a constant diagonal matches
    ``evaluate`` on every backend."""
    below = tc.variable("o", N * (N - 1) // 2)
    S = tc.symmetric_from(tc.ones(N), below)
    expressions = [S, S @ y, tc.gradient(tc.logdet(tc.ldl(S)), below)]
    values = {"o": 0.1 * X0[np.tril_indices(N, -1)], "y": Y0}
    expected = tc.evaluate(expressions, values)
    code = Computation()
    code.declare_set(below)
    code.declare_set(y)
    code.declare_get(expressions, "get_all")
    if backend in VALUE_FORMATS:
        cls = compile_python(code, "SymmetricFrom", None, VALUE_FORMATS[backend])
    else:
        build_c(code, "SymmetricFrom", tmp_path, blocks=backend == "c-blocks")
        cls = load_c(tmp_path, "SymmetricFrom")
    obj = cls()
    obj.set_o(values["o"])
    obj.set_y(Y0)
    for got, value in zip(obj.get_all(), expected):
        np.testing.assert_allclose(np.asarray(got), value, rtol=1e-12, atol=1e-12)
