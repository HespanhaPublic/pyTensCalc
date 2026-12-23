"""Structured matrices (``tc.structured`` and its wrappers): patterns, values, derivatives with
respect to the free entries, and errors."""

from __future__ import annotations

import numpy as np
import pytest
from helpers import check_gradient

import pytenscalc as tc

N = 3
x, X = tc.symmetric("X", N)
B = tc.variable("B", N, N)
y = tc.variable("y", N)
RNG = np.random.default_rng(3)
_M = RNG.standard_normal((N, N))
X0 = _M + _M.T + 6 * np.eye(N)  # symmetric positive definite, shape: (N, N)
FREE0 = X0[np.tril_indices(N)]  # the free entries, shape: (N (N + 1) / 2,)
B0 = RNG.standard_normal((N, N))
Y0 = RNG.standard_normal(N)
VALUES = {"X": FREE0, "B": B0, "y": Y0}


def test_declaration() -> None:
    assert x.shape == (N * (N + 1) // 2,)
    assert X.shape == (N, N)
    assert x.name == "X"
    assert x.structure is not None
    assert B.structure is None
    assert x.structure.shape == (N, N)
    assert x.same_as(tc.symmetric("X", N)[0])
    assert not x.same_as(tc.variable("X", N * (N + 1) // 2))
    assert "structure" in repr(x)
    with pytest.raises(ValueError, match="free entries"):
        tc.structured("Z", [[0, 2], [2, 0]])
    with pytest.raises(ValueError, match="integer"):
        tc.structured("Z", [[0.0, 1.0]])
    with pytest.raises(ValueError, match="identifier"):
        tc.structured("1Z", [[0]])


@pytest.mark.parametrize(
    "build, free, expected",
    [
        (lambda: tc.symmetric("S", 2), [1.0, 2.0, 3.0], [[1, 2], [2, 3]]),
        (lambda: tc.diagonal("D", 3), [1.0, 2.0, 3.0], np.diag([1, 2, 3])),
        (lambda: tc.toeplitz("T", 2, 3), [1.0, 2.0, 3.0, 4.0], [[3, 2, 1], [4, 3, 2]]),
        (lambda: tc.hankel("H", 3, 2), [1.0, 2.0, 3.0, 4.0], [[1, 2], [2, 3], [3, 4]]),
        (lambda: tc.structured("P", [[0, -1], [1, 0]]), [1.0, 2.0], [[1, 0], [2, 1]]),
    ],
)
def test_patterns(build, free, expected) -> None:
    """Each wrapper's matrix from its free entries, and the free entries back from the matrix."""
    variable, matrix = build()
    value = tc.evaluate(matrix, {variable.name: np.array(free)})
    np.testing.assert_array_equal(value, np.array(expected, dtype=float))
    back = tc.structured_value(variable.name, value, variable.structure)
    np.testing.assert_array_equal(back, free)
    # the matrix as a value of the variable gives the same matrix
    np.testing.assert_array_equal(tc.evaluate(matrix, {variable.name: value}), value)


def test_structural_zeros_are_sparse() -> None:
    _, D = tc.diagonal("D", 4)
    assert D.kind == "vec2tensor"


def test_values() -> None:
    np.testing.assert_array_equal(tc.evaluate(X, VALUES), X0)
    np.testing.assert_array_equal(tc.evaluate(X, {"X": X0}), X0)
    # rounding in a computed symmetric matrix passes; the lower triangle is used
    rounded = X0.copy()
    rounded[0, 1] += 1e-13
    np.testing.assert_array_equal(tc.evaluate(X, {"X": rounded}), X0)
    with pytest.raises(ValueError, match="does not have its structure"):
        tc.evaluate(X, {"X": B0})
    with pytest.raises(ValueError, match="structural zero"):
        _, D = tc.diagonal("D", N)
        tc.evaluate(D, {"D": X0})
    with pytest.raises(ValueError, match="shape"):
        tc.evaluate(X, {"X": np.eye(N + 1)})


@pytest.mark.parametrize(
    "build",
    [
        lambda: tc.trace(B @ X),
        lambda: tc.sum_squares(X @ y),
        lambda: tc.logdet(tc.ldl(X)),
        lambda: tc.logdet(tc.lu(X)),
        lambda: tc.traceinv(tc.ldl(X)),
        lambda: tc.solve(tc.ldl(X), y),
        lambda: X @ y,
        lambda: X,
    ],
)
def test_gradient_along_free_entries(build) -> None:
    """Derivatives with respect to the free entries, against finite differences."""
    f = build()
    check_gradient(f, x, VALUES, second_order=f.shape == ())


def test_gradient_formula() -> None:
    """For a scalar, ``G[i, j] + G[j, i]`` off the diagonal and ``G[i, i]`` on it, ``G`` the
    gradient with independent entries, at the free entry of ``(i, j)``."""
    gradient = tc.evaluate(tc.gradient(tc.trace(B @ X), x), VALUES)
    G = B0.T  # gradient of trace(B X) with independent entries
    np.testing.assert_allclose(gradient, (G + G.T - np.diag(np.diag(G)))[np.tril_indices(N)])


def test_two_structures_are_refused() -> None:
    plain = tc.variable("X", N * (N + 1) // 2)
    with pytest.raises(ValueError, match="two shapes or structures"):
        tc.gradient(tc.sum(plain), x)


DIAGONAL = tc.variable("d", N)
BELOW = tc.variable("o", N * (N - 1) // 2)
PIECES_VALUES = {"d": np.diag(X0), "o": X0[np.tril_indices(N, -1)], "y": Y0, "B": B0}


def test_symmetric_from() -> None:
    """The matrix from its diagonal and its entries below the diagonal, and with a constant
    diagonal."""
    S = tc.symmetric_from(DIAGONAL, BELOW)
    assert S.shape == (N, N)
    np.testing.assert_array_equal(tc.evaluate(S, PIECES_VALUES), X0)
    unit = tc.evaluate(tc.symmetric_from(tc.ones(N), BELOW), PIECES_VALUES)
    np.testing.assert_array_equal(unit, X0 - np.diag(np.diag(X0)) + np.eye(N))
    np.testing.assert_array_equal(
        tc.evaluate(tc.symmetric_from(np.ones(N), BELOW), PIECES_VALUES), unit
    )
    with pytest.raises(ValueError, match="below the diagonal"):
        tc.symmetric_from(DIAGONAL, tc.variable("o", N + 1))


def test_structured_from() -> None:
    """Pieces of any shape are flattened and joined; -1 is a structural zero (kept sparse)."""
    a = tc.variable("a", 2, 2)
    b = tc.variable("b")
    values = {"a": np.array([[1.0, 2.0], [3.0, 4.0]]), "b": np.array(5.0)}
    M = tc.structured_from([[0, 4, -1], [-1, 3, 4]], [a, b])
    assert M.kind == "vec2tensor"
    np.testing.assert_array_equal(tc.evaluate(M, values), [[1, 5, 0], [0, 4, 5]])
    single = tc.structured_from([[0, 1], [1, 0]], tc.variable("v", 2))
    np.testing.assert_array_equal(
        tc.evaluate(single, {"v": np.array([1.0, 2.0])}), [[1, 2], [2, 1]]
    )
    with pytest.raises(ValueError, match="indices must be in -1, ..., 4"):
        tc.structured_from([[0, 5]], [a, b])
    with pytest.raises(ValueError, match="integer"):
        tc.structured_from([[0.0]], [a])


@pytest.mark.parametrize(
    "build",
    [
        lambda S: tc.trace(B @ S),
        lambda S: tc.logdet(tc.ldl(S)),
        lambda S: S @ y,
    ],
)
@pytest.mark.parametrize("piece", [DIAGONAL, BELOW])
def test_gradient_along_pieces(build, piece) -> None:
    """Derivatives with respect to each piece of :func:`symmetric_from`, against finite
    differences."""
    f = build(tc.symmetric_from(DIAGONAL, BELOW))
    check_gradient(f, piece, PIECES_VALUES, second_order=f.shape == ())
