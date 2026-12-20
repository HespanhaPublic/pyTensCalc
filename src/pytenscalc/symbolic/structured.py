"""Structured matrices (symmetric, diagonal, Toeplitz, Hankel, ...) built from dense variables.

A structured matrix is an expression of a vector variable that holds its free entries:
:func:`structured` returns both, the variable to optimize, set and differentiate with respect to,
and the matrix to use in the cost and the constraints. The variable carries the structure
(:class:`~pytenscalc.symbolic.node.Structure`), under the matrix's name, so that its value can
be given either as the free entries or as the full matrix (:func:`structured_value`), and so that
messages can name its entries as entries of the matrix (:func:`entry_position`).

:func:`structured_from` builds a structured matrix from given pieces instead (variables,
parameters, constants or any expressions, for example a fixed unit diagonal): the pieces keep their
own names and values, and carry no structure.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .constructors import as_expression
from .node import Expression, Structure
from .shaping import concatenate, reshape, vec2tensor

# relative tolerance of structured_value: rounding in a computed structured matrix passes
STRUCTURE_TOLERANCE: float = 1e-10


def structured(name: str, pattern: Any) -> tuple[Expression, Expression]:
    """A structured matrix and the variable of its free entries.

    The pattern gives, for each entry of the matrix, the number of the free entry it holds
    (entries with the same number are equal) or -1 for a structural zero. The free entries are
    numbered ``0, ..., m - 1``, each used at least once. For example, ``[[0, 1], [1, 2]]`` is a
    symmetric ``2 x 2`` matrix and ``[[0, -1], [-1, 1]]`` a diagonal one.

    The variable, a vector of the ``m`` free entries named ``name``, is the one to pass to the
    solvers (as a variable or a parameter) and to differentiate with respect to; the matrix is the
    one to use in expressions. A value of the variable (``set``, :func:`~pytenscalc.evaluate`) is
    either the vector of free entries or the full matrix, checked against the structure
    (:func:`structured_value`).

    Args:
        name (str): the name of the variable (and of the matrix in messages), a valid identifier.
        pattern (Any): an integer array, the shape of the matrix.

    Returns:
        tuple[Expression, Expression]: the variable, shape ``(m,)``, and the matrix, shape that of
        ``pattern``.

    Raises:
        ValueError: if the name is not an identifier, or the pattern's free entries are not
            ``0, ..., m - 1`` each used at least once.
    """
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError(f"variable name must be a valid identifier (not {name!r})")
    array = _pattern_array(pattern)
    flat = array.reshape(-1)
    used = np.unique(flat[flat >= 0])
    if np.any(flat < -1) or used.size == 0 or not np.array_equal(used, np.arange(used.size)):
        raise ValueError(
            "the pattern's free entries must be 0, ..., m - 1, each used at least once, and -1 "
            "marks a structural zero"
        )
    structure = Structure(tuple(int(n) for n in array.shape), tuple(int(k) for k in flat))
    free = Expression("variable", (int(used.size),), (name, structure))
    return free, structured_matrix(free)


def _pattern_array(pattern: Any) -> np.ndarray:
    """The pattern as an integer array, checked to have at least one dimension."""
    array = np.asarray(pattern)
    if not np.issubdtype(array.dtype, np.integer) or array.ndim < 1:
        raise ValueError("the pattern must be an integer array with at least one dimension")
    return array


def _gather(vector: Expression, shape: tuple[int, ...], flat: np.ndarray) -> Expression:
    """The matrix of shape ``shape`` whose entry ``i`` (row-major) is ``vector[flat[i]]``, or a
    structural zero where ``flat[i]`` is -1 (kept sparse)."""
    if np.all(flat >= 0):
        return reshape(vector[[int(k) for k in flat]], shape)
    entries = np.flatnonzero(flat >= 0)
    subscripts = np.array(np.unravel_index(entries, shape)).T  # shape: (entries, ndim)
    return vec2tensor(vector[[int(k) for k in flat[entries]]], shape, subscripts)


def structured_matrix(free: Expression) -> Expression:
    """The structured matrix of a variable made by :func:`structured`.

    Args:
        free (Expression): the variable of the free entries.

    Returns:
        Expression: the matrix: a gather of the free entries, placed among the structural zeros
        (kept sparse) when the pattern has some.
    """
    structure = free.structure
    if structure is None:
        raise ValueError(f"variable {free.name} is not the variable of a structured matrix")
    return _gather(free, structure.shape, np.array(structure.pattern))


def structured_from(pattern: Any, pieces: Any) -> Expression:
    """A structured matrix whose entries come from given pieces: variables, parameters, constants
    or any expressions, for example a fixed unit diagonal and a variable of the other entries.

    The pieces are flattened (row-major) and joined, in order, into one vector; the pattern gives,
    for each entry of the matrix, the index in that vector of the value it holds (entries with the
    same index are equal) or -1 for a structural zero. For example, with the pieces
    ``[tc.ones(2), o]`` and ``o`` a vector of one entry, ``[[0, 2], [2, 1]]`` is a symmetric
    ``2 x 2`` matrix with unit diagonal.

    Unlike :func:`structured`, no variable is made: the pieces keep their own names, are passed to
    the solvers and set as any other, and carry no structure (messages name their entries, not the
    matrix's).

    Args:
        pattern (Any): an integer array, the shape of the matrix.
        pieces (Any): an expression or array, or a sequence of them.

    Returns:
        Expression: the matrix, shape that of ``pattern``.

    Raises:
        ValueError: if the pattern holds an index outside ``-1, ..., size - 1``, with ``size`` the
            total number of entries of the pieces.
    """
    array = _pattern_array(pattern)
    if isinstance(pieces, (Expression, np.ndarray)):
        pieces = [pieces]
    flattened = [reshape(piece, (piece.size,)) for piece in map(as_expression, pieces)]
    if not flattened:
        raise ValueError("structured_from needs at least one piece")
    vector = flattened[0] if len(flattened) == 1 else concatenate(flattened)
    flat = array.reshape(-1)
    if np.any(flat < -1) or np.any(flat >= vector.size):
        raise ValueError(
            f"the pattern's indices must be in -1, ..., {vector.size - 1} (the pieces have "
            f"{vector.size} entries in all; -1 marks a structural zero)"
        )
    return _gather(vector, tuple(int(n) for n in array.shape), flat)


def _representatives(structure: Structure) -> np.ndarray:
    """Row-major position, in the matrix, of the entry that stands for each free entry: the last
    one that holds it (the lower triangle of a symmetric matrix)."""
    flat = np.array(structure.pattern)
    positions = np.flatnonzero(flat >= 0)
    representatives = np.full(int(flat.max()) + 1, -1)
    np.maximum.at(representatives, flat[positions], positions)
    return representatives


def entry_position(structure: Structure, k: int) -> tuple[int, ...]:
    """The subscripts of the entry of the matrix that stands for free entry ``k`` (the last that
    holds it, in row-major order: the lower triangle of a symmetric matrix).

    Args:
        structure (Structure): the structure.
        k (int): the free entry.

    Returns:
        tuple[int, ...]: the subscripts in the matrix.
    """
    position = int(_representatives(structure)[k])
    return tuple(int(i) for i in np.unravel_index(position, structure.shape))


def structured_value(name: str, value: Any, structure: Structure) -> np.ndarray:
    """The free entries of a structured matrix, from themselves or from the full matrix.

    A full matrix must have the structure: the entries that hold the same free entry may differ,
    and the structural zeros may differ from 0, by at most ``STRUCTURE_TOLERANCE`` times its
    largest absolute entry (rounding in a computed matrix passes); each free entry is then read
    from its last entry in row-major order (the lower triangle of a symmetric matrix).

    Args:
        name (str): the variable's name (for the error message).
        value (Any): the free entries, shape ``(m,)``, or the matrix, shape ``structure.shape``.
        structure (Structure): the structure.

    Returns:
        np.ndarray: the free entries, shape (m,).

    Raises:
        ValueError: if the value has neither shape, or a matrix does not have the structure.
    """
    array = np.asarray(value, dtype=float)
    flat = np.array(structure.pattern)
    size = int(flat.max()) + 1
    if array.shape == (size,):
        return array
    if array.shape != structure.shape:
        raise ValueError(
            f"value of {name} has shape {array.shape}, neither {(size,)} (its free entries) nor "
            f"{structure.shape} (the structured matrix)"
        )
    entries = array.reshape(-1)
    free = entries[_representatives(structure)]  # shape: (m,)
    held = flat >= 0
    scale = float(np.abs(entries).max(initial=0.0))
    differences = float(np.abs(entries[held] - free[flat[held]]).max(initial=0.0))
    zeros = float(np.abs(entries[~held]).max(initial=0.0))
    if max(differences, zeros) > STRUCTURE_TOLERANCE * scale:
        raise ValueError(
            f"value of {name} does not have its structure (largest difference between entries "
            f"that are one free entry {differences:.3g}, largest structural zero {zeros:.3g}, "
            f"largest entry {scale:.3g})"
        )
    return free


def symmetric(name: str, n: int) -> tuple[Expression, Expression]:
    """A symmetric ``n x n`` matrix and the variable of its ``n (n + 1) / 2`` free entries, the
    lower triangle in row-major order (:func:`structured`).

    Args:
        name (str): the name of the variable.
        n (int): the size.

    Returns:
        tuple[Expression, Expression]: the variable, shape ``(n (n + 1) / 2,)``, and the matrix,
        shape ``(n, n)``.
    """
    rows, columns = np.tril_indices(n)
    pattern = np.zeros((n, n), dtype=int)
    pattern[rows, columns] = np.arange(rows.size)
    pattern[columns, rows] = np.arange(rows.size)
    return structured(name, pattern)


def diagonal(name: str, n: int) -> tuple[Expression, Expression]:
    """A diagonal ``n x n`` matrix and the variable of its diagonal (:func:`structured`).

    Args:
        name (str): the name of the variable.
        n (int): the size.

    Returns:
        tuple[Expression, Expression]: the variable, shape ``(n,)``, and the matrix, shape
        ``(n, n)``, with structural zeros off the diagonal.
    """
    pattern = np.full((n, n), -1)
    pattern[np.arange(n), np.arange(n)] = np.arange(n)
    return structured(name, pattern)


def toeplitz(name: str, rows: int, columns: int | None = None) -> tuple[Expression, Expression]:
    """A Toeplitz matrix (constant along each diagonal) and the variable of its
    ``rows + columns - 1`` diagonals (:func:`structured`).

    Free entry ``k`` is the diagonal ``i - j = k - (columns - 1)``: from the top right corner
    (``k = 0``) to the bottom left one.

    Args:
        name (str): the name of the variable.
        rows (int): the number of rows.
        columns (int | None): the number of columns (default ``rows``).

    Returns:
        tuple[Expression, Expression]: the variable, shape ``(rows + columns - 1,)``, and the
        matrix, shape ``(rows, columns)``.
    """
    columns = rows if columns is None else columns
    i, j = np.indices((rows, columns))
    return structured(name, i - j + columns - 1)


def hankel(name: str, rows: int, columns: int | None = None) -> tuple[Expression, Expression]:
    """A Hankel matrix (constant along each antidiagonal) and the variable of its
    ``rows + columns - 1`` antidiagonals (:func:`structured`): free entry ``k`` is the
    antidiagonal ``i + j = k``.

    Args:
        name (str): the name of the variable.
        rows (int): the number of rows.
        columns (int | None): the number of columns (default ``rows``).

    Returns:
        tuple[Expression, Expression]: the variable, shape ``(rows + columns - 1,)``, and the
        matrix, shape ``(rows, columns)``.
    """
    columns = rows if columns is None else columns
    i, j = np.indices((rows, columns))
    return structured(name, i + j)


def symmetric_from(diagonal: Any, below: Any) -> Expression:
    """A symmetric ``n x n`` matrix from its diagonal and its entries below the diagonal, each a
    variable, a parameter, a constant or any expression (:func:`structured_from`). For example,
    ``tc.symmetric_from(tc.ones(n), o)`` has a fixed unit diagonal.

    Args:
        diagonal (Any): the diagonal, ``n`` entries.
        below (Any): the entries below the diagonal, ``n (n - 1) / 2``, in row-major order (the
            same order as the free entries of :func:`symmetric`, without the diagonal).

    Returns:
        Expression: the matrix, shape ``(n, n)``.

    Raises:
        ValueError: if ``below`` does not have ``n (n - 1) / 2`` entries.
    """
    diagonal = as_expression(diagonal)
    below = as_expression(below)
    n = diagonal.size
    if below.size != n * (n - 1) // 2:
        raise ValueError(
            f"a symmetric {n} x {n} matrix has {n * (n - 1) // 2} entries below the diagonal, "
            f"not {below.size}"
        )
    rows, columns = np.tril_indices(n, -1)
    pattern = np.zeros((n, n), dtype=int)
    pattern[np.arange(n), np.arange(n)] = np.arange(n)
    pattern[rows, columns] = n + np.arange(rows.size)
    pattern[columns, rows] = n + np.arange(rows.size)
    return structured_from(pattern, [diagonal, below])
