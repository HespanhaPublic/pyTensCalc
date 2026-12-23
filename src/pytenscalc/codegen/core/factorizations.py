"""Symbolic LDL and LU factorizations, unrolled into scalar instructions (port of
``sparsity_ldl.m``, ``sparsity_lu.m``, ``sparsity_mldivide_*.m``, ``sparsity_{det,logdet}_*.m``,
``sparsity_ldl_{l,d}.m`` and ``sparsity_lu_{l,u,d}.m`` in ``@csparse``).

The permutations are fixed when the code is generated, from the sparsity pattern (and, for LU,
from random typical values), and the factorization is unrolled into scalar instructions with no
pivoting at run time:

- ``ldl``: symmetric minimum-degree ordering of ``A + A'`` (SuperLU's ``MMD_AT_PLUS_A``, in place
  of MATLAB's ``symamd``), or the grouped minimum degree
  (:func:`~pytenscalc.codegen.core.orderings.grouped_ordering`) with ``ldl_ordering="grouped"``;
- ``lu`` and ``lu_sym``: SuperLU with threshold pivoting 0.01 (in place of MATLAB's
  ``lu(A,.01,'vector')``), on random values in ``[1, 1.5]``, one per distinct instruction of ``A``,
  as TensCalc. As UMFPACK (behind MATLAB's ``lu``), the columns are ordered by minimum degree on
  ``A + A'`` when ``A`` is structurally symmetric, and by ``COLAMD`` otherwise. The row of each pivot is then chosen again structurally: the
  first remaining row with a structural nonzero in the column.

The orderings differ from MATLAB's, so the generated instructions differ from TensCalc's; their
values do not.

A factorization node gets a :class:`FactorSparsity`: the packed factors of the permuted matrix
``F = A[p][:, q]`` (``p == q`` for LDL):

- LDL: the strictly lower entries of the unit lower-triangular ``L`` and the diagonal ``D``,
  ``F = L diag(D) L'``;
- LU: the strictly lower entries of the unit lower-triangular ``L`` and the upper entries of
  ``U``, ``F = L U``.

``ldl`` and ``lu_sym`` use only the lower triangle of ``A``, as :func:`pytenscalc.evaluate`.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .scalarization import InstructionTable, Sparsity, _sparsity

# a sparse matrix of instruction ids: one dict (column -> instruction) per row
Rows = list[dict[int, int]]

LDL_NEEDS_PIVOTING = (
    "ldl needs pivoting: a pivot of the matrix is always zero. In your own computation, use tc.lu "
    "instead of tc.ldl. In a solver, keep the regularization of the Newton matrix (any value of "
    'the option regularization but "none")'
)


@dataclass
class FactorSparsity(Sparsity):
    """Sparsity of a factorization node: packed factors of the permuted matrix.

    Attributes:
        kind (str): ``ldl``, ``lu`` or ``lu_sym``.
        row_permutation (np.ndarray): ``p``, with ``F = A[p][:, q]``; shape: (n,).
        column_permutation (np.ndarray): ``q``; shape: (n,).
    """

    kind: str
    row_permutation: np.ndarray
    column_permutation: np.ndarray

    @property
    def n(self) -> int:
        """int: size of the matrix."""
        return self.shape[0]

    def rows(self) -> Rows:
        """Packed factors as one dict per row.

        Returns:
            Rows: ``rows[i][j]`` is the instruction of entry ``(i, j)`` of the packed factors.
        """
        result: Rows = [{} for _ in range(self.n)]
        for index, instruction in zip(self.indices, self.instructions):
            row, column = divmod(int(index), self.n)
            result[row][column] = int(instruction)
        return result

    def diagonal(self) -> list[int]:
        """Instructions of the diagonal (``D`` for LDL, the diagonal of ``U`` for LU).

        Returns:
            list[int]: one instruction per row.
        """
        rows = self.rows()
        if any(i not in row for i, row in enumerate(rows)):
            raise ValueError(f"{self.kind}: the matrix is structurally singular")
        return [row[i] for i, row in enumerate(rows)]

    def permutation_sign(self) -> int:
        """Sign of the permutations: ``det(A) = sign * det(F)``.

        Returns:
            int: 1 or -1.
        """
        return _sign(self.row_permutation) * _sign(self.column_permutation)


def _sign(permutation: np.ndarray) -> int:
    """Sign of a permutation (from its number of even cycles)."""
    seen = np.zeros(len(permutation), dtype=bool)
    sign = 1
    for start in range(len(permutation)):
        length = 0
        k = start
        while not seen[k]:
            seen[k] = True
            k = int(permutation[k])
            length += 1
        if length and length % 2 == 0:
            sign = -sign
    return sign


def _matrix_rows(x: Sparsity) -> Rows:
    """A square matrix as one dict per row."""
    n = x.shape[0]
    rows: Rows = [{} for _ in range(n)]
    for index, instruction in zip(x.indices, x.instructions):
        row, column = divmod(int(index), n)
        rows[row][column] = int(instruction)
    return rows


def _symmetric_from_lower(rows: Rows) -> Rows:
    """Symmetric matrix from the lower triangle (upper entries are ignored)."""
    result: Rows = [{} for _ in rows]
    for i, row in enumerate(rows):
        for j, instruction in row.items():
            if j <= i:
                result[i][j] = instruction
                result[j][i] = instruction
    return result


# a structural nonzero that is 0 at a typical instance gets this times the largest value
TINY_TYPICAL = 1e-12


def _typical_values(
    rows: Rows, seed: int = 0, instruction_values: Mapping[int, float] | None = None
) -> np.ndarray:
    """Dense matrix with random values in [1, 1.5], equal for equal instructions (TensCalc's
    choice of typical values), or with the values of the instructions when given (a structural
    nonzero that is 0 there gets a value ``TINY_TYPICAL`` times the largest, to keep the
    pattern)."""
    n = len(rows)
    instructions = sorted({k for row in rows for k in row.values()})
    if instruction_values is not None:
        given = np.array([instruction_values[k] for k in instructions])  # shape: (nnz,)
        largest = float(np.max(np.abs(given), initial=0.0)) or 1.0
        given[given == 0] = TINY_TYPICAL * largest
        value_of = dict(zip(instructions, given))
    else:
        rng = np.random.default_rng(seed)
        value_of = dict(zip(instructions, 1 + 0.5 * rng.random(len(instructions))))
    matrix = np.zeros((n, n))  # shape: (n, n)
    for i, row in enumerate(rows):
        for j, instruction in row.items():
            matrix[i, j] = value_of[instruction]
    return matrix


def _typical_sparse(rows: Rows, seed: int = 0) -> Any:
    """The values of :func:`_typical_values`, as a ``scipy.sparse`` CSR matrix."""
    import scipy.sparse

    n = len(rows)
    instructions = sorted({k for row in rows for k in row.values()})
    rng = np.random.default_rng(seed)
    value_of = dict(zip(instructions, 1 + 0.5 * rng.random(len(instructions))))
    row_index = [i for i, row in enumerate(rows) for _ in row]
    column_index = [j for row in rows for j in row]
    values = [value_of[k] for row in rows for k in row.values()]
    return scipy.sparse.csr_matrix((values, (row_index, column_index)), shape=(n, n))


def _without_vanishing_pivots(rows: Rows, permutation: np.ndarray) -> np.ndarray:
    """The ordering with the pivots that vanish for typical values moved later
    (:func:`~pytenscalc.codegen.core.orderings.postpone_vanishing_pivots`), with a
    :class:`~pytenscalc.codegen.core.orderings.VanishingPivotWarning` when there are some."""
    from .orderings import VanishingPivotWarning, postpone_vanishing_pivots

    changed, moved = postpone_vanishing_pivots(_typical_sparse(rows), permutation)
    if moved:
        warnings.warn(
            f"ldl: {moved} pivot(s) of the order fixed from the sparsity pattern vanish for random "
            f"values of the entries (matrix of size {len(rows)}); they were moved later. The "
            "structure warnings of the build (StructureWarning), if any, may name the cause",
            VanishingPivotWarning,
            stacklevel=2,
        )
    return changed


def _symmetric_ordering(rows: Rows, method: str = "minimum_degree") -> np.ndarray:
    """Symmetric ordering of the pattern of ``A + A'`` (only the pattern matters).

    Args:
        rows (Rows): the matrix.
        method (str): ``"minimum_degree"`` (SuperLU's ``MMD_AT_PLUS_A``) or ``"grouped"``
            (:func:`~pytenscalc.codegen.core.orderings.grouped_ordering`).

    Returns:
        np.ndarray: ``p``, so that ``A[p][:, p]`` has little fill-in, with each structurally zero
        diagonal entry pivoted only after it is filled
        (:func:`~pytenscalc.codegen.core.orderings.postpone_zero_pivots`) and each pivot that
        vanishes for typical values moved later (:func:`_without_vanishing_pivots`); shape: (n,).
    """
    from .orderings import LDL_ORDERINGS, grouped_ordering, postpone_zero_pivots

    if method not in LDL_ORDERINGS:
        raise ValueError(f"unknown LDL ordering {method!r} (one of {LDL_ORDERINGS})")
    n = len(rows)
    if sum(len(row) for row in rows) == n * n:
        return np.arange(n)
    if method == "grouped":
        return _without_vanishing_pivots(rows, postpone_zero_pivots(rows, grouped_ordering(rows)))
    # "stages" orders on the blocks (stage_ldl); a matrix factored here has no stages
    import scipy.sparse
    import scipy.sparse.linalg

    pattern = (_typical_values(rows) != 0).astype(float)  # shape: (n, n)
    pattern = pattern + pattern.T
    np.fill_diagonal(pattern, 0.0)
    # a dominant diagonal: SuperLU cannot fail, and MMD ignores the diagonal
    matrix = pattern + np.diag(1.0 + pattern.sum(axis=1))  # shape: (n, n)
    factor = scipy.sparse.linalg.splu(
        scipy.sparse.csc_matrix(matrix),
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )
    # a zero diagonal entry pivots only once filled (MMD does not see the diagonal)
    return _without_vanishing_pivots(rows, postpone_zero_pivots(rows, np.argsort(factor.perm_c)))


def _lu_ordering(
    rows: Rows, instruction_values: Mapping[int, float] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Row and column orderings of an LU factorization with threshold pivoting.

    Args:
        rows (Rows): the matrix.
        instruction_values (Mapping[int, float] | None): the values of the matrix's instructions
            at a typical instance; default random values (:func:`_typical_values`).

    Returns:
        tuple[np.ndarray, np.ndarray]: ``p`` and ``q``, so that ``A[p][:, q]`` has little fill-in
        and large pivots for typical values.
    """
    n = len(rows)
    import scipy.sparse
    import scipy.sparse.linalg

    values = _typical_values(rows, instruction_values=instruction_values)  # shape: (n, n)
    pattern = values != 0
    # as UMFPACK (MATLAB's lu): a symmetric ordering for structurally symmetric matrices
    symmetric = bool(np.all(pattern == pattern.T))
    try:
        factor = scipy.sparse.linalg.splu(
            scipy.sparse.csc_matrix(values),
            permc_spec="MMD_AT_PLUS_A" if symmetric else "COLAMD",
            diag_pivot_thresh=0.01,
            options={"SymmetricMode": symmetric},
        )
    except RuntimeError:  # singular for the random values: let the structural pivoting decide
        return np.arange(n), np.arange(n)
    return np.argsort(factor.perm_r), np.argsort(factor.perm_c)


def _permute(rows: Rows, p: np.ndarray, q: np.ndarray) -> Rows:
    """``A[p][:, q]``."""
    inverse_q = np.argsort(q)
    return [{int(inverse_q[j]): k for j, k in rows[int(i)].items()} for i in p]


def _dot(
    table: InstructionTable,
    head: tuple[int, ...],
    pairs: list[tuple[int, int]],
    divisor: int | None,
) -> int:
    """``(head - sum(a * b for a, b in pairs)) / divisor``, with ``head`` empty or one instruction
    and ``divisor`` optional, as one instruction."""
    flat = tuple(k for pair in pairs for k in pair)
    if not pairs:
        if not head:
            raise ValueError("internal error: empty dot product")
        if divisor is None:
            return head[0]
        return table.add("div", None, (head[0], divisor))
    if divisor is None:
        return table.add("plus_minus_dot" if head else "minus_dot", None, head + flat)
    if head:
        return table.add("plus_minus_dot_div", None, (head[0], divisor) + flat)
    return table.add("minus_dot_div", None, (divisor,) + flat)


def factorize(
    kind: str,
    x: Sparsity,
    table: InstructionTable,
    pivot_threshold: float = 0.0,
    ordering: tuple[np.ndarray, np.ndarray] | None = None,
    ldl_ordering: str = "minimum_degree",
    typical_values: Mapping[int, float] | None = None,
) -> FactorSparsity:
    """Unroll an LDL or LU factorization into scalar instructions.

    Args:
        kind (str): ``ldl``, ``lu`` or ``lu_sym``.
        x (Sparsity): the matrix.
        table (InstructionTable): table where instructions are added.
        pivot_threshold (float): for ``lu``, each pivot smaller in absolute value than
            ``pivot_threshold`` times the largest absolute value in its column of ``x`` is
            replaced by that value, with its sign (``guard_pivot`` instructions); 0 keeps every
            pivot.
        ordering (tuple[np.ndarray, np.ndarray] | None): for ``ldl`` only, the permutations
            ``p`` and ``q`` of an earlier factorization of a matrix with the same pattern (the
            ``row_permutation`` and ``column_permutation`` of its :class:`FactorSparsity`, from
            :func:`factorize` or :func:`factorize_pattern`), used instead of ordering the matrix
            again (LDL's ordering depends only on the pattern); None orders it.
        ldl_ordering (str): for ``ldl`` without ``ordering``, the method of
            :func:`_symmetric_ordering`.
        typical_values (Mapping[int, float] | None): for ``lu``, the values of the matrix's
            instructions at a typical instance, from which its pivot order comes
            (:func:`_lu_ordering`); default random values.

    Returns:
        FactorSparsity: the packed factors.
    """
    if len(x.shape) != 2 or x.shape[0] != x.shape[1]:
        raise ValueError(f"{kind} needs a square matrix (not {x.shape})")
    rows = _matrix_rows(x)
    if kind in ("ldl", "lu_sym"):
        rows = _symmetric_from_lower(rows)
    if kind == "ldl":
        return _ldl(rows, table, ordering, ldl_ordering)
    if kind in ("lu", "lu_sym"):
        if ordering is not None:
            raise ValueError("a given ordering is for ldl only")
        return _lu(kind, rows, table, pivot_threshold, typical_values)
    raise NotImplementedError(f"scalar instructions for {kind} are not implemented")


def _ldl(
    rows: Rows,
    table: InstructionTable,
    ordering: tuple[np.ndarray, np.ndarray] | None = None,
    method: str = "minimum_degree",
) -> FactorSparsity:
    """LDL factorization of a symmetric matrix (``sparsity_ldl.m``), in the order of
    ``ordering[0]`` when given, else of :func:`_symmetric_ordering` with ``method``."""
    n = len(rows)
    p = _symmetric_ordering(rows, method) if ordering is None else np.array(ordering[0])
    a = _permute(rows, p, p)
    lower: Rows = [{} for _ in range(n)]  # strictly lower entries of L, by row
    lower_columns: list[list[int]] = [[] for _ in range(n)]  # rows of each column of L
    diagonal: list[int] = []
    for column in range(n):
        # v[k] = L[column, k] * D[k]
        v = {
            k: table.add("sumprod", (2, 1), (instruction, diagonal[k]))
            for k, instruction in lower[column].items()
        }
        pairs = [(lower[column][k], v[k]) for k in sorted(v)]
        head = (a[column][column],) if column in a[column] else ()
        if not head and not pairs:
            raise ValueError(LDL_NEEDS_PIVOTING)
        diagonal.append(_dot(table, head, pairs, None))
        below = {i for i in a[column] if i > column}
        for k in v:
            below.update(i for i in lower_columns[k] if i > column)
        for row in sorted(below):
            pairs = [(lower[row][k], v[k]) for k in sorted(lower[row]) if k in v]
            head = (a[row][column],) if column in a[row] else ()
            lower[row][column] = _dot(table, head, pairs, diagonal[column])
            lower_columns[column].append(row)
    indices = []
    instructions = []
    for i in range(n):
        for j, instruction in lower[i].items():
            indices.append(i * n + j)
            instructions.append(instruction)
        indices.append(i * n + i)
        instructions.append(diagonal[i])
    packed = _sparsity((n, n), indices, instructions)
    return FactorSparsity(packed.shape, packed.indices, packed.instructions, "ldl", p, p.copy())


def _lu(
    kind: str,
    rows: Rows,
    table: InstructionTable,
    pivot_threshold: float = 0.0,
    typical_values: Mapping[int, float] | None = None,
) -> FactorSparsity:
    """LU factorization (``sparsity_lu.m``): rows are eliminated in the order of ``p``, the pivot
    of each column being the first remaining row with a structural nonzero there. With a
    positive ``pivot_threshold``, each pivot is replaced by a ``guard_pivot`` instruction (not in
    TensCalc). The order comes from ``typical_values`` when given (:func:`_lu_ordering`)."""
    n = len(rows)
    p, q = _lu_ordering(rows, typical_values)
    a = _permute(rows, p, q)
    # largest absolute value of each column of the matrix, for the pivot guards
    scales: list[int | None] = [None] * n
    if pivot_threshold > 0:
        columns: list[list[int]] = [[] for _ in range(n)]
        for row in a:
            for j, k in row.items():
                columns[j].append(k)
        scales = [table.add("max_abs", None, tuple(c)) if c else None for c in columns]
    column_rows: list[set[int]] = [set() for _ in range(n)]  # rows with a nonzero in each column
    for i, row in enumerate(a):
        for j in row:
            column_rows[j].add(i)
    used = np.zeros(n, dtype=bool)
    pivots: list[int] = []
    for column in range(n):
        candidates = sorted(i for i in column_rows[column] if not used[i])
        if not candidates:
            raise ValueError(f"{kind}: the matrix is structurally singular (column {column})")
        pivot = candidates[0]
        used[pivot] = True
        pivots.append(pivot)
        if scales[column] is not None:
            guarded = (a[pivot][column], scales[column])
            a[pivot][column] = table.add("guard_pivot", pivot_threshold, guarded)
        upper = {j: k for j, k in a[pivot].items() if j > column}
        for row in candidates[1:]:
            multiplier = table.add("div", None, (a[row][column], a[pivot][column]))
            a[row][column] = multiplier
            for j, k in upper.items():
                if j in a[row]:
                    a[row][j] = table.add("plus_minus_dot", None, (a[row][j], multiplier, k))
                else:
                    a[row][j] = table.add("minus_dot", None, (multiplier, k))
                    column_rows[j].add(row)
    indices = []
    instructions = []
    for i, old in enumerate(pivots):
        for j, instruction in a[old].items():
            indices.append(i * n + j)
            instructions.append(instruction)
    packed = _sparsity((n, n), indices, instructions)
    return FactorSparsity(
        packed.shape, packed.indices, packed.instructions, kind, p[pivots], q.copy()
    )


def factorize_pattern(
    kind: str, x: Sparsity, table: InstructionTable, ldl_ordering: str = "minimum_degree"
) -> FactorSparsity:
    """The pattern of :func:`factorize`, with one ``opaque`` instruction per nonzero.

    The orderings are those of :func:`factorize`. For LDL, the pattern of each column of ``L``
    comes from the elimination tree: the column of the matrix below the diagonal and the columns
    of its children in the tree, in time proportional to the nonzeros of ``L`` (the unrolled
    factorization takes time proportional to its multiplications: about ``n^3 / 3`` for a dense
    block of size ``n``). For LU, the structural elimination of :func:`_lu`, without instructions.

    Args:
        kind (str): ``ldl``, ``lu`` or ``lu_sym``.
        x (Sparsity): the matrix.
        table (InstructionTable): table where instructions are added.
        ldl_ordering (str): for ``ldl``, the method of :func:`_symmetric_ordering`.

    Returns:
        FactorSparsity: the packed factors, with the pattern of :func:`factorize`.
    """
    if len(x.shape) != 2 or x.shape[0] != x.shape[1]:
        raise ValueError(f"{kind} needs a square matrix (not {x.shape})")
    n = x.shape[0]
    rows = _matrix_rows(x)
    if kind in ("ldl", "lu_sym"):
        rows = _symmetric_from_lower(rows)
    if kind == "ldl":
        p = q = _symmetric_ordering(rows, ldl_ordering)
        a = _permute(rows, p, p)
        below: list[set[int]] = [set() for _ in range(n)]  # rows of each column of L
        children: list[list[int]] = [[] for _ in range(n)]
        has_lower = np.zeros(n, dtype=bool)  # rows of L with a strictly lower entry
        for column in range(n):
            pattern = {i for i in a[column] if i > column}  # symmetric: a[column] is the column
            for child in children[column]:
                pattern |= below[child]
            pattern.discard(column)
            if column not in a[column] and not has_lower[column]:
                raise ValueError(LDL_NEEDS_PIVOTING)
            below[column] = pattern
            if pattern:
                children[min(pattern)].append(column)
                has_lower[list(pattern)] = True
        entry_rows = [np.fromiter(below[j], dtype=np.int64, count=len(below[j])) for j in range(n)]
        lower_rows = np.concatenate([np.arange(n, dtype=np.int64), *entry_rows])
        lower_columns = np.concatenate(
            [np.arange(n, dtype=np.int64)]
            + [np.full(len(r), j, dtype=np.int64) for j, r in enumerate(entry_rows)]
        )
        pivots = None
    else:
        p, q = _lu_ordering(rows)
        a_sets = [set(row) for row in _permute(rows, p, q)]
        column_rows: list[set[int]] = [set() for _ in range(n)]
        for i, row in enumerate(a_sets):
            for j in row:
                column_rows[j].add(i)
        used = np.zeros(n, dtype=bool)
        pivots = []
        for column in range(n):
            candidates = sorted(i for i in column_rows[column] if not used[i])
            if not candidates:
                raise ValueError(f"{kind}: the matrix is structurally singular (column {column})")
            pivot = candidates[0]
            used[pivot] = True
            pivots.append(pivot)
            upper = {j for j in a_sets[pivot] if j > column}
            for row in candidates[1:]:
                for j in upper - a_sets[row]:
                    column_rows[j].add(row)
                a_sets[row] |= upper
        lower_rows = np.concatenate(
            [np.full(len(a_sets[old]), i, dtype=np.int64) for i, old in enumerate(pivots)]
        )
        lower_columns = np.concatenate(
            [np.fromiter(a_sets[old], dtype=np.int64, count=len(a_sets[old])) for old in pivots]
        )
    indices = lower_rows * n + lower_columns
    packed = _sparsity((n, n), indices, table.add_opaque(len(indices)))
    if pivots is not None:
        p = p[pivots]
    return FactorSparsity(packed.shape, packed.indices, packed.instructions, kind, p, q.copy())


def solve_pattern(factor: FactorSparsity, b: Sparsity, table: InstructionTable) -> Sparsity:
    """The pattern of :func:`solve`, with one ``opaque`` instruction per nonzero.

    Args:
        factor (FactorSparsity): the factors of ``A`` (n by n).
        b (Sparsity): right-hand side; its first dimension is n, the others are columns.
        table (InstructionTable): table where instructions are added.

    Returns:
        Sparsity: the solution's pattern, with the shape of ``b``.
    """
    n = factor.n
    if not b.shape or b.shape[0] != n:
        raise ValueError(f"solve: incompatible shapes {factor.shape} and {b.shape}")
    if b.nnz == 0:
        return _sparsity(b.shape, [], [])
    m = int(np.prod(b.shape[1:], dtype=np.int64))
    rows, columns = np.divmod(np.asarray(b.indices, dtype=np.int64), m)
    packed_rows, packed_columns = np.divmod(np.asarray(factor.indices, dtype=np.int64), n)
    # the columns of each triangle by row: L strictly lower; U, or L' for LDL, strictly upper
    lower_of: list[list[int]] = [[] for _ in range(n)]
    upper_of: list[list[int]] = [[] for _ in range(n)]
    for i, j in zip(packed_rows.tolist(), packed_columns.tolist()):
        if j < i:
            lower_of[i].append(j)
            if factor.kind == "ldl":
                upper_of[j].append(i)
        elif j > i and factor.kind != "ldl":
            upper_of[i].append(j)
    inverse_p = np.argsort(factor.row_permutation)
    q = factor.column_permutation
    indices = []
    for column in range(m):
        y = set(inverse_p[rows[columns == column]].tolist())
        if not y:
            continue
        for row in range(min(y), n):
            if row not in y and any(k in y for k in lower_of[row]):
                y.add(row)
        for row in range(n - 1, -1, -1):
            if row not in y and any(k in y for k in upper_of[row]):
                y.add(row)
        solution = q[np.fromiter(y, dtype=np.int64, count=len(y))]
        indices.append(solution * m + column)
    indices = np.concatenate(indices)
    return _sparsity(b.shape, indices, table.add_opaque(len(indices)))


def solve(factor: FactorSparsity, b: Sparsity, table: InstructionTable) -> Sparsity:
    """``A \\ b`` from the factors of ``A`` (``sparsity_mldivide_l1.m``, ``_d``, ``_u``, ``_u1``).

    Args:
        factor (FactorSparsity): the factors of ``A`` (n by n).
        b (Sparsity): right-hand side; its first dimension is n, the others are columns.
        table (InstructionTable): table where instructions are added.

    Returns:
        Sparsity: the solution, with the shape of ``b``.
    """
    n = factor.n
    if not b.shape or b.shape[0] != n:
        raise ValueError(f"solve: incompatible shapes {factor.shape} and {b.shape}")
    if b.nnz == 0:
        return _sparsity(b.shape, [], [])
    m = int(np.prod(b.shape[1:], dtype=np.int64))
    columns: list[dict[int, int]] = [{} for _ in range(m)]
    for index, instruction in zip(b.indices, b.instructions):
        row, column = divmod(int(index), m)
        columns[column][row] = int(instruction)
    triangles = _triangles(factor)
    indices = []
    instructions = []
    for column, values in enumerate(columns):
        for row, instruction in _solve_column(factor, triangles, values, table).items():
            indices.append(row * m + column)
            instructions.append(instruction)
    return _sparsity(b.shape, indices, instructions)


def _triangles(factor: FactorSparsity) -> tuple[Rows, Rows, list[int | None], list[int] | None]:
    """The parts of the factors that the solves use.

    Returns:
        tuple[Rows, Rows, list[int | None], list[int] | None]: the strictly lower entries of
        ``L``, the strictly upper entries of the second triangle (``L'`` or ``U``), the divisors
        of the backward solve (none for LDL, the diagonal of ``U`` for LU), and ``D`` for LDL.
    """
    n = factor.n
    packed = factor.rows()
    lower = [{j: k for j, k in row.items() if j < i} for i, row in enumerate(packed)]
    if factor.kind == "ldl":
        upper: Rows = [{} for _ in range(n)]  # L' (unit upper)
        for i, row in enumerate(lower):
            for j, k in row.items():
                upper[j][i] = k
        return lower, upper, [None] * n, factor.diagonal()
    upper = [{j: k for j, k in row.items() if j > i} for i, row in enumerate(packed)]
    return lower, upper, list(factor.diagonal()), None


def _solve_column(
    factor: FactorSparsity,
    triangles: tuple[Rows, Rows, list[int | None], list[int] | None],
    b: dict[int, int],
    table: InstructionTable,
) -> dict[int, int]:
    """Solve for one column: forward with the unit ``L``, then ``D`` and ``L'`` (LDL) or ``U``
    (LU).

    Args:
        factor (FactorSparsity): the factors.
        triangles (tuple): the parts of the factors, from :func:`_triangles`.
        b (dict[int, int]): instruction of each structural nonzero of the column (by row).
        table (InstructionTable): table where instructions are added.

    Returns:
        dict[int, int]: instruction of each structural nonzero of the solution (by row).
    """
    if not b:
        return {}
    lower, upper, divisors, diagonal = triangles
    n = factor.n
    inverse_p = np.argsort(factor.row_permutation)
    y = {int(inverse_p[row]): instruction for row, instruction in b.items()}
    for row in range(min(y), n):
        pairs = [(lower[row][k], y[k]) for k in sorted(lower[row]) if k in y]
        if pairs:
            y[row] = _dot(table, (y[row],) if row in y else (), pairs, None)
    if diagonal is not None:
        y = {i: table.add("div", None, (k, diagonal[i])) for i, k in y.items()}
    for row in range(n - 1, -1, -1):
        pairs = [(upper[row][k], y[k]) for k in sorted(upper[row]) if k in y]
        if pairs or (row in y and divisors[row] is not None):
            y[row] = _dot(table, (y[row],) if row in y else (), pairs, divisors[row])
    q = factor.column_permutation
    return {int(q[i]): k for i, k in y.items()}


def identity(n: int, table: InstructionTable) -> Sparsity:
    """Sparsity of the n by n identity matrix."""
    one = table.add("load", 1.0)
    return _sparsity((n, n), np.arange(n) * (n + 1), np.full(n, one))


def determinant(factor: FactorSparsity, table: InstructionTable) -> Sparsity:
    """``det(A)`` (``sparsity_det_ldl.m``, ``sparsity_det_lu.m``)."""
    diagonal = factor.diagonal()
    if len(diagonal) == 1:
        instruction = diagonal[0]
    else:
        instruction = table.add("sumprod", (len(diagonal), 1), diagonal)
    if factor.permutation_sign() < 0:
        instruction = table.add("sum", (-1,), (instruction,))
    return _sparsity((), [0], [instruction])


def log_determinant(factor: FactorSparsity, table: InstructionTable) -> Sparsity:
    """``log(|det(A)|)`` (``sparsity_logdet_ldl.m``, ``sparsity_logdet_lu.m``)."""
    logs = [
        table.add("componentwise", ("log", ()), (table.add("abs", None, (k,)),))
        for k in factor.diagonal()
    ]
    instruction = logs[0] if len(logs) == 1 else table.add("sum", (1,) * len(logs), logs)
    return _sparsity((), [0], [instruction])


def trace(x: Sparsity, table: InstructionTable) -> Sparsity:
    """Trace of a square matrix."""
    n = x.shape[0]
    diagonal = [int(k) for i, k in zip(x.indices, x.instructions) if i % (n + 1) == 0]
    if not diagonal:
        return _sparsity((), [], [])
    if len(diagonal) == 1:
        return _sparsity((), [0], diagonal)
    return _sparsity((), [0], [table.add("sum", (1,) * len(diagonal), diagonal)])


def factor_part(kind: str, factor: FactorSparsity, table: InstructionTable) -> Sparsity:
    """The factors themselves, up to a permutation (``sparsity_ldl_l.m``, ``sparsity_ldl_d.m``,
    ``sparsity_lu_l.m``, ``sparsity_lu_u.m``, ``sparsity_lu_d.m``).

    - ``ldl_l`` is ``P' L`` (row ``i`` of ``L`` is row ``p[i]``) and ``ldl_d`` is ``D``, so
      ``A = ldl_l diag(ldl_d) ldl_l'``;
    - ``lu_l`` is ``P' L`` and ``lu_u`` is ``U Q'`` (column ``j`` of ``U`` is column ``q[j]``), so
      ``A = lu_l lu_u``; ``lu_d`` is the diagonal of ``U``.

    Args:
        kind (str): ``ldl_l``, ``ldl_d``, ``lu_l``, ``lu_u`` or ``lu_d``.
        factor (FactorSparsity): the factors.
        table (InstructionTable): table where instructions are added.

    Returns:
        Sparsity: the part.
    """
    n = factor.n
    if kind in ("ldl_d", "lu_d"):
        return _sparsity((n,), np.arange(n), factor.diagonal())
    rows = factor.rows()
    p = factor.row_permutation
    q = factor.column_permutation
    indices = []
    instructions = []
    if kind in ("ldl_l", "lu_l"):
        one = table.add("load", 1.0)
        for i, row in enumerate(rows):
            for j, k in row.items():
                if j < i:
                    indices.append(int(p[i]) * n + j)
                    instructions.append(k)
            indices.append(int(p[i]) * n + i)
            instructions.append(one)
    elif kind == "lu_u":
        for i, row in enumerate(rows):
            for j, k in row.items():
                if j >= i:
                    indices.append(i * n + int(q[j]))
                    instructions.append(k)
    else:
        raise ValueError(f"unknown factor {kind}")
    return _sparsity((n, n), indices, instructions)
