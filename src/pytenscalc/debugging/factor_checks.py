"""Checks of the factorizations of a solver's Newton matrices (the guide's Steps 5 and 6).

Run with ``python -m pytenscalc.debugging factors PROBLEM`` (see :mod:`pytenscalc.debugging`).
The problem's computations are captured when its solver is declared (no code is generated), and
for each ``ldl`` and ``lu`` node it prints:

- the matrix's size, nonzeros, structurally zero diagonal entries and entries without a transposed
  partner (a matrix whose rows and columns are in different orders has many);
- for an ``ldl``, the stage LDL of ``c-blocks`` (``c_ldl_ordering="stages"``) run by
  ``stage_ldl.run_program`` on random values with the matrix's pattern (diagonally dominant, so
  that every pivot order works) against a dense LDL in the same order: the relative error of
  ``L D L'`` and of a solve (about 1e-16 when right) and, when wrong, the first wrong pivot and
  its wrong entries, which localize the faulty operation;
- the pivots of an elimination without pivoting in that order (minimum degree when the matrix has
  no stages), on random values in [1, 1.5] with the matrix's pattern (the values the scalar LU
  chooses its pivots on): how many are exactly zero or below 1e-2 of their column's largest entry.
  Zero pivots there mean that a fixed pivot order cannot work on this pattern without perturbed
  pivots or a row permutation.
"""

from __future__ import annotations

import contextlib
import importlib
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from ..codegen.core.blocks import block_sparsities
from ..codegen.core.factorizations import _symmetric_ordering
from ..codegen.core.stage_ldl import (
    NoStages,
    factor_pivots,
    ldl_program,
    run_program,
    solve_program,
    stage_factor,
)

TOLERANCE = 1e-10  # relative error above which the stage LDL is wrong


class _Captured(Exception):
    """Raised instead of generating the code, carrying the computation."""

    def __init__(self, code: Any, variant: str) -> None:
        super().__init__("captured")
        self.code = code
        self.variant = variant


@contextlib.contextmanager
def _capturing() -> Iterator[None]:
    """Stop every solver declared inside the block before its code is generated (raising
    :class:`_Captured`), in a fresh cache folder so that generation is reached."""
    # the module, not the function of the same name that the package exports
    optimize_module = importlib.import_module("pytenscalc.solvers.optimize_solver")
    write_code = optimize_module.write_code

    def capture(code: Any, backend: str, classname: str, folder: Any, variant: str, *a, **k):
        raise _Captured(code, variant)

    optimize_module.write_code = capture
    try:
        yield
    finally:
        optimize_module.write_code = write_code


def captured_computations(problem: Any) -> list[tuple[str, Any]]:
    """The computations of the problem's solver: (variant, code), without generating code."""
    with _capturing(), tempfile.TemporaryDirectory() as folder:
        try:
            problem.build("python", Path(folder))
        except _Captured as captured:
            return [(captured.variant, captured.code)]
    raise RuntimeError("the problem's build declared no solver")


def structure(pattern: np.ndarray) -> str:
    """The matrix's size, nonzeros, structurally zero diagonal and unpaired entries."""
    asymmetric = int(np.count_nonzero(pattern & ~pattern.T))
    zero_diagonal = int(np.count_nonzero(~pattern.diagonal()))
    return (
        f"{pattern.shape[0]} rows, {int(pattern.sum())} nonzeros, {zero_diagonal} zero diagonal "
        f"entries, {asymmetric} entries without a transposed partner"
    )


def check_stage_ldl(factor: Any, pattern: np.ndarray, seed: int) -> None:
    """The stage LDL's programs against a dense LDL in the same order, on random values."""
    n = pattern.shape[0]
    rng = np.random.default_rng(seed)
    symmetric = pattern | pattern.T
    a = np.where(np.tril(symmetric, -1), rng.standard_normal((n, n)), 0.0)
    a = a + a.T
    a += np.diag(1 + np.abs(a).sum(axis=1))
    program = ldl_program(factor)
    solve = solve_program(factor, program.slots)
    slots = program.slots
    folded = factor.fold.row if factor.fold is not None else (lambda row: row)
    for row in range(n):
        slots.key("y", folded(row))
    slots.place()
    memory = np.full(slots.size, 7.0)  # garbage in the slots without an entry
    for i, k in zip(*np.nonzero(np.tril(a))):
        memory[slots.slot(slots.key("F", folded(i), folded(k)))] = a[i, k]
    run_program(program, memory)
    pivots = factor_pivots(factor)
    order = [p for p, _ in pivots]
    # dense LDL of the permuted matrix, in the same order
    m = a[np.ix_(order, order)].copy()
    lower, diagonal = np.eye(n), np.zeros(n)
    for j in range(n):
        diagonal[j] = m[j, j]
        lower[j + 1 :, j] = m[j + 1 :, j] / diagonal[j]
        m[j + 1 :, j + 1 :] -= np.outer(lower[j + 1 :, j], lower[j + 1 :, j]) * diagonal[j]
    position = {p: q for q, p in enumerate(order)}
    worst = 0.0
    first_wrong = None
    for q, (p, column) in enumerate(pivots):
        d = memory[slots.slot(slots.key("F", folded(p), folded(p)))]
        wrong = []
        for i in column:
            value = memory[slots.slot(slots.key("F", folded(i), folded(p)))]
            exact = lower[position[i], q]
            error = abs(value - exact) / max(1.0, abs(exact))
            worst = max(worst, error)
            if error > TOLERANCE:
                wrong.append((int(i), float(value), float(exact)))
        error = abs(d - diagonal[q]) / abs(diagonal[q])
        worst = max(worst, error)
        if first_wrong is None and (error > TOLERANCE or wrong):
            first_wrong = (q, int(p), float(d), float(diagonal[q]), wrong[:4])
    b = rng.standard_normal(n)
    for row in range(n):
        memory[slots.slot(slots.key("y", folded(row)))] = b[row]
    run_program(solve, memory)
    x = np.array([memory[slots.slot(slots.key("y", folded(row)))] for row in range(n)])
    residual = float(np.abs(a @ x - b).max() / np.abs(b).max())
    print(f"    stage LDL: largest relative error {worst:.1e}, solve residual {residual:.1e}")
    if first_wrong is not None:
        q, p, d, exact, wrong = first_wrong
        print(
            f"    first wrong pivot: number {q}, row {p}: D {d:.6g} (exact {exact:.6g}); "
            f"wrong L entries (row, value, exact): {wrong}"
        )


def check_pivots(order: list[int], pattern: np.ndarray, seed: int) -> None:
    """An elimination without pivoting in ``order``, on random values in [1, 1.5]."""
    n = pattern.shape[0]
    rng = np.random.default_rng(seed)
    a = np.where(pattern, rng.uniform(1.0, 1.5, (n, n)), 0.0)
    column_max = np.abs(a).max(axis=0)
    m = a[np.ix_(order, order)].copy()
    ratios = np.zeros(n)
    zeros = []
    for j in range(n):
        largest = column_max[order[j]]
        pivot = m[j, j]
        ratios[j] = abs(pivot) / largest
        if abs(pivot) < 1e-8 * largest:  # perturbed, as the C backends' LU does
            zeros.append(int(order[j]))
            pivot = largest
            m[j, j] = pivot
        m[j + 1 :, j] /= pivot
        m[j + 1 :, j + 1 :] -= np.outer(m[j + 1 :, j], m[j, j + 1 :])
    print(
        f"    pivots in this order: {len(zeros)} zero (rows {zeros[:10]}), "
        f"{int(np.count_nonzero(ratios < 1e-2))} below 1e-2 of their column's largest entry"
    )


def factors(problem: Any, seed: int = 0) -> None:
    """Print the checks of every ``ldl`` and ``lu`` of the problem's solver."""
    for variant, code in captured_computations(problem):
        graph = code.graph()
        blocks = block_sparsities(graph)
        for k, node in enumerate(graph.nodes):
            if node.kind not in ("ldl", "lu", "lu_sym"):
                continue
            sparsity = blocks.sparsities[graph.operands[k][0]]
            n = sparsity.shape[0]
            pattern = np.zeros((n, n), dtype=bool)
            pattern[np.unravel_index(sparsity.indices(), sparsity.shape)] = True
            print(f"{variant} node {k} ({node.kind}): {structure(pattern)}", flush=True)
            try:
                factor = stage_factor(n, list(sparsity.blocks), ldl=node.kind == "ldl")
            except NoStages as reason:
                print(f"    no stages ({reason}): minimum degree")
                rows = [
                    {int(j): 1 for j in np.nonzero(pattern[i] | pattern[:, i])[0]} | {i: 1}
                    for i in range(n)
                ]
                check_pivots(list(_symmetric_ordering(rows)), pattern, seed)
                continue
            print(
                f"    stages: {factor.stages.count} stages, {len(factor.stages.border)} border "
                f"rows, options {factor.options}, folded {factor.fold is not None}"
            )
            if node.kind == "ldl":
                check_stage_ldl(factor, pattern, seed)
            check_pivots([p for p, _ in factor_pivots(factor)], pattern, seed)
