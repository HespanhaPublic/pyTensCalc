"""Equal entries of the storages of a block program (:mod:`pytenscalc.codegen.core.equal_entries`).

Run from the repository root::

    uv run python -m pytest tests/codegen/test_equal_entries.py
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pytest
from test_block_instructions import MORE_EXPRESSIONS, _more_code, _values
from test_blocks import EXPRESSIONS, _benchmark, _code

import pytenscalc as tc
from pytenscalc.codegen.core.block_instructions import block_instructions, expand
from pytenscalc.codegen.core.computation import Computation
from pytenscalc.codegen.core.equal_entries import EqualEntries
from pytenscalc.codegen.core.interpreter import run_instructions
from pytenscalc.codegen.core.scalarization import _FACTORIZATION_KINDS, scalarize


def _classes(code: Computation) -> tuple[dict[tuple, list[float]], int]:
    """The values of the entries of each class (on random data), and the number of entries."""
    graph = code.graph()
    program = block_instructions(graph)
    storage_ids: list[np.ndarray] = []
    table, _ = expand(program, storage_ids=storage_ids)
    values = run_instructions(table, _values(graph))
    equal = EqualEntries(program)
    classes: dict[tuple, list[float]] = defaultdict(list)
    entries = 0
    for storage, ids in enumerate(storage_ids):
        for p in np.flatnonzero(ids >= 0).tolist():
            classes[equal.key(storage, p)].append(float(values[ids[p]]))
            entries += 1
    return classes, entries


def _check(code: Computation) -> int:
    """Every class holds equal values; returns the number of entries in shared classes."""
    classes, _ = _classes(code)
    shared = 0
    for key, found in classes.items():
        np.testing.assert_allclose(found, found[0], rtol=1e-12, atol=1e-12, err_msg=str(key))
        if len(found) > 1:
            shared += len(found)
    return shared


@pytest.mark.parametrize("k", range(len(EXPRESSIONS)))
def test_classes_hold_equal_values(k: int) -> None:
    _check(_code([EXPRESSIONS[k]]))


@pytest.mark.parametrize("k", range(len(MORE_EXPRESSIONS)))
def test_classes_hold_equal_values_more(k: int) -> None:
    _check(_more_code([MORE_EXPRESSIONS[k]]))


@pytest.mark.parametrize("name", ["sls_box", "l2", "l1l2", "mpc_unicycle"])
def test_benchmark_classes_hold_equal_values(name: str) -> None:
    _check(_benchmark(name))


def test_mpc_matrix_entries_as_few_as_scalarize() -> None:
    """On the MPC, the entries of the matrices to factor have about as many classes as
    scalarize has distinct instructions (constants, a scalar on a diagonal, values repeated at
    every stage); the rest are values equal at shifted stages of two storages (the same
    ``sin(x_k)`` in the terms of stages k - 1 and k), which the analysis does not find."""
    code = _benchmark("mpc_unicycle")
    graph = code.graph()
    program = block_instructions(graph)
    reference = scalarize(graph)
    equal = EqualEntries(program)
    checked = 0
    for k, node in enumerate(graph.nodes):
        if node.kind not in _FACTORIZATION_KINDS or k not in program.scalar_nodes:
            continue
        i = graph.operands[k][0]  # the matrix
        if i in program.scalar_nodes:
            continue
        keys = set()
        for block, view in zip(program.blocks.sparsities[i].blocks, program.views[i]):
            counts = block.counts
            grid = np.indices(counts[::-1]).reshape(len(counts), -1)[::-1] if counts else None
            if grid is None:
                positions = [view.offset]
            else:
                positions = (view.offset + np.asarray(view.strides) @ grid).tolist()
            keys.update(equal.key(view.storage, p) for p in positions)
        distinct = len(set(reference.sparsities[i].instructions.tolist()))
        assert len(keys) <= 1.5 * distinct, (node.kind, len(keys), distinct)
        checked += 1
    assert checked


def test_large_product() -> None:
    """The analysis reads the strides of a loop, not its executions: ``A' A`` of a 100000 by 2000
    matrix has 4e11 of them, more than the memory holds."""
    A = tc.variable("A", (100_000, 2000))
    x = tc.variable("x", 2000)
    code = Computation()
    code.declare_set(A, "set_A")
    code.declare_set(x, "set_x")
    code.declare_get(A.T @ A + tc.diag(x), "get")
    EqualEntries(block_instructions(code.graph()))
