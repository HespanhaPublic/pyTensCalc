"""The backend ``c-blocks`` (step 4 of the developer notes, "The backend c-blocks"): the scaling
test (the same loop nests at 10 times the sizes) and the structure of its code. Its values are
tested against the evaluator with those of ``c`` in ``test_codegen_c.py``, and its solvers with the
other backends in ``tests/solvers``."""

from __future__ import annotations

import re
import time
import warnings

import pytest
from test_block_instructions import _benchmark_at

import pytenscalc as tc
from pytenscalc.codegen import Computation
from pytenscalc.codegen.backends.c.c_blocks import generate_c_blocks


def _normalized(texts: list[str]) -> list[str]:
    """The texts with every number replaced by ``#`` and every operand read by ``x``, sorted.

    The order of the graph's nodes follows their structural hashes, which depend on the shapes:
    so do the order of the storages, the order of a product's factors and which operand of a sum
    is copied first, the others being accumulated; the loops, the targets and the operations
    must not change."""
    result = []
    for text in texts:
        text = re.sub(r"\d+", "#", text)
        text = re.sub(
            r"(=|\+=|-=)([^;]+);",
            lambda m: m.group(1) + re.sub(r"m\[[^]]*\]", "x", m.group(2)) + ";",
            text,
        )
        result.append(text.replace("m[k", "m[#+k"))
    return sorted(result)


@pytest.mark.parametrize("name", ["sls_box", "l2", "l1l2", "mpc_unicycle"])
def test_loop_nests_do_not_grow_with_the_sizes(name: str) -> None:
    """At 10 times the sizes, the same C loop nests outside the factorizations, up to their
    numbers (bounds, offsets, strides) and the order of their operands (:func:`_normalized`).
    The MPC's horizons are 200 and 2000 (from 50 on, its blocks no longer vary with the horizon)."""
    texts = []
    for size in (200, 2000):
        code = _benchmark_at(name, size)
        start = time.perf_counter()
        generated = generate_c_blocks(code, "scaling")
        seconds = time.perf_counter() - start
        texts.append(_normalized(generated.nest_texts))
        assert seconds < 30.0
    assert texts[0] == texts[1]


def test_reductions_accumulate_in_a_local_variable() -> None:
    """A sum over a coordinate that does not move the target is innermost, and accumulated in a
    local variable, which starts at 0 instead of a fill of the target with 0."""
    A = tc.variable("A", 30, 4)
    x = tc.variable("x", 30)
    code = Computation()
    code.declare_set(A)
    code.declare_set(x)
    code.declare_get(A.T @ x, "get")
    source = generate_c_blocks(code, "reduce").source
    assert re.search(r"\{ double a=0\.0;\n\s*for \(ptrdiff_t k\d=0; k\d<30;", source)
    assert not re.search(r"m\[150\+k\d\]=0", source)  # no fill


def test_sets_and_gets_are_one_copy_per_block() -> None:
    """A dense variable is set with one ``memcpy``, and a dense get is one ``memcpy``."""
    A = tc.variable("A", 50, 40)
    code = Computation()
    code.declare_set(A)
    code.declare_get(A, "get")
    source = generate_c_blocks(code, "copies").source
    assert source.count("memcpy(") == 2
    assert "m[1999]" not in source


def test_nodes_left_to_scalar_instructions_warn() -> None:
    """A node with no block rule (``largest_step`` where x misses part of a block of dx) gives a
    ``ScalarNodesWarning`` that names it; the factorizations, scalar by design, do not."""
    x = tc.variable("x", 4)
    y = tc.variable("y", 4)
    A = tc.variable("A", 4, 4)
    code = Computation()
    for variable in (x, y, A):
        code.declare_set(variable)
    code.declare_get(tc.largest_step(tc.diag(x), tc.diag(y) + A), "get")
    with pytest.warns(tc.ScalarNodesWarning, match=r"1 node\(s\).*largest_step where x misses"):
        generate_c_blocks(code, "fallback")

    code = Computation()
    code.declare_set(A)
    code.declare_set(x)
    code.declare_get(tc.solve(tc.ldl(A @ A.T + tc.eye(4)), x), "get")
    with warnings.catch_warnings():
        warnings.simplefilter("error", tc.ScalarNodesWarning)
        generate_c_blocks(code, "factorization")


@pytest.mark.parametrize("name", ["l2", "mpc_unicycle"])
def test_stage_programs_have_no_idle_statements(name: str) -> None:
    """The C of the factorizations on stages stores no entry back unchanged
    (``double v = m[k]; m[k] = v;``) and has no empty statement."""
    source = generate_c_blocks(_benchmark_at(name, 20), "stages").source
    assert "double r = 1.0/v;" in source  # a stage program is there
    assert not re.search(r"double (\w) = (m\[\d+\]); \2 = \1;", source)
    assert not re.search(r"(?m)^\s*;\s*$", source)
