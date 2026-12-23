"""Scalar instructions and sparsity (phase 2.0) against the reference evaluator."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from helpers import random_values
from test_codegen_python import EXPRESSIONS, VALUES, VARIABLES

import pytenscalc as tc
from pytenscalc.codegen import (
    Computation,
    InstructionTable,
    Scalarization,
    run_instructions,
    scalarize,
)
from pytenscalc.codegen.core.scalar_grouping import memory_slots, scalar_groups


def _scalarize(expressions: list[tc.Expression], variables=VARIABLES) -> Scalarization:
    code = Computation()
    for variable in variables:
        code.declare_set(variable)
    code.declare_get(expressions, "get")
    return scalarize(code)


def _values(result: Scalarization, expressions: list[tc.Expression], values) -> list[np.ndarray]:
    instruction_values = run_instructions(result.table, values)
    return [result.sparsity_of(e).value(instruction_values) for e in expressions]


@pytest.mark.parametrize("k", range(len(EXPRESSIONS)))
def test_matches_evaluate(k: int) -> None:
    expression = EXPRESSIONS[k]
    result = _scalarize([expression])
    (got,) = _values(result, [expression], VALUES)
    np.testing.assert_allclose(got, tc.evaluate(expression, VALUES), atol=1e-12)


def test_many_outputs_share_one_table() -> None:
    expressions = EXPRESSIONS
    together = _scalarize(expressions)
    separate = sum(len(_scalarize([e]).table) for e in expressions)
    assert len(together.table) < separate  # shared variables and subexpressions
    expected = tc.evaluate(expressions, VALUES)
    for got, value in zip(_values(together, expressions, VALUES), expected):
        np.testing.assert_allclose(got, value, atol=1e-12)


A = tc.variable("A", 4, 3)
x = tc.variable("x", 3)
y = tc.variable("y", 4)
s = tc.variable("s")
T = tc.variable("T", 2, 3, 4)
MORE_VARIABLES = [A, x, y, s, T]
MORE_VALUES = random_values(MORE_VARIABLES, seed=11)
SPARSE = tc.constant([[1.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 3.0, 0.0], [0.0, 0.0, 0.0]])

MORE_EXPRESSIONS = [
    tc.tprod(T, (1, -1, 2), A, (2, -1)),  # summation with an output label from each operand
    tc.tprod(T, (-1, -2, 1)),  # sum over two dimensions
    tc.tprod(x, (1,), y, (2,)),  # outer product
    tc.tprod(s, (), A, (1, 2)),  # scalar factor
    tc.tprod(tc.variable("M", 3, 3), (1, 1)),  # diagonal (repeated label)
    tc.tprod(tc.variable("M", 3, 3), (-1, -1)),  # trace
    SPARSE @ x,
    SPARSE.T @ y,
    tc.sum_squares(SPARSE * A),
    tc.transpose(T, (2, 0, 1)),
    T[1, :, ::2],
    T.reshape(6, 4).T,
    tc.concatenate([A, SPARSE], axis=1),
    tc.concatenate([SPARSE, A, A], axis=0),
    tc.vec2tensor(T, (2, 2), [[0, 0], [1, 1], [0, 1]], axis=1),
    A - SPARSE + 2 * A,
    tc.min(A, 1),
    tc.max(SPARSE, (0, 1)),
    tc.min(SPARSE, 0),
    tc.minimum(A, SPARSE),
    tc.maximum(A, SPARSE),
    tc.norminf(A),
    tc.norminf(SPARSE * A),
    tc.cos(SPARSE * A),  # cos(0) = 1: the zeros become nonzeros
    tc.square(SPARSE * A),  # stays sparse
    (SPARSE * A) / (1 + tc.square(A)),
    s / (1 + tc.square(A)),
    tc.largest_step(tc.square(x) + 1, x),
    tc.largest_step(tc.square(x) + 1, tc.constant([1.0, 0.0, 2.0])),  # no negative step
    tc.as_dense(SPARSE),
    tc.eye(3) @ x,
    tc.tensor_sum(A, 0),
]


@pytest.mark.parametrize("k", range(len(MORE_EXPRESSIONS)))
def test_more_expressions(k: int) -> None:
    expression = MORE_EXPRESSIONS[k]
    variables = MORE_VARIABLES + [tc.variable("M", 3, 3)]
    values = dict(MORE_VALUES, M=np.arange(9.0).reshape(3, 3) + 1)
    result = _scalarize([expression], variables)
    (got,) = _values(result, [expression], values)
    np.testing.assert_allclose(got, tc.evaluate(expression, values), atol=1e-12)


def test_sparsity_of_sparse_product() -> None:
    result = _scalarize([SPARSE @ x, SPARSE * A], [A, x])
    product = result.sparsity_of(SPARSE @ x)
    np.testing.assert_array_equal(product.indices, [0, 1, 2])  # last row is structurally zero
    times = result.sparsity_of(SPARSE * A)
    np.testing.assert_array_equal(times.subscripts().T, [[0, 0], [1, 2], [2, 1]])


def test_identical_instructions_are_merged() -> None:
    # x0*x1 and x1*x0 are one instruction; 2*x and x+x stay distinct (different types)
    result = _scalarize([tc.tprod(x, (1,), x, (2,))], [x])
    outer = result.sparsity_of(tc.tprod(x, (1,), x, (2,)))
    matrix = outer.instructions.reshape(3, 3)
    np.testing.assert_array_equal(matrix, matrix.T)
    assert result.table.counts() == {"set": 3, "sumprod": 6}


def test_normalize_sorts_commutative_operands() -> None:
    table = InstructionTable()
    a, b, c = (table.add("set", ("v", i)) for i in range(3))
    assert table.add("sum", (1, -1), (a, b)) == table.add("sum", (-1, 1), (b, a))
    assert table.add("sum", (1, -1), (a, b)) != table.add("sum", (-1, 1), (a, b))
    assert table.add("sumprod", (2, 2), (a, b, c, a)) == table.add("sumprod", (2, 2), (a, c, b, a))
    assert table.add("max", None, (c, a)) == table.add("max", None, (a, c))
    assert table.add("div", None, (a, b)) != table.add("div", None, (b, a))
    assert table.add("largest_step", None, (a, b, c, a)) == table.add(
        "largest_step", None, (c, a, a, b)
    )
    assert table.add("set", ("v", 0)) != a  # sets are never merged


def test_instructions_are_in_topological_order() -> None:
    result = _scalarize(EXPRESSIONS)
    for k, operands in enumerate(result.table.operands):
        assert all(operand < k for operand in operands)


S = tc.variable("S", 3, 3)
SPD = S @ S.T + 3 * tc.eye(3)
FACTOR_VARIABLES = [S, A, x, y]
FACTOR_VALUES = dict(MORE_VALUES, S=random_values([S], seed=2)["S"])
# arrow matrix: dense first row and column; eliminating them first fills everything
ARROW_SIZE = 8
ARROW_MASK = np.eye(ARROW_SIZE)
ARROW_MASK[0, :] = ARROW_MASK[:, 0] = 1
ARROW = tc.variable("W", ARROW_SIZE, ARROW_SIZE) * tc.constant(ARROW_MASK) + 20 * tc.eye(ARROW_SIZE)

# nonsymmetric, with a structurally zero diagonal: LU must pivot off the diagonal
ZERO_DIAGONAL = S * tc.constant([[0.0, 1.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

FACTOR_EXPRESSIONS = [
    tc.solve(tc.lu(ZERO_DIAGONAL), x),
    tc.det(tc.lu(ZERO_DIAGONAL)),
    tc.logdet(tc.lu(ZERO_DIAGONAL)),
    tc.det(tc.ldl(SPD)),
    tc.det(tc.lu(SPD)),
    tc.det(tc.lu(S + 4 * tc.eye(3))),
    tc.logdet(tc.ldl(SPD)),
    tc.logdet(tc.lu_sym(SPD)),
    tc.traceinv(tc.ldl(SPD)),
    tc.traceinv(tc.lu(S + 4 * tc.eye(3))),
    tc.inv(tc.lu(S + 4 * tc.eye(3))),
    tc.solve(tc.lu(S + 4 * tc.eye(3)), A[:3, :]),
    tc.solve(tc.ldl(SPD), tc.concatenate([x, x]).reshape(3, 2)),
    tc.solve(tc.ldl(SPD), tc.constant([0.0, 1.0, 0.0])),  # sparse right-hand side
    tc.solve(S + 4 * tc.eye(3), x),  # a matrix, not a factorization: LU
    tc.mrdivide(x, S + 4 * tc.eye(3)),
    tc.solve(tc.ldl(ARROW), tc.variable("w", ARROW_SIZE)),
    tc.logdet(tc.ldl(ARROW)),
    tc.gradient(tc.det(tc.lu(S + 4 * tc.eye(3))), S),
    tc.gradient(tc.traceinv(tc.ldl(SPD)), S),
    tc.solve(tc.lu(SPD), tc.gradient(SPD, S)),  # a right-hand side with 4 dimensions
]


def _factor_values() -> dict:
    rng = np.random.default_rng(7)
    return dict(FACTOR_VALUES, W=rng.normal(size=(ARROW_SIZE, ARROW_SIZE)), w=rng.normal(size=8))


@pytest.mark.parametrize("k", range(len(FACTOR_EXPRESSIONS)))
def test_factorizations(k: int) -> None:
    expression = FACTOR_EXPRESSIONS[k]
    variables = FACTOR_VARIABLES + [tc.variable("W", 8, 8), tc.variable("w", 8)]
    values = _factor_values()
    result = _scalarize([expression], variables)
    (got,) = _values(result, [expression], values)
    np.testing.assert_allclose(got, tc.evaluate(expression, values), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("kind", ["ldl", "lu"])
def test_factors_up_to_a_permutation(kind: str) -> None:
    values = _factor_values()
    matrices = [SPD, ARROW + ARROW.T] + ([ZERO_DIAGONAL] if kind == "lu" else [])
    for matrix in matrices:
        factor = getattr(tc, kind)(matrix)
        if kind == "ldl":
            parts = [tc.ldl_l(factor), tc.ldl_d(factor)]
        else:
            parts = [tc.lu_l(factor), tc.lu_u(factor), tc.lu_d(factor)]
        result = _scalarize(parts, [S, tc.variable("W", 8, 8)])
        got = _values(result, parts, values)
        a = tc.evaluate(matrix, values)
        lower = got[0]
        p = result.sparsity_of(factor).row_permutation
        np.testing.assert_allclose(np.tril(lower[p]), lower[p])  # P L is unit lower-triangular
        np.testing.assert_allclose(np.diag(lower[p]), 1.0)
        if kind == "ldl":
            np.testing.assert_allclose(lower @ np.diag(got[1]) @ lower.T, a, atol=1e-10)
        else:
            upper = got[1]
            q = result.sparsity_of(factor).column_permutation
            np.testing.assert_allclose(np.triu(upper[:, q]), upper[:, q])
            np.testing.assert_allclose(np.diag(upper[:, q]), got[2])
            np.testing.assert_allclose(lower @ upper, a, atol=1e-10)


def test_ordering_reduces_fill_in() -> None:
    w = tc.variable("W", ARROW_SIZE, ARROW_SIZE)
    for kind in ("ldl", "lu"):
        factor = getattr(tc, kind)(ARROW)
        result = _scalarize([tc.det(factor)], [w])
        packed = result.sparsity_of(factor)
        stored = 2 * ARROW_SIZE - 1 if kind == "ldl" else 3 * ARROW_SIZE - 2  # no fill-in
        assert packed.nnz == stored
        assert packed.row_permutation[-1] == 0  # the dense row and column come last
        assert packed.column_permutation[-1] == 0


def test_dot_instructions_are_normalized() -> None:
    table = InstructionTable()
    a, b, c, d, e = (table.add("set", ("v", i)) for i in range(5))
    assert table.add("plus_minus_dot", None, (a, b, c, d, e)) == table.add(
        "plus_minus_dot", None, (a, e, d, c, b)
    )
    assert table.add("plus_minus_dot", None, (a, b, c)) != table.add(
        "plus_minus_dot", None, (b, a, c)
    )
    assert table.add("minus_dot_div", None, (a, b, c)) == table.add(
        "minus_dot_div", None, (a, c, b)
    )
    assert table.add("plus_minus_dot_div", None, (a, b, c, d)) != table.add(
        "plus_minus_dot_div", None, (b, a, c, d)
    )


def test_chol_is_not_scalarized() -> None:
    with pytest.raises(NotImplementedError, match="chol"):
        _scalarize([tc.solve(tc.chol(SPD), x)], [S, x])


def test_add_sets_matches_add() -> None:
    one_by_one = InstructionTable()
    one_by_one.add("load", 1.0)
    expected = [one_by_one.add("set", ("x", i)) for i in range(5)]
    bulk = InstructionTable()
    bulk.add("load", 1.0)
    got = bulk.add_sets("x", 5)
    assert got.tolist() == expected
    assert (bulk.types, bulk.parameters, bulk.operands) == (
        one_by_one.types,
        one_by_one.parameters,
        one_by_one.operands,
    )
    assert bulk.index == one_by_one.index


def zero_pivot_case() -> tuple[tc.Expression, tc.Expression, dict, list[tc.Expression]]:
    """A nonsingular matrix whose first pivot, in the order fixed at generation, is 0, and the
    solutions of ``M z = b`` without and with perturbed pivots and 2 refinement steps."""
    M = tc.variable("M", 4, 4)
    b = tc.variable("b", 4)
    plain = tc.solve(tc.lu(M), b)
    guarded = tc.lu(M, pivot_threshold=1e-8)
    refined = tc.solve(guarded, b)
    for _ in range(2):
        refined = refined + tc.solve(guarded, b - M @ refined)
    factor = _scalarize([tc.lu(M)], [M, b]).sparsity_of(tc.lu(M))
    rng = np.random.default_rng(3)
    matrix = rng.normal(size=(4, 4))  # shape: (4, 4)
    matrix[factor.row_permutation[0], factor.column_permutation[0]] = 0.0
    values = {"M": matrix, "b": rng.normal(size=4)}
    return M, b, values, [plain, refined]


def test_lu_pivot_threshold_avoids_a_zero_pivot() -> None:
    M, b, values, expressions = zero_pivot_case()
    plain, refined = _values(_scalarize(expressions, [M, b]), expressions, values)
    assert np.all(np.isnan(plain) | np.isinf(plain))  # 0 pivot: no solution without the guard
    np.testing.assert_allclose(refined, np.linalg.solve(values["M"], values["b"]), rtol=1e-12)


def test_lu_pivot_threshold_keeps_large_pivots() -> None:
    """Pivots above the threshold are not changed: same instructions' values as without it."""
    M = tc.variable("M", 3, 3)
    b = tc.variable("b", 3)
    expressions = [tc.solve(tc.lu(M), b), tc.solve(tc.lu(M, pivot_threshold=1e-8), b)]
    values = {"M": np.eye(3) * 4 + np.ones((3, 3)), "b": np.arange(3.0)}
    plain, guarded = _values(_scalarize(expressions, [M, b]), expressions, values)
    np.testing.assert_array_equal(plain, guarded)


def test_lu_pivot_threshold_is_checked() -> None:
    with pytest.raises(ValueError):
        tc.lu(tc.variable("M", 2, 2), pivot_threshold=-1.0)


def _patterns_agree(expressions: list[tc.Expression], variables: list) -> None:
    """Pattern mode gives every node the pattern (and the orderings) of the full scalarization."""
    from pytenscalc.codegen.core.factorizations import FactorSparsity

    code = Computation()
    for variable in variables:
        code.declare_set(variable)
    code.declare_get(expressions, "get")
    full = scalarize(code)
    patterns = scalarize(code, patterns_only=True)
    assert patterns.patterns_only and "opaque" in patterns.table.types
    for node, a, b in zip(full.graph.nodes, full.sparsities, patterns.sparsities):
        np.testing.assert_array_equal(a.indices, b.indices, err_msg=node.kind)
        assert isinstance(a, FactorSparsity) == isinstance(b, FactorSparsity)
        if isinstance(a, FactorSparsity):
            np.testing.assert_array_equal(a.row_permutation, b.row_permutation)
            np.testing.assert_array_equal(a.column_permutation, b.column_permutation)


@pytest.mark.parametrize("k", range(len(FACTOR_EXPRESSIONS)))
def test_patterns_only_factorizations(k: int) -> None:
    _patterns_agree(
        [FACTOR_EXPRESSIONS[k]], [*FACTOR_VARIABLES, tc.variable("W", 8, 8), tc.variable("w", 8)]
    )


def test_patterns_only_expressions() -> None:
    _patterns_agree(EXPRESSIONS, VARIABLES)
    _patterns_agree(MORE_EXPRESSIONS, [*MORE_VARIABLES, tc.variable("M", 3, 3)])


def test_patterns_only_larger_ldl() -> None:
    """A sparse matrix with fill-in: the elimination tree gives the unrolled factorization's
    pattern."""
    n = 30
    rng = np.random.default_rng(4)
    mask = (rng.random((n, n)) < 0.1).astype(float)
    mask = np.maximum(mask, mask.T)
    W = tc.variable("W", n, n)
    matrix = W * tc.constant(mask) + 50 * tc.eye(n)
    w = tc.variable("w", n)
    _patterns_agree(
        [tc.solve(tc.ldl(matrix), w), tc.solve(tc.lu(matrix), w), tc.ldl_l(tc.ldl(matrix))],
        [W, w],
    )


def test_ldl_with_a_given_ordering() -> None:
    """LDL unrolled in the order of its pattern's factorization (as ``c-blocks`` does with the
    blocks' fallback) gives the same instructions as LDL ordering the matrix itself."""
    from pytenscalc.codegen.core import factorizations
    from pytenscalc.codegen.core.scalarization import InstructionTable, _sparsity

    n = 30
    rng = np.random.default_rng(4)
    mask = rng.random((n, n)) < 0.1
    mask = mask | mask.T | np.eye(n, dtype=bool)
    indices = np.flatnonzero(mask)

    def matrix(table: InstructionTable):
        return _sparsity((n, n), indices, table.add_sets("A", len(indices)))

    pattern_table = InstructionTable()
    pattern = factorizations.factorize_pattern("ldl", matrix(pattern_table), pattern_table)
    ordering = (pattern.row_permutation, pattern.column_permutation)
    tables = [InstructionTable(), InstructionTable()]
    own = factorizations.factorize("ldl", matrix(tables[0]), tables[0])
    given = factorizations.factorize("ldl", matrix(tables[1]), tables[1], ordering=ordering)
    np.testing.assert_array_equal(own.indices, given.indices)
    np.testing.assert_array_equal(own.instructions, given.instructions)
    np.testing.assert_array_equal(own.row_permutation, given.row_permutation)
    assert tables[0].types == tables[1].types
    assert tables[0].operands == tables[1].operands
    with pytest.raises(ValueError):
        factorizations.factorize("lu", matrix(tables[1]), tables[1], ordering=ordering)


def test_run_needed_matches_run_instructions() -> None:
    """``run_needed`` gives the values of ``run_instructions`` for the instructions it runs."""
    from pytenscalc.codegen.core.interpreter import run_instructions, run_needed

    expressions = EXPRESSIONS[:5]
    result = _scalarize(expressions)
    full = run_instructions(result.table, VALUES)
    needed = result.sparsity_of(expressions[0]).instructions
    subset = run_needed(result.table, needed, VALUES)
    assert set(needed.tolist()) <= set(subset)
    for k, value in subset.items():
        assert value == full[k] or (np.isnan(value) and np.isnan(full[k]))


def test_lu_pivots_from_typical_inputs() -> None:
    """With typical inputs, the LU's pivot order comes from the matrix's value there: a diagonal
    entry tiny at the instance is not a pivot, as it is with random values."""
    a = tc.variable("a", 3, 3)
    code = Computation()
    code.declare_set(a)
    code.declare_get(tc.lu(a), "factor")
    random = scalarize(code)
    tiny = np.eye(3) + np.ones((3, 3))  # shape: (3, 3)
    tiny[0, 0] = 1e-9
    typical = scalarize(code, typical_inputs={"a": tiny})
    factors = [r.sparsity_of(code.gets[0].expressions[0]) for r in (random, typical)]
    # rows of the pivots, in the order of the columns
    assert factors[0].row_permutation[0] == factors[0].column_permutation[0]
    first_column = factors[1].column_permutation[0]
    assert factors[1].row_permutation[0] != first_column or first_column != 0
    # a variable without a value: random values
    fallback = scalarize(code, typical_inputs={"b": tiny})
    np.testing.assert_array_equal(
        fallback.sparsity_of(code.gets[0].expressions[0]).row_permutation,
        factors[0].row_permutation,
    )


def _separate_gets(expressions: list[tc.Expression], variables: list[tc.Expression]) -> Computation:
    """A computation with one get per expression (so that groups read each other's values)."""
    code = Computation()
    for variable in variables:
        code.declare_set(variable)
    for k, expression in enumerate(expressions):
        code.declare_get(expression, f"get{k}")
    return code


def _slot_computations() -> dict[str, Callable[[], Computation]]:
    from test_blocks import _benchmark
    from test_codegen_python import accumulator, lazy_computation

    factor_variables = [*FACTOR_VARIABLES, tc.variable("W", 8, 8), tc.variable("w", 8)]
    return {
        "basic": lambda: _separate_gets(EXPRESSIONS, VARIABLES),
        "more": lambda: _separate_gets(MORE_EXPRESSIONS, [*MORE_VARIABLES, tc.variable("M", 3, 3)]),
        "factor": lambda: _separate_gets(FACTOR_EXPRESSIONS, factor_variables),
        "lazy": lazy_computation,
        "accumulator": accumulator,
        "l1l2": lambda: _benchmark("l1l2"),
    }


SLOT_COMPUTATIONS = _slot_computations()


MEMORY_REUSE = {"none": (False, False), "within": (True, False), "across": (True, True)}


@pytest.mark.parametrize("reuse", list(MEMORY_REUSE))
@pytest.mark.parametrize("name", list(SLOT_COMPUTATIONS))
def test_memory_slots_keep_live_values(name: str, reuse: str) -> None:
    """The invariants of ``memory_slots``: a slot for each ``set`` instruction and each
    instruction of a group, and none for the others; the ``set`` instructions first, in order,
    each variable's entries in contiguous slots; a value read by another group or output by a
    get or a copy in a slot of its own; the local values of the groups sharing slots; no
    instruction in the slot of one of its operands; and, running the groups in order, every
    operand and every output still in its slot when read (no slot overwritten while its value
    is live; since the other values have slots of their own, this holds in any order)."""
    code = SLOT_COMPUTATIONS[name]()
    groups = scalar_groups(code)
    slot, slot_count = memory_slots(groups, *MEMORY_REUSE[reuse])
    table = groups.scalarization.table
    count = len(table)
    sets = [k for k in range(count) if table.types[k] == "set"]
    in_group = np.zeros(count, dtype=bool)
    for instructions in groups.groups:
        in_group[instructions] = True
    computed = in_group.copy()
    computed[sets] = True
    assert np.all((slot >= 0) == computed)
    assert slot.max() < slot_count
    np.testing.assert_array_equal(slot[sets], np.arange(len(sets)))
    for name_, ids in groups.set_instructions.items():
        used = slot[ids[ids >= 0]]  # a variable may have no entry used
        if len(used):
            np.testing.assert_array_equal(used, used[0] + np.arange(len(used)), err_msg=name_)

    holders: dict[int, set[int]] = {}
    for k in np.flatnonzero(computed):
        holders.setdefault(int(slot[k]), set()).add(int(k))

    outputs = {
        int(k)
        for expressions in [d.expressions for d in code.gets] + [d.sources for d in code.copies]
        for expression in expressions
        for k in groups.sparsity(expression).instructions
    }
    group_of = np.full(count, -1, dtype=np.int64)
    for g, instructions in enumerate(groups.groups):
        group_of[instructions] = g
    shared = set(outputs) | set(sets)
    for g, instructions in enumerate(groups.groups):
        for k in instructions:
            shared.update(j for j in table.operands[k] if group_of[j] != g)
    for k in shared:
        assert holders[int(slot[k])] == {k}, "a shared value whose slot is reused"

    held = {int(slot[k]): k for k in sets}  # the value each slot holds
    for instructions in groups.groups:
        for k in instructions:
            for j in table.operands[k]:
                assert held[int(slot[j])] == j, "an operand overwritten before it is read"
            assert slot[k] not in {slot[j] for j in table.operands[k]}
            held[int(slot[k])] = k
    for k in outputs:
        assert held[int(slot[k])] == k, "an output overwritten"
    if reuse == "none":
        assert slot_count == computed.sum()  # a slot per value
        return
    if name in ("basic", "factor", "l1l2"):
        assert slot_count < computed.sum()  # slots are reused
    # the local slots shared across groups, or not
    local = computed.copy()
    local[list(shared)] = False
    users: dict[int, set[int]] = {}
    for k in np.flatnonzero(local):
        users.setdefault(int(slot[k]), set()).add(int(group_of[k]))
    across = any(len(g) > 1 for g in users.values())
    if reuse == "within":
        assert not across, "a local slot shared across groups"
    elif name == "l1l2":
        assert across, "no local slot shared across groups"


def test_sharing_local_memory_saves_slots() -> None:
    """Fewer slots with each level of reuse, on ``l1l2``."""
    groups = scalar_groups(SLOT_COMPUTATIONS["l1l2"]())
    counts = [memory_slots(groups, *MEMORY_REUSE[reuse])[1] for reuse in MEMORY_REUSE]
    assert counts[0] > counts[1] > counts[2]
