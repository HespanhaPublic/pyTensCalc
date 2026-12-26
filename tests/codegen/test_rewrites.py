"""The e-graph of a computation (:mod:`pytenscalc.codegen.core.egraph`) and its rules
(:mod:`pytenscalc.codegen.core.rewrites`): classes, congruence and extraction; slices sunk below
entry-by-entry functions (which nodes are rewritten, the values, and the graph every backend
generates code from)."""

from __future__ import annotations

import numpy as np
import pytest

import pytenscalc as tc
from pytenscalc.codegen.core.computation import Computation
from pytenscalc.codegen.core.egraph import EGraph
from pytenscalc.codegen.core.rewrites import (
    DEFAULT_ROUNDS,
    DEFAULT_RULES,
    MAX_EXPRESSION_NODES,
    RULES,
    operation_count,
    rewrite,
)

x = tc.variable("x", 3, 8)
X0 = np.random.default_rng(0).standard_normal((3, 8))


def _evaluations(expressions: list[tc.Expression]) -> dict[str, int]:
    """Entries computed by each function in the graph of a computation."""
    code = Computation()
    code.declare_set(x)
    code.declare_get(expressions, "get_all")
    counts: dict[str, int] = {}
    for node in code.graph().nodes:
        if node.kind == "componentwise":
            counts[node.parameters[0]] = counts.get(node.parameters[0], 0) + node.size
    return counts


@pytest.mark.parametrize(
    "expressions, rewritten, evaluations",
    [
        # shifted slices of one row (the unicycle's dynamics): one sin over the row
        ([tc.sin(x[2, 1:]) * tc.sin(x[2, :-1])], 2, {"sin": 8}),
        # slices apart along the row: nothing shared, left alone
        ([tc.sin(x[0, :3]) + tc.sin(x[0, 5:])], 0, {"sin": 6}),
        # different functions or parameters are not merged
        ([tc.sin(x[2, 1:]) * tc.cos(x[2, :-1])], 0, {"sin": 7, "cos": 7}),
        # f(x) itself is computed: the slice reads it
        ([tc.exp(x), tc.exp(x[1:, 2:5])], 1, {"exp": 24}),
        # overlapping blocks that differ along two axes: left alone
        ([tc.sin(x[:2, :5]) + tc.sin(x[1:, 3:])], 0, {"sin": 20}),
        # overlapping blocks along the first axis, the same columns
        ([tc.sin(x[:2, 1:4]) * tc.sin(x[1:, 1:4])], 2, {"sin": 9}),
    ],
)
def test_rewrite(expressions, rewritten, evaluations) -> None:
    result, count = rewrite(expressions)
    assert count == rewritten
    values = tc.evaluate(expressions, {"x": X0})
    for expected, got in zip(values, tc.evaluate(result, {"x": X0})):
        np.testing.assert_allclose(got, expected, rtol=0, atol=0)
    assert _evaluations(expressions) == evaluations


def test_rewrite_below_other_nodes_and_gradients() -> None:
    """The slices are found inside larger expressions and their derivatives (the second
    derivatives of the unicycle-like cost read sin and cos of both slices)."""
    f = tc.sum(tc.sin(x[2, 1:]) * tc.cos(x[2, :-1]) + tc.cos(x[2, 1:]) * tc.sin(x[2, :-1]))
    expressions = [f, tc.gradient(f, x), tc.hessian(f, x)]
    result, count = rewrite(expressions)
    assert count > 0
    for expected, got in zip(tc.evaluate(expressions, {"x": X0}), tc.evaluate(result, {"x": X0})):
        np.testing.assert_allclose(got, expected, rtol=1e-14, atol=1e-14)
    assert _evaluations(expressions) == {"sin": 8, "cos": 8}


def test_gather_with_repeated_entries() -> None:
    """sin of a symmetric matrix built from its free entries: once per free entry."""
    free, S = tc.symmetric("S", 4)
    code = Computation()
    code.declare_set(free)
    code.declare_get([tc.sin(S)], "get_all")
    sizes = [n.size for n in code.graph().nodes if n.kind == "componentwise"]
    assert sizes == [10]
    values = {"S": np.arange(1.0, 11.0)}
    result, count = rewrite([tc.sin(S)])
    assert count == 1
    np.testing.assert_array_equal(tc.evaluate(result[0], values), tc.evaluate(tc.sin(S), values))


def test_switched_off() -> None:
    code = Computation()
    code.rewrite_rules = ()
    code.declare_set(x)
    code.declare_get([tc.sin(x[2, 1:]) * tc.sin(x[2, :-1])], "get_all")
    sizes = [n.size for n in code.graph().nodes if n.kind == "componentwise"]
    assert sizes == [7, 7]


def test_egraph_shares_nodes() -> None:
    """An expression added twice, or as an operand of another, is one class."""
    graph = EGraph()
    s = tc.sin(x)
    first = graph.add_expression(s)
    assert graph.add_expression(tc.sin(x)) == first
    graph.add_expression(s + tc.cos(x))
    assert len(graph.classes) == 4  # x, sin(x), cos(x) and the sum
    assert graph.representative(first).same_as(s)


def test_egraph_congruence() -> None:
    """After a union of x and y, f(x) and f(y) are one class (congruence closure)."""
    y = tc.variable("y", 3, 8)
    graph = EGraph()
    fx, fy = graph.add_expression(tc.exp(x)), graph.add_expression(tc.exp(y))
    assert graph.find(fx) != graph.find(fy)
    graph.union(graph.add_expression(x), graph.add_expression(y))
    graph.rebuild()
    assert graph.find(fx) == graph.find(fy)
    assert len(graph.classes[graph.find(fx)]) == 1  # one node: exp of the merged class


def test_egraph_extraction_refuses_cycles() -> None:
    """A node that would be an operand of itself is never chosen, however cheap."""
    graph = EGraph()
    root = graph.add_expression(x)
    s = tc.sin(x)
    graph.union(root, graph.add_expression(s))
    graph.rebuild()

    def cost(node) -> float:
        return 0.0 if node.prototype.kind == "componentwise" else 10.0

    result, chosen = graph.extract([root], cost, [[graph.node_of(s)]])
    assert result[0] is x and chosen == []


def test_extraction_counts_shared_nodes_once() -> None:
    """exp(x)[s] is chosen for exp(x[s]) only because exp(x) is computed anyway."""
    graph = EGraph()
    alone = graph.add_expression(tc.exp(x[1:, 2:5]))
    whole = tc.exp(x)
    graph.union(alone, graph.add_expression(whole[1:, 2:5]))
    graph.rebuild()
    change = [[graph.node_of(whole[1:, 2:5])]]
    result, chosen = graph.extract([alone], operation_count, change)
    assert chosen == [] and result[0].kind == "componentwise"  # 6 entries, not 24
    roots = [alone, graph.add_expression(whole)]
    result, chosen = graph.extract(roots, operation_count, change)
    assert len(chosen) == 1 and result[0].kind == "subsref"


A = tc.variable("A", 3, 3)
B = tc.variable("B", 3, 3)
v = tc.variable("v", 3)
w = tc.variable("w", 3)
VALUES = {
    "x": X0,
    "A": np.random.default_rng(1).standard_normal((3, 3)),
    "B": np.random.default_rng(2).standard_normal((3, 3)),
    "v": np.random.default_rng(3).standard_normal(3),
    "w": np.random.default_rng(4).standard_normal(3),
}


@pytest.mark.parametrize(
    "rule, expressions",
    [
        ("compose_slices", [x[1:, 2:][1:, ::2]]),
        ("slice_of_concatenation", [tc.concatenate([x, tc.sin(x)], axis=0)[4:, 1:3]]),
        ("slice_of_sum", [(x + tc.sin(x))[1:, 2:5]]),
        ("merge_products", [A @ (B @ v)]),
        ("split_products", [tc.tprod(A, (1, -1), B, (-1, -2), v, -2)]),
        ("distribute_products", [A @ (v + w)]),
        ("factor_sums", [A @ v + A @ w, A @ v - B @ v]),
        ("factor_sums", [v * v + v * w, v[0] * v[0] + v[0] * w[0] - v[0] * w[1]]),  # squares
        ("as_products", [tc.diag(v) @ w, A.T @ v]),
    ],
)
def test_rule_alternatives_have_equal_values(rule, expressions) -> None:
    """Every alternative a rule adds has the value of its class, and the rule finds one."""
    graph = EGraph()
    classes = [graph.add_expression(e) for e in expressions]
    changes = RULES[rule](graph)
    graph.rebuild()
    assert changes
    for change in changes:
        for node in change:
            original = graph.representative(graph.class_of(node))
            np.testing.assert_allclose(
                tc.evaluate(node.prototype, VALUES), tc.evaluate(original, VALUES), atol=1e-12
            )
    # with every rule and two rounds, the extracted expressions keep their values
    result, _ = rewrite(expressions, tuple(RULES), rounds=2)
    for expected, got in zip(expressions, result):
        np.testing.assert_allclose(
            tc.evaluate(got, VALUES), tc.evaluate(expected, VALUES), atol=1e-12
        )
    assert classes


@pytest.mark.parametrize("seed", range(20))
def test_random_polynomials_keep_their_values(seed) -> None:
    """The default rules keep the values of sums of products with repeated factors, of their
    gradients and of their Hessians, whatever form is extracted."""
    rng = np.random.default_rng(seed)
    factors = [v[0], v[1], w[0]]
    total = tc.sum(v * v * w + v * w)
    for _ in range(6):
        term = factors[rng.integers(3)]
        for _ in range(rng.integers(0, 3)):
            term = term * factors[rng.integers(3)]
        total = total + float(rng.choice([-1, 1, 2])) * term
    expressions = [total, tc.gradient(total, v), tc.hessian(total, v)]
    result, _ = rewrite(expressions, DEFAULT_RULES, rounds=DEFAULT_ROUNDS)
    for expected, got in zip(expressions, result):
        np.testing.assert_allclose(
            tc.evaluate(got, VALUES), tc.evaluate(expected, VALUES), atol=1e-12
        )


def test_split_and_merge_reassociate() -> None:
    """With both rules and two rounds, (A @ B) @ v becomes A @ (B @ v), which is cheaper."""
    product = (A @ B) @ v
    result, count = rewrite([product], ("merge_products", "split_products"), rounds=2)
    np.testing.assert_allclose(
        tc.evaluate(result[0], VALUES), tc.evaluate(product, VALUES), atol=1e-12
    )
    assert count > 0
    inner = [op for op in result[0].operands if op.kind == "tprod"]
    assert inner and inner[0].shape == (3,)  # B @ v, a vector, not A @ B


def test_report_of_rounds() -> None:
    """The report says which round found the extracted graph, why the rounds stopped and what
    the extraction saved."""
    product = (A @ B) @ v
    rules = ("merge_products", "split_products")
    report: dict = {}
    rewrite([product], rules, rounds=50, report=report)
    assert report["stopped"] == "saturated" and report["saturated"]
    assert report["rounds"] == len(report["by_round"]) < 50
    assert report["by_round"][-1]["nodes"] == 0
    # merged, then split the other way, in round 1: the rules of a round see what those before
    # them added
    assert report["best_round"] == 1
    assert sum(row["chosen"] for row in report["by_round"]) == sum(
        counts["chosen"] for counts in report["by_rule"].values()
    )
    assert report["cost"] < report["original_cost"]
    assert report["extraction"]["cost"] == report["cost"]
    short: dict = {}
    rewrite([product], rules, rounds=1, report=short)
    assert short["stopped"] == "rounds" and not short["saturated"]
    assert short["best_round"] == 1 and short["cost"] == report["cost"]
    limited: dict = {}
    rewrite([product], rules, rounds=50, max_nodes=1, report=limited)
    assert limited["stopped"] == "max_nodes" and limited["rounds"] == 1


@pytest.mark.parametrize(
    "objective, products",
    [("estimated_operations", 2), ("estimated_memory", 1), ("estimated_code_size", 1)],
)
def test_objectives_choose_different_forms(objective: str, products: int) -> None:
    """``A @ B @ v`` (10 by 10 matrices): by operations, two products ``A @ (B @ v)`` (200
    multiplications against 2000 for one product of three factors); by memory or code, the one
    product of three factors, with no intermediate vector. The values are the same."""
    M = tc.variable("M", 10, 10)
    N = tc.variable("N", 10, 10)
    w = tc.variable("w", 10)
    product = (M @ N) @ w
    report: dict = {}
    result, _ = rewrite(
        [product],
        ("merge_products", "split_products"),
        rounds=3,
        report=report,
        objective=objective,
    )
    assert report["objective"] == objective
    tprods = []
    stack = [result[0]]
    while stack:
        e = stack.pop()
        if e.kind == "tprod":
            tprods.append(e)
        stack.extend(e.operands)
    assert len(tprods) == products
    rng = np.random.default_rng(0)
    values = {
        name: rng.standard_normal(s) for name, s in (("M", (10, 10)), ("N", (10, 10)), ("w", 10))
    }
    np.testing.assert_allclose(
        tc.evaluate(result[0], values), tc.evaluate(product, values), rtol=1e-12
    )


def test_unknown_objective() -> None:
    with pytest.raises(ValueError, match="unknown rewrite objective"):
        rewrite([tc.sin(x)], objective="speed")
    with pytest.raises(ValueError, match="unknown rewrite_objective"):
        tc.OptimizeOptions(rewrite_objective="speed")


def test_unknown_rule() -> None:
    with pytest.raises(ValueError, match="unknown rewrite rules"):
        rewrite([tc.sin(x)], ("no_such_rule",))
    with pytest.raises(ValueError, match="unknown rewrite rules"):
        tc.OptimizeOptions(rewrite_rules=("no_such_rule",))


def test_large_expressions_are_left_as_they_are() -> None:
    """Formulas written term by term, whose extraction would take minutes."""
    v = tc.variable("v", 50)
    for terms in (3, 600):
        value = tc.zeros(())
        for k in range(terms):
            value = value + v[k % 50] * v[(7 * k + 1) % 50] * float(k + 1)
        report: dict = {}
        roots, changed = rewrite([value], report=report)
        too_large = report["expression_nodes"] > MAX_EXPRESSION_NODES
        assert too_large == (terms == 600)
        assert (report["stopped"] == "too_large") == too_large
        if too_large:
            assert changed == 0 and roots[0].same_as(value)
