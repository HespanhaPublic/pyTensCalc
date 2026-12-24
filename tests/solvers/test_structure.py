"""Warnings about the structure of a problem (:mod:`pytenscalc.solvers.structure`): one case per
check, the DC motor MPC-MHE (as an equilibrium and as a min-max), and problems without warnings.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pytest

import pytenscalc as tc
from pytenscalc.solvers.structure import (
    DecoupledWarning,
    Player,
    StructureWarning,
    check_structure,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))


def _check(objective, variables, constraints=()) -> list[tuple[type, str]]:
    """The warnings of a minimization, as (category, message)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_structure(
            {"variables": variables},
            {"constraints": list(constraints)},
            [Player(objective, ["variables"], ["constraints"])],
        )
    return [(w.category, str(w.message)) for w in caught]


def _only(found: list[tuple[type, str]], category: type) -> str:
    assert [c for c, _ in found] == [category], found
    return found[0][1]


def test_unused_entry():
    x = tc.variable("x", 3)
    message = _only(_check((x[0] - 1) ** 2 + x[1] ** 2, [x]), StructureWarning)
    assert message.startswith("x[2] appear(s) in neither the cost nor any constraint")


def test_entries_of_a_structured_matrix_are_named_in_the_matrix():
    """The free entries of a structured matrix are named by their entry of the matrix (the lower
    triangle of a symmetric one)."""
    s, S = tc.symmetric("S", 3)
    message = _only(_check(tc.sum(tc.diag(S) ** 2) + S[2, 0] ** 2, [s]), StructureWarning)
    assert message.startswith("S[1, 0], S[2, 1] appear(s) in neither the cost")


def test_removable_entry():
    """``y`` appears only in the equality that defines it."""
    x = tc.variable("x", 2)
    y = tc.variable("y")
    found = _check(tc.sum((x - 1) ** 2), [x, y], [y == 2 * x[0] + x[1]])
    message = _only(found, StructureWarning)
    assert "y only in the equality constraints[0]" in message
    assert "zero pivot" in message


def test_entry_made_useless_by_a_removable_one():
    """``a + b == 0`` defines one of them, and nothing determines the other."""
    x = tc.variable("x")
    a = tc.variable("a")
    b = tc.variable("b")
    found = _check((x - 1) ** 2, [x, a, b], [a + b == 0])
    messages = [m for c, m in found if c is StructureWarning]
    assert len(found) == 2 and len(messages) == 2, found
    assert any("only in the equality constraints[0]" in m for m in messages)
    assert any("does not determine its value" in m for m in messages)


def test_equality_without_variables():
    x = tc.variable("x", 2)
    p = tc.variable("p")
    message = _only(_check(tc.sum(x**2), [x], [x[0] >= 0, p == 1]), StructureWarning)
    assert message.startswith("the equality constraints[1] depend(s) on no variable")


def test_structurally_singular():
    """Two equalities on the same single variable: no perfect matching."""
    x = tc.variable("x")
    message = _only(_check(x**2, [x], [x == 1, 2 * x == 2]), StructureWarning)
    assert "singular for every value" in message
    assert "structural rank 2 of 3" in message
    assert "the equality constraints[" in message


def test_dependent_equalities():
    """Dependent at every value, with a perfect matching of the pattern."""
    x = tc.variable("x", 2)
    constraints = [x[0] + x[1] == 1, 2 * x[0] + 2 * x[1] == 2]
    message = _only(_check(tc.sum(x**2), [x], constraints), StructureWarning)
    assert message == (
        "the equality constraints[0], the equality constraints[1] are linearly dependent (at "
        "random values of the variables and parameters): the Newton matrix is singular"
    )


def test_matrix_inequality_entries_count():
    """The entries of a matrix inequality are used, and coupled with each other."""
    x = tc.variable("x", 2)
    matrix = tc.vstack([tc.hstack([x[0:1], x[1:2]]), tc.hstack([x[1:2], tc.ones(1)])])
    assert _check(tc.sum(x), [x], [tc.matrix_ge(matrix, tc.zeros(2, 2))]) == []


def test_decoupled_entry():
    """``x[2]`` has its own cost and bound, and nothing else."""
    x = tc.variable("x", 3)
    found = _check((x[0] - x[1]) ** 2 + x[2] ** 2 + x[0], [x], [x >= -1])
    message = _only(found, DecoupledWarning)
    assert message.startswith("decoupled variables: x[2]: ")


def test_separable_problem_has_no_warning():
    """Every entry decoupled: a separable problem, not a slip."""
    x = tc.variable("x", 4)
    a = tc.variable("a", 4)
    assert _check(tc.sum((x - a) ** 2), [x], [x >= 0]) == []


def test_least_squares_has_no_warning(tmp_path):
    """A well-posed problem builds without any warning of either kind."""
    A = tc.variable("A", 6, 3)
    b = tc.variable("b", 6)
    x = tc.variable("x", 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", StructureWarning)
        warnings.simplefilter("error", DecoupledWarning)
        tc.optimize(
            objective=tc.sum_squares(A @ x - b),
            variables=[x],
            constraints=[x >= 0, tc.sum(x) == 1],
            parameters=[A, b],
            folder=tmp_path,
        )


def test_optimize_warns_at_build(tmp_path):
    x = tc.variable("x", 2)
    y = tc.variable("y")
    with pytest.warns(StructureWarning, match=r"y only in the equality constraints\[0\]"):
        tc.optimize(
            objective=tc.sum((x - 1) ** 2), variables=[x, y], constraints=[y == x[0]],
            folder=tmp_path,
        )  # fmt: skip


@pytest.mark.parametrize("formulation", ["equilibrium", "minmax"])
def test_mpcmhe_dcmotor(formulation, tmp_path):
    """The DC motor's final velocity appears only in its own dynamics equality (removable); the
    last control and the last disturbance then appear only in their own terms (decoupled)."""
    import mpcmhe_dcmotor as example

    horizon, backward = 4, 5
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        example.build_solver(
            tmp_path, "python", horizon, backward, f"dcmotor_{formulation}",
            formulation=formulation,
        )  # fmt: skip
    found = [str(w.message) for w in caught if w.category in (StructureWarning, DecoupledWarning)]
    last = horizon + backward - 1
    group = "latent_constraints[0]" if formulation == "equilibrium" else "max_constraints[2]"
    assert len(found) == 2, found
    assert f"x1[1, {last}] only in the equality {group} at [1, {last}]" in found[0]
    assert found[1].startswith(f"decoupled variables: uFuture[0, {horizon - 1}], d[0, {last}]: ")


def test_no_rewrites(monkeypatch) -> None:
    """The checks read only sparsity patterns: they do not wait for the rewrites."""

    def fail(*arguments, **options):
        raise AssertionError("rewrites in check_structure")

    monkeypatch.setattr("pytenscalc.codegen.core.computation.rewrite", fail)
    x = tc.variable("x", 3)
    assert not _check(tc.sum_squares(x), [x], [tc.sum(x) == 1])
