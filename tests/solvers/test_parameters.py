"""Dictionaries for logging runs (e.g. with ``track_results``): ``get_parameters`` of the generated
solvers and ``SolveResult.as_dict``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from test_optimize import BACKENDS

import pytenscalc as tc

PLAIN = (dict, list, str, int, float, bool, type(None))


def _assert_plain(value: Any, path: str = "") -> None:
    """Only types that a database stores as they are: no tuples, arrays or objects."""
    assert isinstance(value, PLAIN), f"{path}: {type(value).__name__}"
    if isinstance(value, dict):
        for key, item in value.items():
            assert isinstance(key, str), f"{path}: key {key!r}"
            _assert_plain(item, f"{path}.{key}")
    elif isinstance(value, list):
        for k, item in enumerate(value):
            _assert_plain(item, f"{path}[{k}]")


@pytest.mark.parametrize("backend", BACKENDS)
def test_optimize_parameters_and_result(backend, tmp_path):
    A = tc.variable("A", 6, 3)
    x = tc.variable("x", 3)
    cost = tc.sum_squares(A @ x - 1)
    solver = tc.optimize(
        cost, [x], [x >= 0], parameters=[A], outputs={"x": x},
        options=tc.OptimizeOptions(verbose_level=0), backend=backend, classname="logged",
        folder=tmp_path if backend.startswith("c") else None,
    )()  # fmt: skip
    parameters = solver.get_parameters()
    _assert_plain(parameters)
    assert parameters["class"] == "pytenscalc.optimize"
    assert parameters["classname"] == "logged"
    assert parameters["backend"] == backend
    assert parameters["options"]["gradient_tolerance"] == 1e-4
    assert parameters["sizes"] == {"primal": 3, "equalities": 0, "inequalities": 3}
    assert parameters["variables"] == {"x": [3]}
    assert parameters["parameters"] == {"A": [6, 3]}
    assert parameters["outputs"] == ["x"]
    assert parameters["solve"] is None
    assert ("build" in parameters) == backend.startswith("c")
    if backend.startswith("c"):
        assert parameters["build"]["instructions"] > 0
        assert parameters["build"]["flags"]

    solver.set(A=np.random.default_rng(0).random((6, 3)), x=np.full(3, 0.1))
    result = solver.solve(mu0=0.5, max_iter=40, initial_regularization=(1e-8, 1e-9))
    parameters = solver.get_parameters()
    _assert_plain(parameters)
    assert parameters["solve"] == {
        "mu0": 0.5,
        "max_iter": 40,
        "initial_regularization": [1e-8, 1e-9],
        "loop": "c" if backend.startswith("c") else "jax" if backend == "jax" else "python",
    }
    # the defaults of solve are recorded by their values
    solver.solve()
    assert solver.get_parameters()["solve"] == {
        "mu0": 1.0,
        "max_iter": 200,
        "initial_regularization": 1e-9,
        "loop": "c" if backend.startswith("c") else "jax" if backend == "jax" else "python",
    }
    record = result.as_dict()
    _assert_plain(record)
    assert record["success"] and record["reason"] == "SUCCESS"
    assert record["unmet"] == []
    assert record["iterations"] == result.iterations


def test_result_unmet():
    record = tc.SolveResult(
        tc.ExitReason.MAX_ITERATIONS, 3, 0.1, 1e-6, gap=0.5, gap_tolerance=1e-5, unmet=("gap",)
    ).as_dict()
    assert record["reason"] == "MAX_ITERATIONS" and not record["success"]
    assert record["unmet"] == ["gap"] and record["equalities"] is None
    assert record["message"] == "maximum number of iterations reached; too large: gap 5.0e-01"


def test_equilibrium_and_minmax_parameters():
    u = tc.variable("u")
    d = tc.variable("d")
    a = tc.variable("a")
    game = tc.equilibrium(
        (u - a) ** 2 + u * d, d**2 - u * d, [u], [d], parameters=[a],
        options=tc.EquilibriumOptions(verbose_level=0),
    )()  # fmt: skip
    parameters = game.get_parameters()
    _assert_plain(parameters)
    assert parameters["class"] == "pytenscalc.equilibrium"
    assert parameters["variables1"] == {"u": []}
    assert parameters["latent_variables"] == {}
    saddle = tc.minmax(
        u**2 - d**2 + a * u * d, [u], [d], parameters=[a],
        options=tc.MinmaxOptions(verbose_level=0),
    )()  # fmt: skip
    parameters = saddle.get_parameters()
    _assert_plain(parameters)
    assert parameters["class"] == "pytenscalc.minmax"
    assert parameters["max_variables"] == {"d": []}
    assert parameters["options"]["regularization_tolerance_max"] == 1e-6


def test_parameters_record_the_problem():
    """Two problems with the same shapes and names differ in ``get_parameters()``: their
    expressions are recorded by structural hash."""
    x = tc.variable("x", 3)
    options = tc.OptimizeOptions(verbose_level=0)
    records = []
    for cost in (tc.sum_squares(x - 1), tc.sum_squares(x - 2)):
        solver = tc.optimize(cost, [x], [x >= 0], options=options, cache=False)()
        records.append(solver.get_parameters())
    for record in records:
        _assert_plain(record)
    expressions = [record["expressions"] for record in records]
    assert expressions[0]["objective"]["hash"] != expressions[1]["objective"]["hash"]
    assert expressions[0]["variables"] == expressions[1]["variables"]
    assert expressions[0]["variables"][0]["text"] == "x[3]"
    assert len(expressions[0]["constraints"]) == 1
    differing = {k for k in records[0] if records[0][k] != records[1][k]}
    assert differing == {"expressions"}


def test_the_parameters_hold_the_options_used():
    # the options that the solver chooses are recorded with their values, not as automatic
    x = tc.variable("x", 2)
    for cost, used in ((tc.sum_squares(x - 1), True), (tc.sum(x**4 - x**2), False)):
        solver = tc.optimize(
            cost,
            [x],
            [x >= 0],
            options=tc.OptimizeOptions(verbose_level=0),
        )()
        options = solver.get_parameters()["options"]
        assert options["affine_step"] is used
        assert options["check_inertia"] is not used
