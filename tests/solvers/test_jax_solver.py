"""The solver loop in JAX (``loop="jax"``, the default on ``backend="jax"``) against the Python
loop on the same generated class, and batches of problems (``solve_batch``). Skipped without
JAX."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("jax")

from test_minmax import CASES, a, d, u, x

import pytenscalc as tc

N, n = 20, 6
RNG = np.random.default_rng(3)
A0 = RNG.random((N, n))
b0 = RNG.random(N)
A = tc.variable("A", N, n)
b = tc.variable("b", N)
y = tc.variable("y", n)


def _both_loops(solver: object, values: dict[str, np.ndarray], **kwargs) -> tuple:
    """Exit reason, iterations and outputs of the Python loop and of the JAX loop, from the same
    values."""
    results = []
    for loop in ("python", "jax"):
        solver.set(**values)
        result = solver.solve(loop=loop, **kwargs)
        outputs = {k: np.asarray(v) for k, v in solver.get_outputs().items()}
        results.append((int(result.reason), result.iterations, outputs))
    return results


def _check_same(results: list, atol: float = 1e-6, slack: int = 0) -> None:
    """Same exit reason and iterations (within ``slack``), and outputs within ``atol``."""
    (reason_python, iterations_python, outputs_python), (reason, iterations, outputs) = results
    assert reason == reason_python
    assert abs(iterations - iterations_python) <= slack
    for name, value in outputs_python.items():
        np.testing.assert_allclose(outputs[name], value, atol=atol, err_msg=name)


OPTIMIZE_CASES = {
    "inequalities": {"objective": tc.sum_squares(A @ y - b), "constraints": [y >= 0]},
    "equalities": {
        "objective": tc.sum_squares(A @ y - b),
        "constraints": [tc.sum(y) == 1, y >= 0, y <= 0.5],
    },
    "unconstrained": {
        "objective": tc.sum_squares(A @ y - b) + tc.sum_squares(y),
        "constraints": [],
    },
    # negative curvature at the start: the multiples of the identity grow
    "nonconvex": {
        "objective": tc.sum(tc.square(y * y - 1)) + 0.01 * tc.sum_squares(A @ y - b),
        "constraints": [y <= 2],
    },
    "nonconvex inertia": {
        "objective": tc.sum(tc.square(y * y - 1)) + 0.01 * tc.sum_squares(A @ y - b),
        "constraints": [y <= 2, tc.sum(y) == 1],
        "options": tc.OptimizeOptions(verbose_level=0, regularization="inertia"),
    },
    "inertia_refinement": {
        "objective": tc.sum_squares(A @ y - b),
        "constraints": [tc.sum(y) == 1, y >= 0, y <= 0.5],
        "options": tc.OptimizeOptions(verbose_level=0, regularization="inertia_refinement"),
    },
    "nonconvex separate": {
        "objective": tc.sum(tc.square(y * y - 1)) + 0.01 * tc.sum_squares(A @ y - b),
        "constraints": [y <= 2, tc.sum(y) == 1],
        "options": tc.OptimizeOptions(verbose_level=0, regularization="inertia_refinement"),
    },
    "unconstrained separate": {
        "objective": tc.sum(tc.square(y * y - 1)) + 0.01 * tc.sum_squares(A @ y - b),
        "constraints": [],
        "options": tc.OptimizeOptions(
            verbose_level=0, regularization="inertia_refinement", refinement_steps=0
        ),
    },
    # redundant equalities, and no refinement needed to stay regular
    "redundant separate": {
        "objective": tc.sum_squares(y),
        "constraints": [tc.sum(y) == 1, 2 * tc.sum(y) == 2, y >= 0],
        "options": tc.OptimizeOptions(verbose_level=0, regularization="inertia_refinement"),
    },
    "max iterations": {
        "objective": tc.sum_squares(A @ y - b),
        "constraints": [y >= 0],
        "max_iter": 3,
    },
    "violated start": {"objective": tc.sum_squares(A @ y - b), "constraints": [y >= 1]},
}


@pytest.mark.parametrize("case", OPTIMIZE_CASES)
def test_optimize_loops_agree(case: str) -> None:
    arguments = dict(OPTIMIZE_CASES[case])
    max_iter = arguments.pop("max_iter", 200)
    arguments.setdefault("options", tc.OptimizeOptions(verbose_level=0))
    solver = tc.optimize(
        variables=[y], parameters=[A, b], outputs={"y": y}, backend="jax",
        classname=f"loops_{case.replace(' ', '_')}", **arguments,
    )()  # fmt: skip
    values = {"A": A0, "b": b0, "y": np.full(n, 0.1)}
    results = _both_loops(solver, values, max_iter=max_iter)
    _check_same(results)
    if case == "max iterations":
        assert results[1][0] == tc.ExitReason.MAX_ITERATIONS
    if case == "violated start":
        assert results[1][:2] == (1, 0)


@pytest.mark.parametrize("regularization", ["inertia", "inertia_refinement"])
@pytest.mark.parametrize("case", list(CASES))
def test_minmax_loops_agree(case: str, regularization: str) -> None:
    objective, min_constraints, max_constraints, with_x, _, _ = CASES[case]
    solver = tc.minmax(
        objective, [u], [d, x] if with_x else [d], min_constraints, max_constraints,
        parameters=[a], outputs={"u": u, "d": d},
        options=tc.MinmaxOptions(
            verbose_level=0, scale_inequalities=False,
            regularization=regularization,
        ),
        backend="jax", classname=f"loops_minmax_{regularization}_{case.replace('.', '_')}",
    )()  # fmt: skip
    values = {"a": 3.0, "u": 0.1, "d": 0.1, **({"x": 0.1} if with_x else {})}
    _check_same(_both_loops(solver, values, mu0=1.0, max_iter=30))


def test_minmax_separate_wrong_curvature() -> None:
    """Both players' Hessians have the wrong curvature at the start, and each player has an
    equality: the JAX loop takes the Python loop's steps, alone and in a batch."""
    p, q = tc.variable("p", 3), tc.variable("q", 3)
    Q, R = tc.variable("Q", 3, 3), tc.variable("R", 3, 3)
    solver_class = tc.minmax(
        p @ Q @ p + p @ q - q @ R @ q, [p], [q], [tc.sum(p) == 1, p >= 0], [tc.sum(q) == 1, q >= 0],
        parameters=[Q, R],
        outputs={
            "p": p, "q": q, "delta_u": tc.variable("addEye2HessianU_"),
            "delta_d": tc.variable("addEye2HessianD_"), "delta_g": tc.variable("addEye2HessianEq_"),
        },
        options=tc.MinmaxOptions(
            verbose_level=0, regularization="inertia_refinement"
        ),
        backend="jax", classname="loops_minmax_indefinite",
    )  # fmt: skip
    M = np.random.default_rng(5).standard_normal((4, 2, 3, 3))
    M = 20 * (M + np.swapaxes(M, -1, -2))  # above the curvature of the barrier at the start
    start = {"p": np.array([0.3, 0.33, 0.37]), "q": np.array([0.36, 0.33, 0.31])}
    solver, singles, grew = solver_class(), [], False
    for Q0, R0 in M:
        values = {"Q": Q0, "R": R0, **start}
        solver.set(**values)
        solver.solve(mu0=1.0, max_iter=1, loop="python")
        outputs = solver.get_outputs()
        grew = grew or (outputs["delta_u"] > 0 and outputs["delta_d"] > 0)
        results = _both_loops(solver, values, mu0=1.0, max_iter=60)
        _check_same(results)
        singles.append(results[1])
    assert grew
    values = {"Q": M[:, 0], "R": M[:, 1], **{k: np.tile(v, (4, 1)) for k, v in start.items()}}
    batch = solver.solve_batch(values, mu0=1.0, max_iter=60)
    for k, (reason, iterations, outputs) in enumerate(singles):
        assert int(batch["reason"][k]) == reason
        assert int(batch["iterations"][k]) == iterations
        np.testing.assert_allclose(batch["outputs"]["p"][k], outputs["p"], atol=1e-6)


def test_repel_wrong_inertia() -> None:
    """``repel_wrong_inertia``: the JAX loop takes the Python loop's steps on a function without a
    min-max, whose equilibrium repels the iterates, and on one with a min-max."""
    x, y = tc.variable("x"), tc.variable("y")
    functions = [1.5 * x**2 - 4 * x * y + y**2, -0.25 * x**2 + x * y - 0.5 * y**2]
    for k, function in enumerate(functions):
        solver = tc.minmax(
            function, [x], [y], outputs={"x": x, "y": y},
            options=tc.MinmaxOptions(
                verbose_level=0, regularization="inertia_refinement", repel_wrong_inertia=True
            ),
            backend="jax", classname=f"repel_{k}",
        )()  # fmt: skip
        results = _both_loops(solver, {"x": 0.7, "y": -0.4}, mu0=1.0, max_iter=12)
        assert results[0][:2] == results[1][:2]
        for name in ("x", "y"):
            np.testing.assert_allclose(
                results[0][2][name], results[1][2][name], rtol=1e-6, atol=1e-9
            )
        assert (abs(float(results[1][2]["x"])) > 1) == (k == 0)


def test_equilibrium_loops_agree() -> None:
    rows, columns = 6, 4
    M = tc.variable("M", rows, columns)
    p = tc.variable("p", rows)
    q = tc.variable("q", columns)
    J1 = p @ M @ q
    solver = tc.equilibrium(
        objective1=J1, objective2=-J1, variables1=[p], variables2=[q],
        constraints1=[tc.sum(p) == 1, p >= 0], constraints2=[tc.sum(q) == 1, q >= 0],
        parameters=[M], outputs={"p": p, "q": q, "J": J1},
        options=tc.EquilibriumOptions(verbose_level=0),
        backend="jax", classname="loops_game",
    )()  # fmt: skip
    values = {
        "M": np.random.default_rng(0).random((rows, columns)),
        "p": np.full(rows, 1 / rows),
        "q": np.full(columns, 1 / columns),
    }
    # the line search first tries the step to the boundary of the (linear) inequalities, where
    # their minimum is 0 up to rounding: at the 10th iteration its sign differs between the loops
    # (XLA rounds the fused loop differently), and the loops take different, valid, steps
    _check_same(_both_loops(solver, values, mu0=1.0, max_iter=30), atol=1e-4, slack=1)


def test_solve_batch_matches_one_by_one() -> None:
    solver = tc.optimize(
        objective=tc.sum_squares(A @ y - b), variables=[y], constraints=[tc.sum(y) == 1, y >= 0],
        parameters=[A, b], outputs={"y": y, "J": tc.sum_squares(A @ y - b)},
        options=tc.OptimizeOptions(verbose_level=0), backend="jax", classname="batch",
    )()  # fmt: skip
    batch = 5
    rng = np.random.default_rng(1)
    As = rng.random((batch, N, n))
    bs = rng.random((batch, N))
    solver.set(A=A0, b=b0, y=np.full(n, 1 / n))
    result = solver.solve_batch({"A": As, "b": bs}, max_iter=50)
    assert result["reason"].shape == (batch,)
    assert result["outputs"]["y"].shape == (batch, n)
    for k in range(batch):
        solver.set(A=As[k], b=bs[k])
        one = solver.solve(max_iter=50)
        assert int(result["reason"][k]) == int(one.reason)
        assert int(result["iterations"][k]) == one.iterations
        outputs = solver.get_outputs()
        # XLA rounds the batch (vmap) differently from one solve: on the CPU the entries of y at
        # the bound y >= 0 (about 1e-6, the barrier at the last step) differ by up to 2e-7, and J
        # by 4e-8 relative
        np.testing.assert_allclose(result["outputs"]["y"][k], np.asarray(outputs["y"]), atol=1e-6)
        np.testing.assert_allclose(result["outputs"]["J"][k], np.asarray(outputs["J"]), rtol=1e-6)
    # the initial values can be batched too, and a single device takes any batch size
    starts = np.tile(np.full(n, 1 / n), (batch, 1))
    again = solver.solve_batch({"A": As, "b": bs, "y": starts}, max_iter=50)
    np.testing.assert_array_equal(again["reason"], result["reason"])
    with pytest.raises(ValueError, match="batch dimensions differ"):
        solver.solve_batch({"A": As, "b": bs[:2]})
    with pytest.raises(TypeError, match="not a parameter"):
        solver.solve_batch({"B": As})


def test_loop_jax_needs_the_jax_backend() -> None:
    solver = tc.optimize(
        objective=tc.sum_squares(y), variables=[y], options=tc.OptimizeOptions(verbose_level=0),
        backend="python", classname="not_jax",
    )()  # fmt: skip
    solver.set_y(np.ones(n))
    with pytest.raises(ValueError, match="JAX backend"):
        solver.solve(loop="jax")
    with pytest.raises(ValueError, match="JAX backend"):
        solver.solve_batch({"y": np.ones((2, n))})


SHARDED = """
import os

os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=3"
os.environ["JAX_PLATFORMS"] = "cpu"  # the CPU devices, also on a machine with GPUs
import jax
import numpy as np

import pytenscalc as tc

N, n = 10, 4
A = tc.variable("A", N, n)
b = tc.variable("b", N)
y = tc.variable("y", n)
solver = tc.optimize(
    objective=tc.sum_squares(A @ y - b), variables=[y], constraints=[tc.sum(y) == 1, y >= 0],
    parameters=[A, b], outputs={"y": y}, options=tc.OptimizeOptions(verbose_level=0),
    backend="jax", classname="sharded", cache=False,
)()
rng = np.random.default_rng(1)
As, bs = rng.random((7, N, n)), rng.random((7, N))
solver.set(A=As[0], b=bs[0], y=np.full(n, 1 / n))
assert len(jax.devices()) == 3
split = solver.solve_batch({"A": As, "b": bs})
one = solver.solve_batch({"A": As, "b": bs}, devices=jax.devices()[:1])
assert np.array_equal(split["iterations"], one["iterations"])
assert np.array_equal(split["reason"], one["reason"])
assert np.allclose(split["outputs"]["y"], one["outputs"]["y"], atol=1e-10)
print("ok")
"""


def test_solve_batch_across_devices() -> None:
    """A batch split across 3 CPU devices (7 problems: padded to 9) gives the results of one
    device. In a new process, since the number of CPU devices is fixed when JAX starts."""
    import subprocess
    import sys

    completed = subprocess.run(
        [sys.executable, "-c", SHARDED], check=False, capture_output=True, text=True, timeout=600
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    assert completed.stdout.strip().endswith("ok")


@pytest.mark.parametrize("start", [1.0, 5.0])
def test_nan_in_the_line_search_shortens_the_step(start: float) -> None:
    """A trial point where an inequality is NaN counts as outside (it stopped the solver)."""
    z = tc.variable("z")
    Solver = tc.optimize(
        objective=z, variables=[z], constraints=[tc.log(z) >= -1], outputs={"z": z},
        options=tc.OptimizeOptions(verbose_level=0), backend="jax",
        classname="LogarithmicConstraint", cache=False,
    )  # fmt: skip
    results = _both_loops(Solver(), {"z": np.array(start)}, max_iter=100)
    assert results[0][0] == tc.ExitReason.SUCCESS
    _check_same(results)
