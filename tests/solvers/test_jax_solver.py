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
    """Status, iterations and outputs of the Python loop and of the JAX loop, from the same
    values."""
    results = []
    for loop in ("python", "jax"):
        solver.set(**values)
        result = solver.solve(loop=loop, **kwargs)
        outputs = {k: np.asarray(v) for k, v in solver.get_outputs().items()}
        results.append((int(result.status), result.iterations, outputs))
    return results


def _check_same(results: list, atol: float = 1e-6, slack: int = 0) -> None:
    """Same status and iterations (within ``slack``), and outputs within ``atol``."""
    (status_python, iterations_python, outputs_python), (status, iterations, outputs) = results
    assert status == status_python
    assert abs(iterations - iterations_python) <= slack
    for name, value in outputs_python.items():
        np.testing.assert_allclose(outputs[name], value, atol=atol, err_msg=name)


OPTIMIZE_CASES = {
    "inequalities": {"objective": tc.norm2(A @ y - b), "constraints": [y >= 0]},
    "equalities": {
        "objective": tc.norm2(A @ y - b),
        "constraints": [tc.sum(y) == 1, y >= 0, y <= 0.5],
    },
    "unconstrained": {"objective": tc.norm2(A @ y - b) + tc.norm2(y), "constraints": []},
    # negative curvature at the start: the multiples of the identity grow
    "nonconvex": {
        "objective": tc.sum(tc.sqr(y * y - 1)) + 0.01 * tc.norm2(A @ y - b),
        "constraints": [y <= 2],
    },
    "nonconvex inertia": {
        "objective": tc.sum(tc.sqr(y * y - 1)) + 0.01 * tc.norm2(A @ y - b),
        "constraints": [y <= 2, tc.sum(y) == 1],
        "options": tc.OptimizeOptions(verbose_level=0, use_inertia=True),
    },
    "max iterations": {"objective": tc.norm2(A @ y - b), "constraints": [y >= 0], "max_iter": 3},
    "violated start": {"objective": tc.norm2(A @ y - b), "constraints": [y >= 1]},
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
        assert results[1][0] & tc.Status.MAX_ITERATIONS
    if case == "violated start":
        assert results[1][:2] == (1, 0)


@pytest.mark.parametrize("case", list(CASES))
def test_minmax_loops_agree(case: str) -> None:
    objective, min_constraints, max_constraints, with_x, _, _ = CASES[case]
    solver = tc.minmax(
        objective, [u], [d, x] if with_x else [d], min_constraints, max_constraints,
        parameters=[a], outputs={"u": u, "d": d},
        options=tc.MinmaxOptions(
            verbose_level=0, adjust_add_eye_to_hessian=True, scale_inequalities=False
        ),
        backend="jax", classname=f"loops_minmax_{case.replace('.', '_')}",
    )()  # fmt: skip
    values = {"a": 3.0, "u": 0.1, "d": 0.1, **({"x": 0.1} if with_x else {})}
    _check_same(_both_loops(solver, values, mu0=1.0, max_iter=30))


@pytest.mark.parametrize("adjust", [False, True])
def test_equilibrium_loops_agree(adjust: bool) -> None:
    rows, columns = 6, 4
    M = tc.variable("M", rows, columns)
    p = tc.variable("p", rows)
    q = tc.variable("q", columns)
    J1 = p @ M @ q
    solver = tc.equilibrium(
        objective1=J1, objective2=-J1, variables1=[p], variables2=[q],
        constraints1=[tc.sum(p) == 1, p >= 0], constraints2=[tc.sum(q) == 1, q >= 0],
        parameters=[M], outputs={"p": p, "q": q, "J": J1},
        options=tc.EquilibriumOptions(verbose_level=0, adjust_add_eye_to_hessian=adjust),
        backend="jax", classname=f"loops_game_{adjust:d}",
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
        objective=tc.norm2(A @ y - b), variables=[y], constraints=[tc.sum(y) == 1, y >= 0],
        parameters=[A, b], outputs={"y": y, "J": tc.norm2(A @ y - b)},
        options=tc.OptimizeOptions(verbose_level=0), backend="jax", classname="batch",
    )()  # fmt: skip
    batch = 5
    rng = np.random.default_rng(1)
    As = rng.random((batch, N, n))
    bs = rng.random((batch, N))
    solver.set(A=A0, b=b0, y=np.full(n, 1 / n))
    result = solver.solve_batch({"A": As, "b": bs}, max_iter=50)
    assert result["status"].shape == (batch,)
    assert result["outputs"]["y"].shape == (batch, n)
    for k in range(batch):
        solver.set(A=As[k], b=bs[k])
        one = solver.solve(max_iter=50)
        assert int(result["status"][k]) == int(one.status)
        assert int(result["iterations"][k]) == one.iterations
        outputs = solver.get_outputs()
        np.testing.assert_allclose(result["outputs"]["y"][k], np.asarray(outputs["y"]), atol=1e-8)
        np.testing.assert_allclose(result["outputs"]["J"][k], np.asarray(outputs["J"]), rtol=1e-8)
    # the initial values can be batched too, and a single device takes any batch size
    starts = np.tile(np.full(n, 1 / n), (batch, 1))
    again = solver.solve_batch({"A": As, "b": bs, "y": starts}, max_iter=50)
    np.testing.assert_array_equal(again["status"], result["status"])
    with pytest.raises(ValueError, match="batch dimensions differ"):
        solver.solve_batch({"A": As, "b": bs[:2]})
    with pytest.raises(TypeError, match="not a parameter"):
        solver.solve_batch({"B": As})


def test_loop_jax_needs_the_jax_backend() -> None:
    solver = tc.optimize(
        objective=tc.norm2(y), variables=[y], options=tc.OptimizeOptions(verbose_level=0),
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
import jax
import numpy as np

import pytenscalc as tc

N, n = 10, 4
A = tc.variable("A", N, n)
b = tc.variable("b", N)
y = tc.variable("y", n)
solver = tc.optimize(
    objective=tc.norm2(A @ y - b), variables=[y], constraints=[tc.sum(y) == 1, y >= 0],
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
assert np.array_equal(split["status"], one["status"])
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
