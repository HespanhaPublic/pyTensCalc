"""Standalone C solver: the C loop (``<classname>_solve``) against the Python loop on the same
generated C computation, and the generated ``.c`` and ``.h`` files compiled alone with a ``main``.
"""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest

import pytenscalc as tc
from pytenscalc.solvers.ipm_solver import ADD_EYE_DEFAULT

pytestmark = pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")

RNG = np.random.default_rng(0)
N, n = 30, 6
A0 = RNG.random((N, n))
b0 = RNG.random(N)
C0 = RNG.random((2, n))
A = tc.variable("A", N, n)
b = tc.variable("b", N)
C = tc.variable("C", 2, n)
x = tc.variable("x", n)
z = tc.variable("z", 2)
J = tc.sum_squares(A @ x - b) / N
ROSENBROCK = (1 - z[0]) ** 2 + 100 * (z[1] - z[0] ** 2) ** 2


def _compare(
    solver_class: type,
    data: dict,
    mu0: float = 1.0,
    max_iter: int = 50,
    add_eye: float | tuple[float, ...] = ADD_EYE_DEFAULT,
) -> None:
    """Run the Python loop and the C loop on two instances; same result, steps and outputs."""
    python_solver = solver_class()
    c_solver = solver_class()
    python_solver.set(**data)
    c_solver.set(**data)
    python_result = python_solver.solve(mu0, max_iter, add_eye, loop="python")
    c_result = c_solver.solve(mu0, max_iter, add_eye)
    assert c_result.reason == python_result.reason
    assert c_result.iterations == python_result.iterations
    python_outputs = python_solver.get_outputs()
    c_outputs = c_solver.get_outputs()
    for name, value in python_outputs.items():
        np.testing.assert_array_equal(c_outputs[name], value, err_msg=name)


OPTIMIZE_CASES = {
    "box": {"constraints": [x >= 0, x <= 0.05]},
    "box_uncoupled": {
        "constraints": [x >= 0, x <= 0.05],
        "options": tc.OptimizeOptions(verbose_level=0, same_step=False),
    },
    "box_scaled_cost": {
        "constraints": [x >= 0, x <= 0.05],
        "options": tc.OptimizeOptions(verbose_level=0, scale_cost=10),
    },
    "equalities": {"constraints": [C @ x == 1]},
    "equalities_and_box": {"constraints": [C @ x == 0.05, x >= 0]},
    "no_add_eye": {
        "constraints": [x >= 0],
        "options": tc.OptimizeOptions(verbose_level=0, regularization="none"),
    },
    "box_affine": {
        "constraints": [x >= 0, x <= 0.05],
        "options": tc.OptimizeOptions(verbose_level=0, affine_step=True, weight_correction=False),
    },
    "equalities_and_box_affine": {
        "constraints": [C @ x == 0.05, x >= 0],
        "options": tc.OptimizeOptions(
            verbose_level=0, affine_step=True, weight_correction=False, affine_exponent=2
        ),
    },
    "box_affine_weighted": {
        "constraints": [x >= 0, x <= 0.05],
        "options": tc.OptimizeOptions(verbose_level=0, affine_step=True, weight_correction=True),
    },
    "equalities_and_box_affine_gradient": {
        "constraints": [C @ x == 0.05, x >= 0],
        "options": tc.OptimizeOptions(
            verbose_level=0,
            affine_step=True,
            weight_correction=False,
            affine_gradient_condition=True,
        ),
    },
}


@pytest.mark.parametrize("case", list(OPTIMIZE_CASES))
def test_optimize_loops_agree(case, tmp_path):
    kwargs = dict(OPTIMIZE_CASES[case])
    kwargs.setdefault("options", tc.OptimizeOptions(verbose_level=0))
    solver_class = tc.optimize(
        J, [x], parameters=[A, b, C], outputs={"J": J, "x": x},
        backend="c", classname=f"loop_{case}", folder=tmp_path, **kwargs,
    )  # fmt: skip
    data = {"A": A0, "b": b0, "C": C0, "x": np.full(n, 0.02)}
    _compare(solver_class, data)
    # stopped by the maximum number of iterations: same flags
    _compare(solver_class, data, max_iter=3)


@pytest.mark.parametrize("regularization", ["curvature", "inertia"])
def test_optimize_nonconvex_loops_agree(regularization, tmp_path):
    solver_class = tc.optimize(
        ROSENBROCK, [z], outputs={"z": z},
        options=tc.OptimizeOptions(verbose_level=0, regularization=regularization),
        backend="c", classname="loop_rosenbrock", folder=tmp_path,
    )  # fmt: skip
    _compare(solver_class, {"z": [-1.2, 1.0]}, max_iter=200)
    _compare(solver_class, {"z": [-1.2, 1.0]}, max_iter=200, add_eye=(1e-3, 1e-6))


AFFINE = [(False, False), (True, False), (True, True)]  # affine_step, weight_correction


@pytest.mark.parametrize("affine_step, weight", AFFINE)
def test_equilibrium_loops_agree(affine_step, weight, tmp_path):
    rows, columns = 8, 5
    M0 = RNG.random((rows, columns))
    M = tc.variable("M", rows, columns)
    u = tc.variable("u", rows)
    d = tc.variable("d", columns)
    cost = u @ M @ d
    options = tc.EquilibriumOptions(
        verbose_level=0, affine_step=affine_step, weight_correction=weight,
    )  # fmt: skip
    solver_class = tc.equilibrium(
        objective1=cost, objective2=-cost, variables1=[u], variables2=[d],
        constraints1=[tc.sum(u) == 1, u >= 0], constraints2=[tc.sum(d) == 1, d >= 0],
        parameters=[M], outputs={"u": u, "d": d, "J": cost}, options=options,
        backend="c", classname="loop_game", folder=tmp_path,
    )  # fmt: skip
    data = {"M": M0, "u": np.full(rows, 1 / rows), "d": np.full(columns, 1 / columns)}
    _compare(solver_class, data)
    _compare(solver_class, data, max_iter=4)


@pytest.mark.parametrize("affine_step, weight", AFFINE)
@pytest.mark.parametrize("regularization", ["inertia_refinement", "inertia"])
def test_minmax_loops_agree(regularization, affine_step, weight, tmp_path):
    u = tc.variable("u")
    d = tc.variable("d")
    w = tc.variable("w")
    objective = w**2 - 2 * (d + 2) ** 2
    solver_class = tc.minmax(
        objective, [u], [d, w], [u > -2, u < 2], [d > -1, d < 1, w == u + d],
        outputs={"u": u, "d": d, "J": objective},
        options=tc.MinmaxOptions(
            verbose_level=0, scale_inequalities=False,
            affine_step=affine_step, weight_correction=weight, regularization=regularization,
        ),
        backend="c", classname="loop_minmax", folder=tmp_path,
    )  # fmt: skip
    data = {"u": 0.1, "d": 0.1, "w": 0.1}
    _compare(solver_class, data)
    _compare(solver_class, data, max_iter=2)


@pytest.mark.parametrize("backend", ["python", "c"])
def test_weighted_correction_starts_afresh(backend, tmp_path):
    """The weight of Mehrotra's correction has a value from the start of each solve: a new solver and
    one that has already solved take the same steps, and the first step's multiple of the equalities
    is the default rule's, not one raised by a NaN."""
    y = tc.variable("y", 3)
    solver_class = tc.optimize(
        tc.sum_squares(y - np.array([3.0, 1.0, 0.2])), [y], [y >= 0, tc.sum(y) == 1],
        outputs={"y": y, "delta_g": tc.variable("addEye2HessianEq_")},
        options=tc.OptimizeOptions(verbose_level=0, affine_step=True, convexity="ignore"),
        backend=backend, classname=f"afresh_{backend.replace('-', '_')}",
        folder=tmp_path if backend == "c" else None,
    )  # fmt: skip
    solver = solver_class()
    outputs = []
    for _ in range(2):
        solver.set(y=np.full(3, 0.3))
        solver.solve(max_iter=1)
        outputs.append(solver.get_outputs())
    np.testing.assert_array_equal(outputs[0]["y"], outputs[1]["y"])
    assert outputs[0]["delta_g"] == pytest.approx(1e-9)  # 1e-9 mu0
    solver.set(y=np.full(3, 0.3))
    assert solver.solve().success


MAIN = """\
#include <stdio.h>
#include "standalone.h"

static standalone_state state; /* static: no heap, no stack */

int main(void)
{
  double A[%(N)d*%(n)d] = {%(A)s};
  double b[%(N)d] = {%(b)s};
  double x0[%(n)d] = {%(x0)s};
  double J, x[%(n)d];
  int i;
  standalone_result result, again;
  standalone_state *heap = standalone_create();
  standalone_init(&state);
  standalone_set_A(&state, A);
  standalone_set_b(&state, b);
  standalone_set_x(&state, x0);
  standalone_solve(&state, 1.0, 50, 1e-9, 1e-9, &result);
  standalone__get_outputs(&state, &J, x);
  printf("RESULT %%d %%d %%.17g", result.reason, result.iterations, J);
  for (i = 0; i < %(n)d; i++) printf(" %%.17g", x[i]);
  printf("\\n");
  /* a second instance, on the heap, gives the same result */
  standalone_set_A(heap, A);
  standalone_set_b(heap, b);
  standalone_set_x(heap, x0);
  if (standalone_solve(heap, 1.0, 50, 1e-9, 1e-9, &again) != standalone_SUCCESS) return 1;
  if (again.iterations != result.iterations || again.gap != result.gap) return 1;
  standalone_free(heap);
  return 0;
}
"""


@pytest.mark.parametrize("verbose", [0, 3])
def test_standalone_c_files(verbose, tmp_path):
    """The ``.c`` and ``.h`` files compile alone, warning-free, with a ``main``, and the program
    gets the Python interface's result."""
    solver_class = tc.optimize(
        J, [x], [x >= 0, x <= 0.05], parameters=[A, b], outputs={"J": J, "x": x},
        options=tc.OptimizeOptions(verbose_level=0), backend="c", classname="standalone",
        folder=tmp_path,
    )  # fmt: skip
    x0 = np.full(n, 0.02)

    def numbers(values: np.ndarray) -> str:
        return ", ".join(repr(float(v)) for v in np.ravel(values))

    (tmp_path / "main.c").write_text(
        MAIN % {"N": N, "n": n, "A": numbers(A0), "b": numbers(b0), "x0": numbers(x0)}
    )
    program = tmp_path / "standalone"
    command = [
        "cc", "-std=c99", "-Wall", "-Werror", "-O1", f"-DSTANDALONE_VERBOSE={verbose}",
        "-o", str(program), str(tmp_path / "main.c"), str(tmp_path / "standalone.c"), "-lm",
    ]  # fmt: skip
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    completed = subprocess.run([str(program)], check=False, capture_output=True, text=True)
    assert completed.returncode == 0
    lines = completed.stdout.splitlines()
    last_line = next(line for line in lines if line.startswith("RESULT")).split()[1:]
    if verbose:
        assert "clean exit" in completed.stdout
    solver = solver_class()
    solver.set(A=A0, b=b0, x=x0)
    result = solver.solve(mu0=1.0, max_iter=50)
    outputs = solver.get_outputs()
    assert int(last_line[0]) == result.reason
    assert int(last_line[1]) == result.iterations
    assert float(last_line[2]) == outputs["J"]
    np.testing.assert_array_equal([float(v) for v in last_line[3:]], outputs["x"])


def test_loop_argument(tmp_path):
    solver_class = tc.optimize(
        ROSENBROCK, [z], outputs={"z": z}, options=tc.OptimizeOptions(verbose_level=0),
        backend="c", classname="loop_argument", folder=tmp_path,
    )  # fmt: skip
    solver = solver_class()
    solver.set_z([-1.2, 1.0])
    with pytest.raises(ValueError, match="loop must be"):
        solver.solve(loop="fortran")
    python_solver = tc.optimize(
        ROSENBROCK, [z], outputs={"z": z}, options=tc.OptimizeOptions(verbose_level=0)
    )()
    with pytest.raises(ValueError, match="needs the C backend"):
        python_solver.solve(loop="c")


@pytest.mark.parametrize("flags", [("-O0",), ("-O3",), ("-Os",)])
def test_compiler_flags(flags, tmp_path):
    """The option ``c_flags`` sets the compiler's optimization flags of the library (recorded in
    ``<classname>.json``); the solution is the default build's."""
    import json

    solutions = []
    for options_flags, folder in ((None, tmp_path / "default"), (flags, tmp_path / "flags")):
        options = tc.OptimizeOptions(verbose_level=0, c_flags=options_flags)
        Solver = tc.optimize(
            objective=J,
            variables=[x],
            constraints=[x >= 0],
            parameters=[A, b],
            outputs={"x": x},
            options=options,
            backend="c",
            classname="compiler_flags",
            folder=folder,
        )
        recorded = json.loads((folder / "compiler_flags.json").read_text())["build"]["flags"]
        assert recorded[: len(options_flags or ("-O1",))] == list(options_flags or ("-O1",))
        solver = Solver()
        solver.set(A=A0, b=b0, x=np.ones(n))
        result = solver.solve(mu0=1.0, max_iter=50)
        assert result.success
        solutions.append(np.asarray(solver.get_outputs()["x"]))
    np.testing.assert_allclose(solutions[1], solutions[0], atol=1e-12)


def test_iteration_times(tmp_path):
    """Compiled with ``-D<PREFIX>_ITERATION_TIMES``, the C loop records the start, the start of
    each iteration and the end of the last solve (``ipm_solver_c.iteration_times``); without it,
    the library has no such function."""
    from pytenscalc.solvers.ipm_solver_c import iteration_times

    solvers = {}
    for timed in (True, False):
        flags = ("-O1", "-DITERATION_TIMED_ITERATION_TIMES") if timed else None
        Solver = tc.optimize(
            objective=J,
            variables=[x],
            constraints=[x >= 0],
            parameters=[A, b],
            outputs={"x": x},
            options=tc.OptimizeOptions(verbose_level=0, c_flags=flags),
            backend="c",
            classname="iteration_timed",
            folder=tmp_path / str(timed),
        )
        solvers[timed] = Solver()
        solvers[timed].set(A=A0, b=b0, x=np.ones(n))
    for _ in range(2):  # the times are those of the last solve
        result = solvers[True].solve(mu0=1.0, max_iter=50)
        times = iteration_times(solvers[True])
        # the start, the start of each iteration (the last one tests the exit conditions), the end
        assert len(times) == result.iterations + 3
        assert all(np.diff(times) >= 0)
        assert times[-1] - times[0] <= result.time
    with pytest.raises(AttributeError):
        iteration_times(solvers[False])


def test_memory_reuse_options(tmp_path):
    """The options ``c_reuse_memory`` and ``c_share_local_memory`` change the slots of the state
    (fewer with each level of reuse, recorded in ``<classname>.json``), not the solution."""
    import json

    slots = []
    solutions = []
    for reuse, share in ((False, False), (True, False), (True, True)):
        folder = tmp_path / f"{reuse}-{share}"
        Solver = tc.optimize(
            objective=J,
            variables=[x],
            constraints=[x >= 0],
            parameters=[A, b],
            outputs={"x": x},
            options=tc.OptimizeOptions(
                verbose_level=0, c_reuse_memory=reuse, c_share_local_memory=share
            ),
            backend="c",
            classname="memory_reuse",
            folder=folder,
        )
        statistics = json.loads((folder / "memory_reuse.json").read_text())["statistics"]
        slots.append(statistics["memory"]["slots"])
        solver = Solver()
        solver.set(A=A0, b=b0, x=np.ones(n))
        assert solver.solve(mu0=1.0, max_iter=50).success
        solutions.append(np.asarray(solver.get_outputs()["x"]))
    assert slots[0] > slots[1] > slots[2]
    for solution in solutions[1:]:
        np.testing.assert_array_equal(solution, solutions[0])
