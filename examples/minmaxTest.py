"""Port of TensCalc's example ``examples/minmaxTest.m``: small min-max problems
``min_u max_d objective`` on scalar variables, with the min-max solver (``class2minmaxCS`` in
TensCalc, which generates MATLAB code; the dense Python backend here).

The MATLAB example picks one of 8 cases with a ``switch`` (case 5.5 as distributed); so does this
script, with ``CASE`` (or a command-line argument: ``uv run python examples/minmaxTest.py 3``). The
cases differ in the objective and constraints; in the cases ``2.5``, ``3.5`` and ``5.5`` the
maximizer also has the variable ``x``, tied to ``u + d`` by an equality constraint. Case 5.5:
``min_{-2 < u < 2} max_{-1 < d < 1, x == u + d} x^2 - 2 (d + 2)^2``, whose saddle point is
``u = 1, d = -1`` with value ``-2``.

Besides ``u``, ``d`` and the cost, the MATLAB example outputs the solver's internal Newton matrix
(``Hess_``), the maximizer's block of it (``HessD_``) and the multiples of the identity added to
the Hessians (``addEye2Hessian*_``), and prints the eigenvalues of the Newton matrix. pytenscalc
has the same placeholders, except ``HessU_`` (in TensCalc, the Newton matrix used for the
minimizer's inertia, equal to ``Hess_`` in the MATLAB run), which this script leaves out.

The parameter ``a`` is declared and set, but no case uses it.

Run from the repository root with ``uv run python examples/minmaxTest.py [case]``.
"""

from __future__ import annotations

import sys

import numpy as np

import pytenscalc as tc

CASE = sys.argv[1] if len(sys.argv) > 1 else "5.5"

u = tc.variable("u")
d = tc.variable("d")
x = tc.variable("x")
a = tc.variable("a")

# case -> (objective, minimizer's constraints, maximizer's constraints, whether x is a
# maximizer's variable, size of the Newton matrix, size of the maximizer's block)
CASES = {
    # no constraints, diagonal Hessian
    "1": (u**2 - 2 * d**2, [], [], False, 2, 1),
    # no constraints, non-diagonal Hessian
    "2": ((u + d + 1) ** 2 - 2 * (d - 1) ** 2, [], [], False, 2, 1),
    # equality constraint, non-diagonal Hessian
    "2.5": ((x + 1) ** 2 - 2 * (d - 1) ** 2, [], [x == u + d], True, 4, 3),
    "3": ((u + d) ** 2 - 2 * (d + 2) ** 2, [], [d > -1, d < 1], False, 4, 3),
    "3.5": (x**2 - 2 * (d + 2) ** 2, [], [d > -1, d < 1, x == u + d], True, 6, 5),
    "4": ((u + d + 1) ** 2 - 2 * d**2, [u > -0.25, u < 0.25], [], False, 4, 1),
    "5": ((u + d) ** 2 - 2 * (d + 2) ** 2, [u > -2, u < 2], [d > -1, d < 1], False, 6, 3),
    "5.5": (x**2 - 2 * (d + 2) ** 2, [u > -2, u < 2], [d > -1, d < 1, x == u + d], True, 8, 5),
}

objective, min_constraints, max_constraints, with_x, n_hess, n_hess_d = CASES[CASE]
min_variables = [u]
max_variables = [d, x] if with_x else [d]

outputs = {
    "u": u,
    "d": d,
    "addEye2HessianU": tc.variable("addEye2HessianU_"),
    "addEye2HessianD": tc.variable("addEye2HessianD_"),
    "addEye2HessianEq": tc.variable("addEye2HessianEq_"),
    "Hess": tc.variable("Hess_", n_hess, n_hess),
    "HessD": tc.variable("HessD_", n_hess_d, n_hess_d),
    "J": objective,
}

print(f"minmaxTest, case {CASE}")
Minmax = tc.minmax(
    objective,
    min_variables,
    max_variables,
    min_constraints,
    max_constraints,
    parameters=[a],
    outputs=outputs,
    options=tc.MinmaxOptions(
        scale_cost=0,
        add_eye_to_hessian=True,
        adjust_add_eye_to_hessian=True,
        scale_inequalities=False,
        verbose_level=3,  # TensCalc's level 4; pytenscalc's most verbose level is 3
    ),
    backend="python",
    classname="tmp_minmax",
)
solver = Minmax()

solver.set(a=3.0, u=0.1, d=0.1)
if with_x:
    solver.set(x=0.1)

result = solver.solve(mu0=1.0, max_iter=30, add_eye_to_hessian=(1e-9, 1e-9, 1e-9))
print(f"status {int(result.status)} ({result.message}), {result.iterations} iterations")

out = solver.get_outputs()
np.set_printoptions(precision=4, linewidth=100, suppress=False)
for name in ("u", "d", "addEye2HessianU", "addEye2HessianD", "addEye2HessianEq", "J"):
    print(f"{name} = {float(out[name]):.6g}")
print("Hess =")
print(np.asarray(out["Hess"]))
print("HessD =")
print(np.asarray(out["HessD"]))
print("eig(Hess) =")
print(np.sort(np.real(np.linalg.eigvals(np.asarray(out["Hess"])))))

if CASE == "5.5":
    # saddle point: u = 1, d = -1, value -2
    assert abs(out["u"] - 1) < 1e-5 and abs(out["d"] + 1) < 1e-5 and abs(out["J"] + 2) < 1e-5
