"""Small min-max problems on scalar variables, with the min-max solver.

The script solves one of 8 problems ``min_u max_d objective``, which differ in the objective and in
the constraints; the first argument chooses it. The default, case 5.5, is::

    min_u max_{d, x}  x^2 - 2 (d + 2)^2
    subject to        -2 < u < 2,  -1 < d < 1,  x == u + d

whose saddle point is ``u = 1``, ``d = -1``, with value ``-2``. As here, in the cases 2.5, 3.5 and
5.5 the maximizer also has the variable ``x``, tied to ``u + d`` by an equality constraint.

The problems are small enough to look at the solver's matrices. Besides ``u``, ``d`` and the cost,
the outputs include the Newton matrix (``Hess_``), whose eigenvalues the script prints, the
maximizer's block of it (``HessD_``) and the multiples of the identity added to the Hessians
(``addEye2Hessian*_``).

This is a port of TensCalc's ``examples/minmaxTest.m``, which picks the case with a ``switch``. As
there, the solver is not compiled: it is the dense Python backend. The MATLAB example also outputs
``HessU_`` (the Newton matrix used for the minimizer's inertia, equal to ``Hess_`` in its run),
left out here.

Run from the repository root with::

    uv run python examples/minmaxTest.py [case]

where ``case`` is 1, 2, 2.5, 3, 3.5, 4, 5 or 5.5.
"""

from __future__ import annotations

import sys

import numpy as np

import pytenscalc as tc


def build_solver(case: str) -> tuple[type, bool]:
    """Generate the solver of a case.

    Args:
        case (str): the case, from ``"1"`` to ``"5.5"``.

    Returns:
        tuple[type, bool]: the solver class, with the variables ``u``, ``d`` and, in the cases with
        an equality constraint, ``x``; and whether the case has ``x``.
    """
    u = tc.variable("u")
    d = tc.variable("d")
    x = tc.variable("x")
    # case -> (objective, minimizer's constraints, maximizer's constraints, whether x is a
    # maximizer's variable, size of the Newton matrix, size of the maximizer's block)
    cases = {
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
        "5.5": (
            x**2 - 2 * (d + 2) ** 2, [u > -2, u < 2], [d > -1, d < 1, x == u + d], True, 8, 5
        ),
    }  # fmt: skip
    objective, min_constraints, max_constraints, with_x, n_hess, n_hess_d = cases[case]
    Minmax = tc.minmax(
        objective,
        min_variables=[u],
        max_variables=[d, x] if with_x else [d],
        min_constraints=min_constraints,
        max_constraints=max_constraints,
        outputs={
            "u": u,
            "d": d,
            "addEye2HessianU": tc.variable("addEye2HessianU_"),
            "addEye2HessianD": tc.variable("addEye2HessianD_"),
            "addEye2HessianEq": tc.variable("addEye2HessianEq_"),
            "Hess": tc.variable("Hess_", n_hess, n_hess),
            "HessD": tc.variable("HessD_", n_hess_d, n_hess_d),
            "J": objective,
        },
        options=tc.MinmaxOptions(
            scale_cost=0,
            regularization="inertia_refinement",
            scale_inequalities=False,
            verbose_level=3,  # TensCalc's level 4; pytenscalc's most verbose level is 3
        ),
        backend="python",
        classname="tmp_minmax",
    )
    return Minmax, with_x


def main() -> None:
    case = sys.argv[1] if len(sys.argv) > 1 else "5.5"
    print(f"minmaxTest, case {case}")
    Minmax, with_x = build_solver(case)
    solver = Minmax()

    solver.set(u=0.1, d=0.1)
    if with_x:
        solver.set(x=0.1)

    result = solver.solve(mu0=1.0, max_iter=30, initial_regularization=(1e-9, 1e-9, 1e-9))
    print(f"{result.reason.name} ({result.message}), {result.iterations} iterations")

    outputs = solver.get_outputs()
    np.set_printoptions(precision=4, linewidth=100, suppress=False)
    for name in ("u", "d", "addEye2HessianU", "addEye2HessianD", "addEye2HessianEq", "J"):
        print(f"{name} = {float(outputs[name]):.6g}")
    print("Hess =")
    print(np.asarray(outputs["Hess"]))
    print("HessD =")
    print(np.asarray(outputs["HessD"]))
    print("eig(Hess) =")
    print(np.sort(np.real(np.linalg.eigvals(np.asarray(outputs["Hess"])))))

    if case == "5.5":
        # saddle point: u = 1, d = -1, value -2
        assert abs(outputs["u"] - 1) < 1e-5
        assert abs(outputs["d"] + 1) < 1e-5
        assert abs(outputs["J"] + 2) < 1e-5


if __name__ == "__main__":
    main()
