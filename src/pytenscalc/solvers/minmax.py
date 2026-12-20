"""Front end of the solver for min-max problems (port of ``class2minmaxCS.m``).

Example::

    import pytenscalc as tc

    u = tc.variable("u", 3)
    d = tc.variable("d", 3)
    Solver = tc.minmax(
        objective=tc.norm2(u - 1) - tc.norm2(d) + tc.sum(u * d),
        min_variables=[u],
        max_variables=[d],
        max_constraints=[d <= 0.1],
        outputs={"u": u, "d": d},
    )
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pedigrees

from ..symbolic.constructors import as_expression
from ..symbolic.node import Expression
from .minmax_build import declare_minmax
from .optimize import (
    OptimizerMixin,
    _scalar,
    c_compiler,
    describe,
    dual_vector,
    replace_placeholders,
    solver_generator,
    start_code,
    unscale_duals,
    write_solver,
)
from .options import MinmaxOptions
from .problem import (
    pack_expressions,
    pack_variables,
    parse_constraints,
    refuse_matrix_inequalities,
)
from .structure import Player, check_structure


class MinmaxMixin(OptimizerMixin):
    """Methods added to the generated class of :func:`minmax` (``solve`` runs the loop of
    ``ipmPDminmax_CSsolver.m``).

    Attributes:
        inertia_desired (tuple[int, int]): numbers of positive eigenvalues of the Newton matrix
            and of negative eigenvalues of the maximizer's block, at which the solver stops
            increasing the multiples of the identity.
    """

    variant: str = "minmax"
    inertia_desired: tuple[int, int]


@solver_generator("minmax", MinmaxMixin)
def minmax(
    objective: Any,
    min_variables: Sequence[Expression],
    max_variables: Sequence[Expression],
    min_constraints: Sequence[Expression] = (),
    max_constraints: Sequence[Expression] = (),
    parameters: Sequence[Expression] = (),
    outputs: Mapping[str, Any] | None = None,
    options: MinmaxOptions = MinmaxOptions(),
    backend: str = "python",
    classname: str = "Minmax",
    compiler: str | None = None,
    folder: str | Path | None = None,
    cache: bool | str | Path = True,
) -> None:
    """Generate a solver class for ``min_u max_d objective`` (``class2minmaxCS``), or load it from
    the cache when it was generated before.

    The minimizer's constraints cannot depend on the maximizer's variables. Instances of the class
    have ``set_<name>`` for each parameter and each variable (its initial value), ``solve`` and
    ``get_outputs``, as those of :func:`~pytenscalc.solvers.optimize`. Output expressions may use
    the placeholders ``minimizerlambda1_``, ``minimizernu1_``, ``maximizerlambda1_``,
    ``maximizernu1_``, ... (duals of the constraints, in order), ``mu_``, ``Hess_`` (Newton
    matrix), ``HessD_`` (maximizer's block), ``d_HessU_``, ``d_HessD_`` (their LDL diagonals),
    ``Lf_z_``, ``Lf_zz_`` (gradient and Hessian of the Lagrangian), ``b_``, ``dx_``,
    ``addEye2HessianU_``, ``addEye2HessianD_`` and ``addEye2HessianEq_``.

    Args:
        objective (Any): scalar cost.
        min_variables (Sequence[Expression]): the minimizer's variables.
        max_variables (Sequence[Expression]): the maximizer's variables.
        min_constraints (Sequence[Expression]): the minimizer's constraints.
        max_constraints (Sequence[Expression]): the maximizer's constraints.
        parameters (Sequence[Expression]): variables whose values are given before solving.
        outputs (Mapping[str, Any] | None): output expressions, by name.
        options (MinmaxOptions): solver options.
        backend (str): ``"python"`` (dense numpy), ``"python-sparse"`` (numpy with a fixed
            sparsity pattern), ``"python-scipy"`` (SciPy sparse matrices; these three are the value
            formats in ``codegen.backends.python.VALUE_FORMATS``), ``"jax"`` (dense JAX arrays,
            float64; needs the extra ``pytenscalc[jax]``), ``"c"`` (scalarized C) or ``"c-blocks"``
            (C loop nests over blocks).
        classname (str): name of the class (and of the generated files).
        compiler (str | None): the C compiler, for the C backend; default the environment
            variable ``CC``, else ``"cc"``. The compiler used is part of the cache key.
        folder (str | Path | None): folder for the generated files, which are then neither looked
            up in the cache nor saved there; default an entry of the cache.
        cache (bool | str | Path): the cache folder, as in :func:`~pytenscalc.solvers.optimize`.

    Returns:
        type: the class (this function's body writes its code into ``folder``; its decorator
        loads it, see :func:`~pytenscalc.solvers.optimize.solver_generator`).
    """
    compiler = c_compiler(compiler, backend)
    folder = pedigrees.checkpoint(compiler=compiler).folder
    f = _scalar(objective, "objective")
    min_variables, max_variables = list(min_variables), list(max_variables)
    parameters = list(parameters)
    outputs = {name: as_expression(e) for name, e in (outputs or {}).items()}
    if not min_variables or not max_variables:
        raise ValueError("the minimizer and the maximizer need at least one variable each")
    code = start_code(backend, [min_variables, max_variables, parameters])
    output_expressions = list(outputs.values())

    parsed_min = parse_constraints(min_constraints, prefix="minimizer")
    parsed_max = parse_constraints(max_constraints, prefix="maximizer")
    refuse_matrix_inequalities(parsed_min, parsed_max, solver="minmax")
    check_structure(
        {"min_variables": min_variables, "max_variables": max_variables},
        {"min_constraints": list(min_constraints), "max_constraints": list(max_constraints)},
        [Player(f, ["min_variables", "max_variables"], ["min_constraints", "max_constraints"])],
    )
    Gu = pack_expressions(parsed_min.equalities)
    Fu = pack_expressions(parsed_min.inequalities)
    Gd = pack_expressions(parsed_max.equalities)
    Fd = pack_expressions(parsed_max.inequalities)

    # pack the primal variables
    expressions: list[Any] = [f, output_expressions, Fu, Gu, Fd, Gd]
    u = pack_variables(min_variables, "u__", expressions)
    d = pack_variables(max_variables, "d__", expressions)
    f, output_expressions, Fu, Gu, Fd, Gd = expressions
    for v in (u, d):
        code.declare_set(v, f"_set_{v.name.rstrip('_')}")
    code.declare_copy(
        [u, d], [pack_expressions(min_variables), pack_expressions(max_variables)], "_init_primal"
    )

    # dual variables
    duals = {
        "nuU": dual_vector(
            "nuU__", parsed_min.equalities, parsed_min.nu_placeholders, code, output_expressions
        ),
        "lambdaU": dual_vector(
            "lambdaU__",
            parsed_min.inequalities,
            parsed_min.lambda_placeholders,
            code,
            output_expressions,
        ),
        "nuD": dual_vector(
            "nuD__", parsed_max.equalities, parsed_max.nu_placeholders, code, output_expressions
        ),
        "lambdaD": dual_vector(
            "lambdaD__",
            parsed_max.inequalities,
            parsed_max.lambda_placeholders,
            code,
            output_expressions,
        ),
    }

    special = declare_minmax(code, f, (u, d), (Gu, Gd), (Fu, Fd), duals, options)
    output_expressions = unscale_duals(
        output_expressions, list(duals.values()), special["duals"], list(duals)
    )
    output_expressions = replace_placeholders(output_expressions, special)
    if output_expressions:
        code.declare_get(output_expressions, "_get_outputs")
    info = {
        "sizes": [int(special["nZ"]), int(special["nG"]), int(special["nF"])],
        "inertia_desired": [int(n) for n in special["inertia_desired"]],
        "blocks": {
            "u": u.size,
            "d": d.size,
            "Gu": Gu.size,
            "Gd": Gd.size,
            "Fu": Fu.size,
            "Fd": Fd.size,
        },
        "problem": describe(
            min_variables=min_variables, max_variables=max_variables, parameters=parameters
        ),
        "output_names": list(outputs),
        "doc": (
            f"Min-max solver generated by pytenscalc.minmax ({backend} backend): "
            f"{u.size} minimizer and {d.size} maximizer variables, {special['nG']} equality "
            f"constraints, {special['nF']} inequality constraints."
        ),
    }
    write_solver(code, backend, classname, Path(folder), "minmax", options, info, compiler)
