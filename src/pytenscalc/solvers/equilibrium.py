"""Front end of the solver for Nash equilibria with latent variables (port of
``class2equilibriumLatentCS.m``).

Example (a zero-sum matrix game in mixed policies)::

    import pytenscalc as tc

    A = tc.variable("A", 5, 3)
    u = tc.variable("u", 5)
    d = tc.variable("d", 3)
    J = u @ A @ d
    Solver = tc.equilibrium(
        objective1=J,
        objective2=-J,
        variables1=[u],
        variables2=[d],
        constraints1=[tc.sum(u) == 1, u >= 0],
        constraints2=[tc.sum(d) == 1, d >= 0],
        parameters=[A],
        outputs={"u": u, "d": d, "J": J},
    )
    solver = Solver()
    solver.set_A(A0)
    solver.set_u(np.full(5, 1 / 5))
    solver.set_d(np.full(3, 1 / 3))
    result = solver.solve()
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pedigrees

from ..symbolic.constructors import as_expression, zeros
from ..symbolic.node import Expression
from .equilibrium_build import declare_equilibrium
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
from .options import EquilibriumOptions
from .problem import pack_expressions, pack_variables, parse_constraints


class EquilibriumMixin(OptimizerMixin):
    """Methods added to the generated class of :func:`equilibrium` (``solve`` runs the loop of
    ``ipmPDeq_CSsolver.m``)."""

    variant: str = "equilibrium"


@solver_generator("equilibrium", EquilibriumMixin)
def equilibrium(
    objective1: Any,
    objective2: Any,
    variables1: Sequence[Expression],
    variables2: Sequence[Expression],
    constraints1: Sequence[Expression] = (),
    constraints2: Sequence[Expression] = (),
    latent_variables: Sequence[Expression] = (),
    latent_constraints: Sequence[Expression] = (),
    parameters: Sequence[Expression] = (),
    outputs: Mapping[str, Any] | None = None,
    options: EquilibriumOptions = EquilibriumOptions(),
    backend: str = "python",
    classname: str = "Equilibrium",
    compiler: str | None = None,
    folder: str | Path | None = None,
    cache: bool | str | Path = True,
) -> None:
    """Generate a solver class for a Nash equilibrium (``class2equilibriumLatentCS``), or load it
    from the cache when it was generated before.

    Player 1 minimizes ``objective1`` over ``variables1`` subject to ``constraints1``, and
    player 2 minimizes ``objective2`` over ``variables2`` subject to ``constraints2``; both are
    subject to the equalities ``latent_constraints``, which define the latent variables (they need
    as many entries as the latent variables have).

    Instances of the class have ``set_<name>`` for each parameter and each variable (its initial
    value), ``solve`` and ``get_outputs``, as those of :func:`~pytenscalc.solvers.optimize`.
    Output expressions may use the placeholders ``P1lambda1_``, ``P1nu1_``, ``P2lambda1_``,
    ``P2nu1_``, ... (duals of the constraints of each player, in order), ``P1xnu1_``,
    ``P2xnu1_``, ... (duals of the latent constraints), ``mu_``, ``Hess_`` (Newton matrix),
    ``Lf_ux_``, ``Lg_dx_`` (gradients of the Lagrangians), ``Lf_uxux_``, ``Lg_dxdx_``, ``b_``,
    ``dx_``, ``addEye2Hessian1_`` and ``addEye2Hessian2_``.

    Args:
        objective1 (Any): scalar cost of player 1.
        objective2 (Any): scalar cost of player 2.
        variables1 (Sequence[Expression]): variables of player 1.
        variables2 (Sequence[Expression]): variables of player 2.
        constraints1 (Sequence[Expression]): constraints of player 1.
        constraints2 (Sequence[Expression]): constraints of player 2.
        latent_variables (Sequence[Expression]): latent variables.
        latent_constraints (Sequence[Expression]): equalities defining the latent variables.
        parameters (Sequence[Expression]): variables whose values are given before solving.
        outputs (Mapping[str, Any] | None): output expressions, by name.
        options (EquilibriumOptions): solver options.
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
    f = _scalar(objective1, "objective of player 1")
    g = _scalar(objective2, "objective of player 2")
    variables1, variables2 = list(variables1), list(variables2)
    latent_variables = list(latent_variables)
    latent_constraints = list(latent_constraints)
    parameters = list(parameters)
    outputs = {name: as_expression(e) for name, e in (outputs or {}).items()}
    if not variables1 or not variables2:
        raise ValueError("each player needs at least one variable")
    code = start_code(backend, [variables1, variables2, latent_variables, parameters])
    output_expressions = list(outputs.values())

    parsed1 = parse_constraints(constraints1, prefix="P1")
    parsed2 = parse_constraints(constraints2, prefix="P2")
    parsed_latent1 = parse_constraints(latent_constraints, prefix="P1x")
    parsed_latent2 = parse_constraints(latent_constraints, prefix="P2x")
    if parsed_latent1.inequalities:
        raise ValueError("latent constraints cannot be inequalities")
    Gu = pack_expressions(parsed1.equalities)
    Fu = pack_expressions(parsed1.inequalities)
    Gd = pack_expressions(parsed2.equalities)
    Fd = pack_expressions(parsed2.inequalities)
    H = pack_expressions(parsed_latent1.equalities)

    # pack the primal variables
    expressions: list[Any] = [f, g, output_expressions, Fu, Gu, Fd, Gd, H]
    u = pack_variables(variables1, "u__", expressions)
    d = pack_variables(variables2, "d__", expressions)
    x = pack_variables(latent_variables, "x__", expressions) if latent_variables else zeros(0)
    f, g, output_expressions, Fu, Gu, Fd, Gd, H = expressions
    if H.size != x.size:
        raise ValueError(
            f"the latent constraints have {H.size} entries and the latent variables {x.size}: "
            "they must match so that the latent variables are uniquely defined"
        )
    primal = [v for v in (u, d, x) if v.size > 0]
    initial = [pack_expressions(group) for group in (variables1, variables2, latent_variables)]
    for v in primal:
        code.declare_set(v, f"_set_{v.name.rstrip('_')}")
    code.declare_copy(primal, [i for i in initial if i.size > 0], "_init_primal")

    # dual variables
    duals = {
        "P1nu": dual_vector(
            "P1nu__", parsed1.equalities, parsed1.nu_placeholders, code, output_expressions
        ),
        "P1lambda": dual_vector(
            "P1lambda__",
            parsed1.inequalities,
            parsed1.lambda_placeholders,
            code,
            output_expressions,
        ),
        "P2nu": dual_vector(
            "P2nu__", parsed2.equalities, parsed2.nu_placeholders, code, output_expressions
        ),
        "P2lambda": dual_vector(
            "P2lambda__",
            parsed2.inequalities,
            parsed2.lambda_placeholders,
            code,
            output_expressions,
        ),
        "P1xnu": dual_vector(
            "P1xnu__",
            parsed_latent1.equalities,
            parsed_latent1.nu_placeholders,
            code,
            output_expressions,
        ),
        "P2xnu": dual_vector(
            "P2xnu__",
            parsed_latent2.equalities,
            parsed_latent2.nu_placeholders,
            code,
            output_expressions,
        ),
    }

    special = declare_equilibrium(code, (f, g), (u, d, x), (Gu, Gd, H), (Fu, Fd), duals, options)
    output_expressions = unscale_duals(
        output_expressions, list(duals.values()), special["duals"], list(duals)
    )
    output_expressions = replace_placeholders(output_expressions, special)
    if output_expressions:
        code.declare_get(output_expressions, "_get_outputs")
    info = {
        "sizes": [int(special["nZ"]), int(special["nG"]), int(special["nF"])],
        "blocks": {
            "u": u.size,
            "d": d.size,
            "x": x.size,
            "Gu": Gu.size,
            "Gd": Gd.size,
            "Fu": Fu.size,
            "Fd": Fd.size,
        },
        "problem": describe(
            variables1=variables1,
            variables2=variables2,
            latent_variables=latent_variables,
            parameters=parameters,
        ),
        "output_names": list(outputs),
        "doc": (
            f"Equilibrium solver generated by pytenscalc.equilibrium ({backend} backend): "
            f"{u.size} + {d.size} variables of players 1 and 2, {x.size} latent variables, "
            f"{special['nG']} equality constraints, {special['nF']} inequality constraints."
        ),
    }
    write_solver(code, backend, classname, Path(folder), "equilibrium", options, info, compiler)
