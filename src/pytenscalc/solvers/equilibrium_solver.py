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

import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pedigrees

from ..symbolic.constructors import as_expression, zeros
from ..symbolic.node import Expression
from .equilibrium_build import declare_equilibrium
from .optimize_solver import (
    OptimizerMixin,
    _scalar,
    c_compiler,
    describe,
    dual_vector,
    replace_placeholders,
    solver_generator,
    start_code,
    typical_inputs,
    unscale_duals,
    write_solver,
)
from .options import EquilibriumOptions
from .problem import (
    ParsedConstraints,
    pack_expressions,
    pack_variables,
    parse_constraints,
    variables_in,
)
from .progress import start_build
from .structure import Player, check_structure, reaches_latent


def is_zero_sum(
    objective1: Expression,
    objective2: Expression,
    parsed1: ParsedConstraints,
    parsed2: ParsedConstraints,
    variables1: Sequence[Expression],
    variables2: Sequence[Expression],
    latent_variables: Sequence[Expression],
    latent_equalities: Sequence[Expression] = (),
) -> int | None:
    """Whether a game is zero-sum in a form that :func:`~pytenscalc.solvers.minmax_solver.minmax` can
    solve, and the player to which the latent variables are attached there.

    Player 2's cost must be structurally minus player 1's (``objective2=-J`` with
    ``objective1=J``, or the reverse), and the latent variables are attached to one player, ``p``:
    the other player's constraints depend on neither player ``p``'s variables nor the latent
    variables, and player ``p``'s constraints depend neither on the other player's variables nor
    on the latent entries that those variables move through the latent equalities
    (:func:`~pytenscalc.solvers.structure.reaches_latent`). The equilibrium is then the saddle
    point of the min-max problem in which player ``p`` owns the latent variables and the latent
    equalities: the other player's view of the latent variables, through the latent equalities,
    differs from player ``p``'s only through player ``p``'s constraints, which those conditions
    rule out (for an MPC-MHE, by causality: the past outputs that the maximizer's noise bounds use
    do not depend on the future inputs). :func:`equilibrium` warns for such games, since the
    min-max solver factors its symmetric Newton matrix with LDL and is faster.

    Args:
        objective1 (Expression): cost of player 1.
        objective2 (Expression): cost of player 2.
        parsed1 (ParsedConstraints): constraints of player 1.
        parsed2 (ParsedConstraints): constraints of player 2.
        variables1 (Sequence[Expression]): variables of player 1.
        variables2 (Sequence[Expression]): variables of player 2.
        latent_variables (Sequence[Expression]): latent variables.
        latent_equalities (Sequence[Expression]): the expressions of the latent constraints,
            which must be zero.

    Returns:
        int | None: the player to which the latent variables are attached, 1 or 2 (1 when either
        would do, as when no constraint uses the latent variables), or None when the game does
        not qualify.
    """
    if not objective2.same_as(-objective1):
        return None
    latent = {v.name for v in latent_variables}
    players = [
        (parsed1, list(variables1), list(variables2)),
        (parsed2, list(variables2), list(variables1)),
    ]
    for p in (1, 2):
        attached, own, others = players[p - 1]
        other_parsed = players[2 - p][0]
        other_used = variables_in(
            other_parsed.equalities + other_parsed.inequalities + other_parsed.matrix_inequalities
        )
        if other_used.keys() & ({v.name for v in own} | latent):
            continue
        constraints = attached.equalities + attached.inequalities + attached.matrix_inequalities
        if variables_in(constraints).keys() & {v.name for v in others}:
            continue
        if variables_in(constraints).keys() & latent and reaches_latent(
            latent_equalities, latent_variables, others, own, constraints
        ):
            continue
        return p
    return None


class ZeroSumWarning(UserWarning):
    """Warning of :func:`equilibrium` for a zero-sum game, which
    :func:`~pytenscalc.solvers.minmax_solver.minmax` solves faster."""


def zero_sum_advice(
    variables1: Sequence[Expression],
    variables2: Sequence[Expression],
    latent_variables: Sequence[Expression],
    latent_player: int,
) -> str:
    """The message of :class:`ZeroSumWarning`: how to write a zero-sum game for
    :func:`~pytenscalc.solvers.minmax_solver.minmax`.

    Args:
        variables1 (Sequence[Expression]): variables of player 1.
        variables2 (Sequence[Expression]): variables of player 2.
        latent_variables (Sequence[Expression]): latent variables.
        latent_player (int): the player to which the latent variables are attached
            (:func:`is_zero_sum`).

    Returns:
        str: the message.
    """

    def names(variables: Sequence[Expression]) -> str:
        return "[" + ", ".join(v.name for v in variables) + "]"

    min_variables, max_variables = list(variables1), list(variables2)
    min_constraints, max_constraints = "constraints1", "constraints2"
    if latent_variables:
        if latent_player == 1:
            min_variables += latent_variables
            min_constraints += " + latent_constraints"
        else:
            max_variables += latent_variables
            max_constraints += " + latent_constraints"
    return (
        "the game is zero-sum (objective2 is minus objective1): tc.minmax solves it faster, "
        "factoring its symmetric Newton matrix with LDL, with no typical instance to choose (on "
        "the TensCalc paper's MPC-MHE, per Newton step: 1.6 to 2.2 times faster than LU, 19 "
        "times faster than LDL on W'W at N = 158). Write it as "
        f"tc.minmax(objective=objective1, min_variables={names(min_variables)}, "
        f"max_variables={names(max_variables)}, min_constraints={min_constraints}, "
        f"max_constraints={max_constraints}, ...)"
        + (
            f": the latent variables and their constraints go to player {latent_player}, "
            "whose constraints do not see how the other player moves them"
            if latent_variables
            else ""
        )
        + "."
    )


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
    typical_instance: Mapping[str, Any] | None = None,
) -> None:
    """Generate a solver class for a Nash equilibrium (``class2equilibriumLatentCS``), or load it
    from the cache when it was generated before.

    Player 1 minimizes ``objective1`` over ``variables1`` subject to ``constraints1``, and
    player 2 minimizes ``objective2`` over ``variables2`` subject to ``constraints2``; both are
    subject to the equalities ``latent_constraints``, which define the latent variables (they need
    as many entries as the latent variables have).

    Instances of the class have ``set_<name>`` for each parameter and each variable (its initial
    value), ``solve`` and ``get_outputs``, as those of :func:`~pytenscalc.solvers.optimize`.
    For a zero-sum game (:func:`is_zero_sum`), it warns (:class:`ZeroSumWarning`) and tells how to
    write the game for :func:`~pytenscalc.solvers.minmax_solver.minmax`, which is faster.

    Output expressions may use the placeholders ``P1lambda1_``, ``P1nu1_``, ``P2lambda1_``,
    ``P2nu1_``, ... (duals of the constraints of each player, in order), ``P1Lambda1_``,
    ``P2Lambda1_``, ... (dual matrices of the matrix inequalities of each player), ``P1xnu1_``,
    ``P2xnu1_``, ... (duals of the latent constraints), ``mu_``, ``Hess_`` (Newton matrix),
    ``Lf_ux_``, ``Lg_dx_`` (gradients of the Lagrangians), ``Lf_uxux_``, ``Lg_dxdx_``, ``b_``
    and ``dx_``.

    Args:
        objective1 (Any): scalar cost of player 1.
        objective2 (Any): scalar cost of player 2.
        variables1 (Sequence[Expression]): variables of player 1.
        variables2 (Sequence[Expression]): variables of player 2.
        constraints1 (Sequence[Expression]): constraints of player 1, built with ``==``, ``>=``
            and ``<=``, and matrix inequalities built with ``matrix_ge`` and ``matrix_le`` (a
            log-det barrier, not in TensCalc's solvers).
        constraints2 (Sequence[Expression]): constraints of player 2, of the same kinds.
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
        typical_instance (Mapping[str, Any] | None): on the backend ``"c"``, the values of the
            parameters and of the variables (a start, latent variables included), by name, of a
            typical instance: the pivot order of the LU of the Newton matrix comes from its value
            at the start of a solve from there (:func:`~pytenscalc.solvers.optimize_solver.
            typical_inputs`, with ``mu0 = 1``), instead of random values, whose order can grow
            the factors' entries by many orders of magnitude on the real matrices (not in
            TensCalc, whose ``sparsity_lu.m`` can read a saved matrix). Ignored on the other
            backends and with ``factorization="normal_equations"``, which factors with LDL. Part of the key of the
            cache.

    Returns:
        type: the class (this function's body writes its code into ``folder``; its decorator
        loads it, see :func:`~pytenscalc.solvers.optimize_solver.solver_generator`).
    """
    compiler = c_compiler(compiler, backend)
    folder = pedigrees.checkpoint(compiler=compiler).folder
    start_build(classname, backend, options)
    f = _scalar(objective1, "objective of player 1")
    g = _scalar(objective2, "objective of player 2")
    variables1, variables2 = list(variables1), list(variables2)
    latent_variables = list(latent_variables)
    latent_constraints = list(latent_constraints)
    parameters = list(parameters)
    outputs = {name: as_expression(e) for name, e in (outputs or {}).items()}
    if not variables1 or not variables2:
        raise ValueError("each player needs at least one variable")
    code = start_code(backend, [variables1, variables2, latent_variables, parameters], options)
    output_expressions = list(outputs.values())

    parsed1 = parse_constraints(constraints1, prefix="P1")
    parsed2 = parse_constraints(constraints2, prefix="P2")
    parsed_latent1 = parse_constraints(latent_constraints, prefix="P1x")
    parsed_latent2 = parse_constraints(latent_constraints, prefix="P2x")
    if parsed_latent1.inequalities or parsed_latent1.matrix_inequalities:
        raise ValueError("latent constraints cannot be inequalities")
    check_structure(
        {"variables1": variables1, "latent_variables": latent_variables, "variables2": variables2},
        {
            "constraints1": list(constraints1),
            "latent_constraints": latent_constraints,
            "constraints2": list(constraints2),
        },
        [
            Player(f, ["variables1", "latent_variables"], ["constraints1", "latent_constraints"]),
            Player(g, ["latent_variables", "variables2"], ["constraints2", "latent_constraints"]),
        ],
    )
    latent_player = is_zero_sum(
        f, g, parsed1, parsed2, variables1, variables2, latent_variables,
        parsed_latent1.equalities,
    )  # fmt: skip
    if latent_player is not None:
        warnings.warn(
            zero_sum_advice(variables1, variables2, latent_variables, latent_player),
            ZeroSumWarning,
            stacklevel=3,
        )
    Gu = pack_expressions(parsed1.equalities)
    Fu = pack_expressions(parsed1.inequalities)
    Gd = pack_expressions(parsed2.equalities)
    Fd = pack_expressions(parsed2.inequalities)
    H = pack_expressions(parsed_latent1.equalities)

    # pack the primal variables
    expressions: list[Any] = [
        f,
        g,
        output_expressions,
        Fu,
        Gu,
        Fd,
        Gd,
        H,
        parsed1.matrix_inequalities,
        parsed2.matrix_inequalities,
    ]
    u = pack_variables(variables1, "u__", expressions)
    d = pack_variables(variables2, "d__", expressions)
    x = pack_variables(latent_variables, "x__", expressions) if latent_variables else zeros(0)
    f, g, output_expressions, Fu, Gu, Fd, Gd, H, M1, M2 = expressions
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
    }
    for player, parsed_latent in ((1, parsed_latent1), (2, parsed_latent2)):
        name = f"P{player}xnu"
        duals[name] = dual_vector(
            f"{name}__",
            parsed_latent.equalities,
            parsed_latent.nu_placeholders,
            code,
            output_expressions,
        )

    special = declare_equilibrium(
        code, (f, g), (u, d, x), (Gu, Gd, H), (Fu, Fd), duals, options, (M1, M2)
    )
    output_expressions = unscale_duals(
        output_expressions, list(duals.values()), special["duals"], list(duals)
    )
    output_expressions = replace_placeholders(output_expressions, special)
    if output_expressions:
        code.declare_get(output_expressions, "_get_outputs")
    nM = int(special["nM"])
    info = {
        # the solver loop counts an n by n matrix inequality as n inequalities
        "sizes": [int(special["nZ"]), int(special["nG"]), int(special["nF"]) + nM],
        "matrix_inequalities": nM,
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
            f"{special['nG']} equality constraints, {special['nF']} inequality constraints"
            + (f", matrix inequalities of total size {nM}" if nM else "")
            + "."
        ),
    }
    typical = None
    if typical_instance is not None and backend == "c" and options.factorization == "lu":
        typical = typical_inputs(code, typical_instance, options)
    write_solver(
        code, backend, classname, Path(folder), "equilibrium", options, info, compiler, typical
    )
