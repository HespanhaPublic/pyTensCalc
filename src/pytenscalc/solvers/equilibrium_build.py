"""Symbolic part of the interior-point method for Nash equilibria with latent variables (port of
``ipmPDeqlat_CS.m``, path ``smallerNewtonMatrix=false``).

Player 1 minimizes ``f(u, d, x)`` over ``u`` and ``x``, subject to ``Gu = 0``, ``Fu >= 0`` and
``H = 0``; player 2 minimizes ``g(u, d, x)`` over ``d`` and ``x``, subject to ``Gd = 0``,
``Fd >= 0`` and ``H = 0``. The latent variables ``x`` are defined by ``H(u, d, x) = 0`` (as many
equations as latent variables). With the Lagrangians::

    Lf = f - P1lambda'Fu + P1nu'Gu + P1xnu'H
    Lg = g - P2lambda'Fd + P2nu'Gd + P2xnu'H

the Newton system for ``z = (u, d, x)``, ``nu = (P1nu, P1xnu, P2nu, P2xnu)`` and
``lambda = (P1lambda, P2lambda)`` is::

    [ Lf_u_z  Lf_u_nu  Lf_u_lambda ]            [ -Lf_u             ]
    [ Lg_d_z  Lg_d_nu  Lg_d_lambda ]   [dz     ]  [ -Lg_d             ]
    [ Lf_x_z  Lf_x_nu  Lf_x_lambda ]   [dnu    ] = [ -Lf_x             ]
    [ Lg_x_z  Lg_x_nu  Lg_x_lambda ]   [dlambda]  [ -Lg_x             ]
    [ G_z     0        0           ]            [ -G                ]
    [ F_z     0        diag(F/lambda) ]         [ -F + mu / lambda  ]

with ``G = (Gu, Gd, H)`` and ``F = (Fu, Fd)``. The matrix is not symmetric: it is factored with LU,
or the normal equations are factored with LDL (``factorization="normal_equations"``). With LU, small pivots can be perturbed
and the direction refined (``lu_pivot_threshold``, ``lu_refinement_steps``,
``lu_refinement_tolerance``; not in TensCalc). The direction is the variable ``dx__``: the solver's
loop computes it (``_compute_direction``) and, while its residual relative to the right-hand side
(``_get_relative_direction_error``) is above ``lu_refinement_tolerance``, refines it
(``_refine_direction``), at most ``lu_refinement_steps`` times. The update of ``lambda`` is
additive. With ``affine_step=True``, an affine direction (the same system with ``mu = 0``) comes
first: the solver loop sets ``mu`` from the gap it would reach, and the last block of the
right-hand side of the combined direction subtracts Mehrotra's correction
``(F_z dz_a) dlambda_a / lambda``.

Matrix inequalities (not in TensCalc's solvers) use the HKM direction of
:mod:`pytenscalc.solvers.ipm_build`, for each player as in an optimization, since each player
minimizes its own cost: player 1's ``M(z)`` positive definite adds ``-tr(Lambda M)`` to ``Lf``, its
``K`` (``K_ij = tr(M_i inv(M) M_j Lambda)``, ``i`` over player 1's variables ``(u, x)``, ``j`` over
``z``) to the rows of ``Lf_u`` and ``Lf_x``, and ``mu g - tr(Lambda M_i)`` to their right-hand
side; player 2's do the same in the rows of ``Lg_d`` and ``Lg_x``. The Newton matrix keeps its
size. The gap adds ``tr(Lambda M)``, the line search tests the smallest pivots of the LDL
factorizations of ``M`` and ``Lambda`` (the duals take the primal step with ``same_step=True``;
with ``False``, the loop halves their own step until the pivots of ``Lambda`` are positive,
``_get_min_dual_matrices``), and with ``affine_step=True`` the affine direction is the HKM
direction with ``mu = 0`` and
Mehrotra's correction ``C = sym(inv(M) dM_a dLambda_a)`` enters the step of ``Lambda`` as ``-C``
and the right-hand side of the player's rows as ``-tr(C M_i)``.

A zero-sum game (``g = -f``) is solved faster by :func:`~pytenscalc.solvers.minmax_solver.minmax`, whose
Newton matrix is symmetric; :func:`~pytenscalc.solvers.equilibrium_solver.equilibrium` warns for one.
"""

from __future__ import annotations

from typing import Any

from ..codegen.core.computation import Computation
from ..symbolic.arithmetic import largest_step, maximum, norminf, tensor_sum
from ..symbolic.componentwise import abs as tc_abs
from ..symbolic.constructors import constant, eye, ones, variable, zeros
from ..symbolic.gradient import gradient
from ..symbolic.linalg import ldl, lu, solve
from ..symbolic.node import Expression
from ..symbolic.shaping import concatenate, diag, repmat, reshape
from ..symbolic.substitute import substitute_all
from ..symbolic.tprod import tprod
from .ipm_build import (
    NO_STEP_LIMIT,
    direction_error,
    hkm_dual_step,
    hkm_newton_terms,
    newton_operand,
    newton_solve,
    smallest_inequality,
)
from .options import TINY, EquilibriumOptions


def _stack(pieces: list[Expression], axis: int = 0) -> Expression:
    """Concatenation of the pieces of nonzero size."""
    kept = [p for p in pieces if p.shape[axis] > 0]
    return kept[0] if len(kept) == 1 else concatenate(kept, axis=axis)


def _jacobian(expression: Expression, variables: list[Expression]) -> Expression:
    """Derivative of a vector with respect to several vector variables, side by side
    (``gradientVector``)."""
    return _stack([gradient(expression, v) for v in variables if v.size > 0], axis=1)


def declare_equilibrium(
    code: Computation,
    objectives: tuple[Expression, Expression],
    primal: tuple[Expression, Expression, Expression],
    equalities: tuple[Expression, Expression, Expression],
    inequalities: tuple[Expression, Expression],
    duals: dict[str, Expression],
    options: EquilibriumOptions,
    matrix_inequalities: tuple[list[Expression], list[Expression]] = ([], []),
) -> dict[str, Any]:
    """Declare the computations of the equilibrium method (``ipmPDeqlat_CS.m``).

    Args:
        code (Computation): where the declarations go; the sets of the primal and dual vectors must
            already be declared when they are not empty.
        objectives (tuple[Expression, Expression]): the costs ``f`` and ``g`` of the players.
        primal (tuple[Expression, Expression, Expression]): vectors ``u``, ``d`` and ``x`` of the
            variables of player 1, player 2 and the latent variables (``x`` may have size 0).
        equalities (tuple[Expression, Expression, Expression]): vectors ``Gu``, ``Gd`` and ``H``.
        inequalities (tuple[Expression, Expression]): vectors ``Fu`` and ``Fd``.
        duals (dict[str, Expression]): vectors ``P1nu``, ``P1xnu``, ``P1lambda``, ``P2nu``,
            ``P2xnu`` and ``P2lambda`` (variables, or size 0 for absent constraints).
        options (EquilibriumOptions): the options.
        matrix_inequalities (tuple[list[Expression], list[Expression]]): square matrices whose
            symmetric parts must be positive definite, of player 1 and of player 2 (functions of
            ``u``, ``d`` and ``x``); see the module's docstring.

    Returns:
        dict[str, Any]: the expressions that output expressions may use, by TensCalc's name
        without the trailing ``_`` (the dual matrices as ``P1Lambda1``, ..., ``P2Lambda1``,
        ...), and the sizes ``nZ``, ``nG``, ``nF`` and ``nM`` (the sum of the sizes of the matrix
        inequalities).
    """
    f, g = objectives
    u, d, x = primal
    Gu, Gd, H = equalities
    Fu, Fd = inequalities
    P1nu, P1xnu, P1lambda = duals["P1nu"], duals["P1xnu"], duals["P1lambda"]
    P2nu, P2xnu, P2lambda = duals["P2nu"], duals["P2xnu"], duals["P2lambda"]
    nU, nD, nX = u.size, d.size, x.size
    nZ = nU + nD + nX
    nGu, nGd, nH = Gu.size, Gd.size, H.size
    nFu, nFd = Fu.size, Fd.size
    nG, nF = nGu + nGd + nH, nFu + nFd
    # the symmetric parts, which are positive definite when x'Mx > 0 for every x != 0
    M1 = [(m + m.T) / 2 for m in matrix_inequalities[0]]
    M2 = [(m + m.T) / 2 for m in matrix_inequalities[1]]
    M = M1 + M2
    nM = sum(m.shape[0] for m in M)
    # duals of the matrix inequalities
    duals_M1: list[Expression] = []
    duals_M2: list[Expression] = []
    for matrices, matrix_duals, player in ((M1, duals_M1, 1), (M2, duals_M2, 2)):
        for k, m in enumerate(matrices):
            dual = variable(f"P{player}Lambda{k + 1}__", m.shape)
            code.declare_set(dual, f"_set_P{player}Lambda{k + 1}")
            matrix_duals.append(dual)
    duals_M = duals_M1 + duals_M2
    out: dict[str, Any] = {}
    if nF + nM > 0:
        # read before the scaling and the dual start, which divide by the inequalities
        code.declare_get(
            smallest_inequality(_stack([Fu, Fd]) if nF > 0 else zeros(0), M),
            "_get_min_inequality_unscaled",
        )

    # scaling: the solver works on scale_cost times the costs and scale_inequalities times Fu, Fd
    scale_inequalities = {"U": ones(nFu), "D": ones(nFd)}
    scale_cost: Expression = ones(())
    if options.scale_inequalities and nF > 0:
        destinations, sources = [], []
        if nFu > 0:
            sources.append(tc_abs(1 / Fu))
            destinations.append(variable("scale4IneqU__", Fu.shape))
            scale_inequalities["U"] = destinations[-1]
            Fu = destinations[-1] * Fu
        if nFd > 0:
            sources.append(tc_abs(1 / Fd))
            destinations.append(variable("scale4IneqD__", Fd.shape))
            scale_inequalities["D"] = destinations[-1]
            Fd = destinations[-1] * Fd
        for destination in destinations:
            code.declare_set(destination, f"_set_{destination.name.rstrip('_')}")
        code.declare_copy(destinations, sources, "_scale_inequalities")
    if options.scale_cost > 0:
        scale_cost = variable("scale4Cost__")
        code.declare_set(scale_cost, "_set_scale_cost")
        code.declare_copy(scale_cost, tc_abs(options.scale_cost / f), "_scale_cost")
        f = scale_cost * f
        g = scale_cost * g
        code.declare_get(scale_cost, "_get_scale_cost")
    code.declare_get([f, g], "_get_costs")

    F = _stack([Fu, Fd]) if nF > 0 else zeros(0)
    lambda_ = _stack([P1lambda, P2lambda]) if nF > 0 else zeros(0)
    G = _stack([Gu, Gd, H])

    gap_M: Expression = zeros(())
    for m, dual in zip(M, duals_M):
        gap_M = gap_M + tensor_sum(dual * m)  # tr(Lambda M), both symmetric
    if nF + nM > 0:
        mu = variable("mu__")
        code.declare_set(mu, "_set_mu")
        mu_ones = repmat(reshape(mu, (1,)), (nF,)) if nF > 0 else zeros(0)
        gap = tensor_sum(lambda_ * F) + gap_M if nF > 0 else gap_M
        code.declare_get(
            [gap, smallest_inequality(F, M), smallest_inequality(lambda_, duals_M)],
            "_get_gap_min_inequality_min_dual",
        )
        if nF == 0 and options.scale_inequalities:
            # the loop calls it; the matrix inequalities are not scaled
            code.declare_copy(mu, mu, "_scale_inequalities")
    else:
        mu = zeros(())
    # the barrier problem of the scaled problem is that of the original with mu / scale_cost
    out["mu"] = mu / scale_cost
    # duals of the problem as written; the solver's own are those of the scaled problem
    out["duals"] = {
        name: duals[name] / scale_cost
        if scale is None
        else scale_inequalities[scale] * duals[name] / scale_cost
        for name, scale in {
            "P1nu": None,
            "P1xnu": None,
            "P2nu": None,
            "P2xnu": None,
            "P1lambda": "U",
            "P2lambda": "D",
        }.items()
        if duals[name].size > 0
    }
    for player, matrix_duals in ((1, duals_M1), (2, duals_M2)):
        for k, dual in enumerate(matrix_duals):
            out[f"P{player}Lambda{k + 1}"] = dual / scale_cost
    if nG > 0:
        code.declare_get(norminf(G), "_get_norminf_equalities")

    # initialization of the duals
    destinations, sources = [], []
    for dual in (P1nu, P2nu, P1xnu, P2xnu):
        if dual.size > 0:
            destinations.append(dual)
            sources.append(ones(dual.size))
    if destinations:
        code.declare_copy(destinations, sources, "_init_dual_equalities")
    if nF + nM > 0:
        destinations, sources = [], []
        if nFu > 0:
            destinations.append(P1lambda)
            sources.append(mu * ones(nFu) / Fu)
        if nFd > 0:
            destinations.append(P2lambda)
            sources.append(mu * ones(nFd) / Fd)
        # Lambda = mu inv(M)
        for m, dual in zip(M, duals_M):
            destinations.append(dual)
            sources.append(solve(ldl(m), mu * eye(*m.shape)))
        code.declare_copy(destinations, sources, "_init_dual_inequalities")

    # Lagrangians
    Lf, Lg = f, g
    if nFu > 0:
        Lf = Lf - tensor_sum(P1lambda * Fu)
    if nFd > 0:
        Lg = Lg - tensor_sum(P2lambda * Fd)
    if nGu > 0:
        Lf = Lf + tensor_sum(P1nu * Gu)
    if nGd > 0:
        Lg = Lg + tensor_sum(P2nu * Gd)
    if nH > 0:
        Lf = Lf + tensor_sum(P1xnu * H)
        Lg = Lg + tensor_sum(P2xnu * H)
    for m, dual in zip(M1, duals_M1):
        Lf = Lf - tensor_sum(dual * m)
    for m, dual in zip(M2, duals_M2):
        Lg = Lg - tensor_sum(dual * m)

    alpha_primal = variable("alphaPrimal__")
    alpha_dual_eq = variable("alphaDualEq__")
    alpha_dual_ineq = variable("alphaDualIneq__")
    code.declare_set(alpha_primal, "_set_alpha_primal")
    code.declare_set(alpha_dual_eq, "_set_alpha_dual_equalities")
    code.declare_set(alpha_dual_ineq, "_set_alpha_dual_inequalities")
    # the weight of Mehrotra's correction (option weight_correction): the affine step
    weight: Expression | None = None
    if options.weight_correction and options.affine_step:
        weight = variable("correctionWeight__")
        code.declare_set(weight, "_set_correction_weight")

    # first derivatives
    Lf_u = gradient(Lf, u)
    Lg_d = gradient(Lg, d)
    gradients = [Lf_u, Lg_d]
    if nX > 0:
        Lf_x = gradient(Lf, x)
        Lg_x = gradient(Lg, x)
        gradients += [Lf_x, Lg_x]
    norm = norminf(gradients[0])
    for other in gradients[1:]:
        norm = norm + norminf(other)
    code.declare_get(norm, "_get_norminf_gradient")
    # of the problem as written: the Lagrangians of the scaled problem are scale_cost times those
    out["Lf_ux"] = (_stack([Lf_u, Lf_x]) if nX > 0 else Lf_u) / scale_cost
    out["Lg_dx"] = (_stack([Lg_d, Lg_x]) if nX > 0 else Lg_d) / scale_cost
    out["Lf_uxux"] = _jacobian(out["Lf_ux"], [u, x])
    out["Lg_dxdx"] = _jacobian(out["Lg_dx"], [d, x])

    # Newton matrix
    z_list = [u, d, x]
    nu_list = [P1nu, P1xnu, P2nu, P2xnu]
    lambda_list = [P1lambda, P2lambda]
    nNu = sum(v.size for v in nu_list)
    # the entries of z in each row block of the gradients (Lf_u, Lg_d, Lf_x, Lg_x) and the player
    # whose Lagrangian it is
    row_ranges = [((0, nU), 1), ((nU, nU + nD), 2)]
    if nX > 0:
        row_ranges += [((nU + nD, nZ), 1), ((nU + nD, nZ), 2)]
    # HKM terms of the matrix inequalities (module's docstring), added to the rows of their player
    z_blocks = [zeros(r[1] - r[0], nZ) for r, _ in row_ranges]
    right_blocks = [-r for r in gradients]
    affine_right_blocks = [-r for r in gradients]  # with mu = 0, for the affine direction
    matrix_steps: list[tuple[Expression, Expression, Expression, Expression, int]] = []
    for player, matrices, matrix_duals in ((1, M1, duals_M1), (2, M2, duals_M2)):
        for m, dual in zip(matrices, matrix_duals):
            factor_m = ldl(m)
            m_z = _stack([gradient(m, v) for v in z_list if v.size > 0], axis=2)  # (n, n, nZ)
            coupling, trace_inv, trace_dual = hkm_newton_terms(factor_m, m_z, dual)
            for k, ((first, last), owner) in enumerate(row_ranges):
                if owner == player:
                    z_blocks[k] = z_blocks[k] + coupling[first:last, :]
                    right_blocks[k] = right_blocks[k] + (
                        mu * trace_inv[first:last] - trace_dual[first:last]
                    )
                    affine_right_blocks[k] = affine_right_blocks[k] - trace_dual[first:last]
            matrix_steps.append((m, dual, factor_m, m_z, player))
    rows = []
    for k, row in enumerate(gradients):
        blocks = [_jacobian(row, z_list) + z_blocks[k] if nM > 0 else _jacobian(row, z_list)]
        if nNu > 0:
            blocks.append(_jacobian(row, nu_list))
        if nF > 0:
            blocks.append(_jacobian(row, lambda_list))
        rows.append(_stack(blocks, axis=1))
    G_z = _jacobian(G, z_list) if nG > 0 else None
    F_z = _jacobian(F, z_list) if nF > 0 else None
    if nG > 0:
        blocks = [G_z]
        if nNu > 0:
            blocks.append(zeros(nG, nNu))
        if nF > 0:
            blocks.append(zeros(nG, nF))
        rows.append(_stack(blocks, axis=1))
    if nF > 0:
        blocks = [F_z]
        if nNu > 0:
            blocks.append(zeros(nF, nNu))
        blocks.append(diag(F / lambda_))
        rows.append(_stack(blocks, axis=1))
    newton_matrix = _stack(rows)
    if newton_matrix.shape[0] != newton_matrix.shape[1]:
        raise ValueError(
            f"the Newton matrix is not square ({newton_matrix.shape}): the latent constraints "
            "must have as many entries as the latent variables"
        )
    out["Hess"] = newton_matrix
    pieces = list(right_blocks)
    if nG > 0:
        pieces.append(-G)
    if nF > 0:
        pieces.append(-F + mu_ones / lambda_)
    jacobian = newton_matrix

    def right_side(blocks: list[Expression]) -> Expression:
        # the right-hand side of the system that is factored (of the normal equations with LDL)
        stacked = _stack(blocks)
        return jacobian.T @ stacked if options.factorization == "normal_equations" else stacked

    if options.factorization == "normal_equations":
        newton_matrix = jacobian.T @ jacobian
        factor = ldl(newton_operand(newton_matrix, options))
    else:
        factor = lu(
            newton_operand(newton_matrix, options),
            options.threshold(options.lu_pivot_threshold),
            options.threshold(options.stage_lu_pivot_threshold),
        )
    corrections: list[Expression] = []  # Mehrotra's corrections of the dual matrices' steps
    if nF + nM > 0 and options.affine_step:
        # affine direction: the Newton direction with mu = 0 (ipmPDeqlat_CS.m; for the matrix
        # inequalities, the HKM direction with mu = 0)
        n_rows = len(gradients)
        affine_pieces = affine_right_blocks + pieces[n_rows : len(pieces) - (nF > 0)]
        if nF > 0:
            affine_pieces.append(-F)
        dx_affine = newton_solve(factor, right_side(affine_pieces), options)
        dz_affine = dx_affine[:nZ]
        replacements = [
            (u, u + alpha_primal * dz_affine[:nU]),
            (d, d + alpha_primal * dz_affine[nU : nU + nD]),
        ]
        if nX > 0:
            replacements.append((x, x + alpha_primal * dz_affine[nU + nD :]))
        max_alphas_affine: list[Expression] = [constant(NO_STEP_LIMIT), constant(NO_STEP_LIMIT)]
        new_F_affine: Expression = zeros(0)
        new_gap_affine: Expression = zeros(())
        if nF > 0:
            dlambda_affine = dx_affine[nZ + nNu :]
            new_F_affine = substitute_all(F, replacements)
            max_alphas_affine = [
                largest_step(F, F_z @ dz_affine),
                largest_step(lambda_, dlambda_affine),
            ]
            new_gap_affine = tensor_sum(new_F_affine * (lambda_ + alpha_dual_ineq * dlambda_affine))
            # Mehrotra's correction: the product of the affine changes of F and lambda
            mehrotra = (F_z @ dz_affine) * dlambda_affine / lambda_
            pieces[-1] = pieces[-1] - (mehrotra if weight is None else weight * mehrotra)
        new_matrices_affine: list[Expression] = []
        for m, dual, factor_m, m_z, player in matrix_steps:
            ddual_affine, inv_m_dm = hkm_dual_step(factor_m, m_z, dual, dz_affine, None)
            new_m = substitute_all(m, replacements)
            new_gap_affine = new_gap_affine + tensor_sum(
                new_m * (dual + alpha_dual_ineq * ddual_affine)
            )
            # the duals take the primal step (same_step), as in the combined step
            new_matrices_affine += [new_m, dual + alpha_primal * ddual_affine]
            # Mehrotra's correction C = sym(inv(M) dM dLambda), of the affine changes; it enters
            # the step of the dual as -C and the right side of the player's rows as -tr(C M_i)
            correction = inv_m_dm @ ddual_affine
            correction = (correction + correction.T) / 2
            if weight is not None:
                correction = weight * correction
            trace_correction = tprod(correction, (-1, -2), m_z, (-1, -2, 1))  # shape: (nZ,)
            for k, ((first, last), owner) in enumerate(row_ranges):
                if owner == player:
                    pieces[k] = pieces[k] - trace_correction[first:last]
            corrections.append(correction)
        code.declare_get(max_alphas_affine, "_get_max_alphas_affine")
        code.declare_get(
            smallest_inequality(new_F_affine, new_matrices_affine), "_get_min_inequality_affine"
        )
        # rho: the gap after the affine step relative to the current gap;
        # sigma = rho ** affine_exponent
        code.declare_get(new_gap_affine / gap, "_get_rho")
    right = right_side(pieces)
    # the direction is a variable, so that the solver's loop decides when to refine it
    dx = variable("dx__", newton_matrix.shape[0])
    code.declare_copy(dx, newton_solve(factor, right, options), "_compute_direction")
    residual = right - newton_matrix @ dx
    if options.refines_direction:
        # one step of iterative refinement, with the same factors
        code.declare_copy(dx, dx + newton_solve(factor, residual, options), "_refine_direction")
        code.declare_get(
            norminf(residual) / maximum(norminf(right), TINY[options.precision]),
            "_get_relative_direction_error",
        )
    out["b"] = right
    out["dx"] = dx
    code.declare_get(
        direction_error(newton_matrix, dx, right, options)
        if options.relative_direction_error
        else norminf(residual),
        "_get_direction_error",
    )

    # update of the primal and dual variables
    dz = dx[:nZ]
    new_u = u + alpha_primal * dx[:nU]
    new_d = d + alpha_primal * dx[nU : nU + nD]
    destinations = [u, d]
    sources = [new_u, new_d]
    if nX > 0:
        new_x = x + alpha_primal * dx[nU + nD : nZ]
        destinations.append(x)
        sources.append(new_x)
    start = nZ
    for dual in nu_list:
        if dual.size > 0:
            destinations.append(dual)
            sources.append(dual + alpha_dual_eq * dx[start : start + dual.size])
            start += dual.size
    if nF > 0:
        dlambda = dx[nZ + nNu :]
        new_lambda = lambda_ + alpha_dual_ineq * dlambda
        if nFu > 0:
            destinations.append(P1lambda)
            sources.append(new_lambda[:nFu])
        if nFd > 0:
            destinations.append(P2lambda)
            sources.append(new_lambda[nFu:])
        code.declare_get(
            [largest_step(F, F_z @ dz), largest_step(lambda_, dlambda)], "_get_max_alphas"
        )
    elif nM > 0:
        # no closed form for the matrix inequalities: the line search halves the step
        code.declare_get([constant(NO_STEP_LIMIT), constant(NO_STEP_LIMIT)], "_get_max_alphas")
    # at once: new_u, new_d and new_x depend on u, d and x through the Newton direction
    replacements = [(u, new_u), (d, new_d)]
    if nX > 0:
        replacements.append((x, new_x))
    new_matrices: list[Expression] = []
    new_duals: list[Expression] = []
    for k, (m, dual, factor_m, m_z, _) in enumerate(matrix_steps):
        ddual, _ = hkm_dual_step(factor_m, m_z, dual, dz, mu)
        if corrections:
            ddual = ddual - corrections[k]
        destinations.append(dual)
        sources.append(dual + alpha_dual_ineq * ddual)
        new_matrices.append(substitute_all(m, replacements))
        if options.same_step:  # the duals take the primal step
            new_matrices.append(dual + alpha_primal * ddual)
        else:  # their own step, searched by the loop (_get_min_dual_matrices)
            new_duals.append(dual + alpha_dual_ineq * ddual)
    if nF + nM > 0:
        new_F = substitute_all(F, replacements) if nF > 0 else zeros(0)
        code.declare_get(smallest_inequality(new_F, new_matrices), "_get_min_inequality")
    if new_duals:
        code.declare_get(smallest_inequality(zeros(0), new_duals), "_get_min_dual_matrices")
    code.declare_copy(destinations, sources, "_update_primal_dual")

    out.update(nZ=nZ, nG=nG, nF=nF, nM=nM)
    return out
