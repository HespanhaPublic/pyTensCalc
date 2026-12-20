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
or the normal equations are factored with LDL (``use_ldl``). With LU, small pivots can be perturbed
and the direction refined (``lu_pivot_threshold``, ``lu_refinement_steps``,
``lu_refinement_tolerance``; not in TensCalc). The direction is the variable ``dx__``: the solver's
loop computes it (``_compute_direction``) and, while its residual relative to the right-hand side
(``_get_relative_direction_error``) is above ``lu_refinement_tolerance``, refines it
(``_refine_direction``), at most ``lu_refinement_steps`` times. The update of ``lambda`` is
additive. With ``skip_affine=False``, an affine direction (the same system with ``mu = 0``) comes
first: the solver loop sets ``mu`` from the gap it would reach, and the last block of the
right-hand side of the combined direction subtracts Mehrotra's correction
``(F_z dz_a) dlambda_a / lambda``.

A zero-sum game (``g = -f``) is solved faster by :func:`~pytenscalc.solvers.minmax.minmax`, whose
Newton matrix is symmetric; :func:`~pytenscalc.solvers.equilibrium.equilibrium` warns for one.
"""

from __future__ import annotations

from typing import Any

from ..codegen.core.csparse import CSparse
from ..symbolic.arithmetic import clp, maximum, norminf, tensor_min, tensor_sum
from ..symbolic.componentwise import abs as tc_abs
from ..symbolic.constructors import ones, variable, zeros
from ..symbolic.gradient import gradient
from ..symbolic.linalg import ldl, lu, mldivide
from ..symbolic.node import Expression
from ..symbolic.shaping import concatenate, diag, repmat, reshape
from ..symbolic.substitute import substitute_all
from .ipm_build import declare_affine_gets
from .options import EquilibriumOptions


def _stack(pieces: list[Expression], axis: int = 0) -> Expression:
    """Concatenation of the pieces of nonzero size."""
    kept = [p for p in pieces if p.shape[axis] > 0]
    return kept[0] if len(kept) == 1 else concatenate(kept, axis=axis)


# guards the relative error of the direction against a right-hand side of 0
TINY = 1e-300


def _jacobian(expression: Expression, variables: list[Expression]) -> Expression:
    """Derivative of a vector with respect to several vector variables, side by side
    (``gradientVector``)."""
    return _stack([gradient(expression, v) for v in variables if v.size > 0], axis=1)


def declare_equilibrium(
    code: CSparse,
    objectives: tuple[Expression, Expression],
    primal: tuple[Expression, Expression, Expression],
    equalities: tuple[Expression, Expression, Expression],
    inequalities: tuple[Expression, Expression],
    duals: dict[str, Expression],
    options: EquilibriumOptions,
) -> dict[str, Any]:
    """Declare the computations of the equilibrium method (``ipmPDeqlat_CS.m``).

    Args:
        code (CSparse): where the declarations go; the sets of the primal and dual vectors must
            already be declared when they are not empty.
        objectives (tuple[Expression, Expression]): the costs ``f`` and ``g`` of the players.
        primal (tuple[Expression, Expression, Expression]): vectors ``u``, ``d`` and ``x`` of the
            variables of player 1, player 2 and the latent variables (``x`` may have size 0).
        equalities (tuple[Expression, Expression, Expression]): vectors ``Gu``, ``Gd`` and ``H``.
        inequalities (tuple[Expression, Expression]): vectors ``Fu`` and ``Fd``.
        duals (dict[str, Expression]): vectors ``P1nu``, ``P1xnu``, ``P1lambda``, ``P2nu``,
            ``P2xnu`` and ``P2lambda`` (variables, or size 0 for absent constraints).
        options (EquilibriumOptions): the options.

    Returns:
        dict[str, Any]: the expressions that output expressions may use, by TensCalc's name
        without the trailing ``_``, and the sizes ``nZ``, ``nG``, ``nF``.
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
    out: dict[str, Any] = {}
    if nF > 0:
        # read before the scaling and the dual start, which divide by the inequalities
        code.declare_get(tensor_min(_stack([Fu, Fd])), "_get_min_inequality_unscaled")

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

    F = _stack([Fu, Fd])
    lambda_ = _stack([P1lambda, P2lambda])
    G = _stack([Gu, Gd, H])

    if nF > 0:
        mu = variable("mu__")
        code.declare_set(mu, "_set_mu")
        mu_ones = repmat(reshape(mu, (1,)), (nF,))
        gap = tensor_sum(lambda_ * F)
        code.declare_get(
            [gap, tensor_min(F), tensor_min(lambda_)], "_get_gap_min_inequality_min_dual"
        )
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
    if nF > 0:
        destinations, sources = [], []
        if nFu > 0:
            destinations.append(P1lambda)
            sources.append(mu * ones(nFu) / Fu)
        if nFd > 0:
            destinations.append(P2lambda)
            sources.append(mu * ones(nFd) / Fd)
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

    alpha_primal = variable("alphaPrimal__")
    alpha_dual_eq = variable("alphaDualEq__")
    alpha_dual_ineq = variable("alphaDualIneq__")
    code.declare_set(alpha_primal, "_set_alpha_primal")
    code.declare_set(alpha_dual_eq, "_set_alpha_dual_equalities")
    code.declare_set(alpha_dual_ineq, "_set_alpha_dual_inequalities")
    if options.add_eye_to_hessian:
        add_eye_1 = variable("addEye2Hessian1__")
        add_eye_2 = variable("addEye2Hessian2__")
        code.declare_set(add_eye_1, "_set_add_eye_u")
        code.declare_set(add_eye_2, "_set_add_eye_eq")
    else:
        add_eye_1 = add_eye_2 = zeros(())
    out["addEye2Hessian1"] = add_eye_1
    out["addEye2Hessian2"] = add_eye_2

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
    rows = []
    for row in gradients:
        blocks = [_jacobian(row, z_list)]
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
    pieces = [-r for r in gradients]
    if nG > 0:
        pieces.append(-G)
    if nF > 0:
        pieces.append(-F + mu_ones / lambda_)
    jacobian = newton_matrix

    def right_side(blocks: list[Expression]) -> Expression:
        # the right-hand side of the system that is factored (of the normal equations with LDL)
        stacked = _stack(blocks)
        return jacobian.T @ stacked if options.use_ldl else stacked

    if options.use_ldl:
        newton_matrix = jacobian.T @ jacobian
        factor = ldl(newton_matrix)
    else:
        factor = lu(newton_matrix, options.lu_pivot_threshold, options.stage_lu_pivot_threshold)
    if nF > 0 and not options.skip_affine:
        # affine direction: the Newton direction with mu = 0 (ipmPDeqlat_CS.m)
        dx_affine = mldivide(factor, right_side(pieces[:-1] + [-F]))
        dz_affine = dx_affine[:nZ]
        dlambda_affine = dx_affine[nZ + nNu :]
        replacements = [
            (u, u + alpha_primal * dz_affine[:nU]),
            (d, d + alpha_primal * dz_affine[nU : nU + nD]),
        ]
        if nX > 0:
            replacements.append((x, x + alpha_primal * dz_affine[nU + nD :]))
        declare_affine_gets(
            code,
            [clp(F, F_z @ dz_affine), clp(lambda_, dlambda_affine)],
            substitute_all(F, replacements),
            lambda_ + alpha_dual_ineq * dlambda_affine,
            gap,
        )
        # Mehrotra's correction: the product of the affine changes of F and lambda
        pieces[-1] = pieces[-1] - (F_z @ dz_affine) * dlambda_affine / lambda_
    right = right_side(pieces)
    # the direction is a variable, so that the solver's loop decides when to refine it
    dx = variable("dx__", newton_matrix.shape[0])
    code.declare_copy(dx, mldivide(factor, right), "_compute_direction")
    residual = right - newton_matrix @ dx
    if options.refines_direction:
        # one step of iterative refinement, with the same factors
        code.declare_copy(dx, dx + mldivide(factor, residual), "_refine_direction")
        code.declare_get(
            norminf(residual) / maximum(norminf(right), TINY), "_get_relative_direction_error"
        )
    out["b"] = right
    out["dx"] = dx
    code.declare_get(norminf(residual), "_get_direction_error")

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
        code.declare_get([clp(F, F_z @ dz), clp(lambda_, dlambda)], "_get_max_alphas")
        # at once: new_u, new_d and new_x depend on u, d and x through the Newton direction
        replacements = [(u, new_u), (d, new_d)]
        if nX > 0:
            replacements.append((x, new_x))
        new_F = substitute_all(F, replacements)
        code.declare_get(tensor_min(new_F), "_get_min_inequality")
    code.declare_copy(destinations, sources, "_update_primal_dual")

    out.update(nZ=nZ, nG=nG, nF=nF)
    return out
