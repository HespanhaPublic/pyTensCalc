"""Symbolic part of the interior-point method for min-max problems (port of
``ipmPDminmax_CS.m``).

The problem is ``min_u max_d f(u, d)``, with the minimizer's constraints ``Gu(u) = 0``,
``Fu(u) >= 0`` (they cannot depend on ``d``) and the maximizer's constraints ``Gd(u, d) = 0``,
``Fd(u, d) >= 0``. With the Lagrangian ``Lf = f + nuU'Gu + nuD'Gd - lambdaU'Fu + lambdaD'Fd`` and
``z = (u, d)``, the Newton system is the symmetric::

    [ Lf_uu + aU I   Lf_ud          G_u'   -Fu_u'  Fd_u' ] [du     ]   [ -Lf_u             ]
    [ Lf_du          Lf_dd - aD I   G_d'   -Fu_d'  Fd_d' ] [dd     ]   [ -Lf_d             ]
    [ G_z                           -aE I   0      0     ] [dnu    ] = [ -G                ]
    [ -Fu_z                          0  -diag(Fu/lambdaU) 0] [dlamU] [ Fu - mu/lambdaU    ]
    [ Fd_z                           0   0  diag(Fd/lambdaD) ] [dlamD] [ -Fd + mu/lambdaD   ]

with ``G = (Gu, Gd)``, factored with LDL. ``aU``, ``aD`` and ``aE`` are the multiples of
``add_eye_to_hessian``; the solver can adjust them from the inertia of this matrix and of the
maximizer's block. The update of the inequality duals is additive. With ``skip_affine=False``, an
affine direction (the same system with ``mu = 0``) comes first: the solver loop sets ``mu`` from
the gap it would reach, and the last blocks of the right-hand side of the combined direction add
Mehrotra's correction ``(F_z dz_a) dlambda_a / lambda`` with the sign of each block (not in
TensCalc, whose ``ipmPDminmax_CS.m`` has no affine step).
"""

from __future__ import annotations

from typing import Any

from ..codegen.core.csparse import CSparse
from ..symbolic.arithmetic import clp, norminf, tensor_min, tensor_sum
from ..symbolic.componentwise import abs as tc_abs
from ..symbolic.componentwise import heaviside
from ..symbolic.constructors import eye, ones, variable, zeros
from ..symbolic.gradient import gradient
from ..symbolic.linalg import ldl, ldl_d, mldivide
from ..symbolic.node import Expression
from ..symbolic.shaping import diag, repmat, reshape
from ..symbolic.substitute import substitute_all
from .equilibrium_build import _jacobian, _stack
from .ipm_build import declare_affine_gets, wrong_inertia
from .options import MinmaxOptions


def _inertia(factor_diagonal: Expression) -> list[Expression]:
    """Numbers of positive and of negative entries of the diagonal of an LDL factorization."""
    return [tensor_sum(heaviside(factor_diagonal)), tensor_sum(heaviside(-factor_diagonal))]


def declare_minmax(
    code: CSparse,
    objective: Expression,
    primal: tuple[Expression, Expression],
    equalities: tuple[Expression, Expression],
    inequalities: tuple[Expression, Expression],
    duals: dict[str, Expression],
    options: MinmaxOptions,
) -> dict[str, Any]:
    """Declare the computations of the min-max method (``ipmPDminmax_CS.m``).

    Args:
        code (CSparse): where the declarations go; the sets of the primal and dual vectors must
            already be declared when they are not empty.
        objective (Expression): the cost ``f``, minimized over ``u`` and maximized over ``d``.
        primal (tuple[Expression, Expression]): vectors ``u`` and ``d`` of the minimizer's and
            the maximizer's variables.
        equalities (tuple[Expression, Expression]): vectors ``Gu`` and ``Gd``.
        inequalities (tuple[Expression, Expression]): vectors ``Fu`` and ``Fd``.
        duals (dict[str, Expression]): vectors ``nuU``, ``lambdaU``, ``nuD`` and ``lambdaD``
            (variables, or size 0 for absent constraints).
        options (MinmaxOptions): the options.

    Returns:
        dict[str, Any]: the expressions that output expressions may use, by TensCalc's name
        without the trailing ``_``, the sizes ``nZ``, ``nG``, ``nF`` and the desired inertia.
    """
    f = objective
    u, d = primal
    Gu, Gd = equalities
    Fu, Fd = inequalities
    nuU, lambdaU, nuD, lambdaD = duals["nuU"], duals["lambdaU"], duals["nuD"], duals["lambdaD"]
    nU, nD = u.size, d.size
    nZ = nU + nD
    nGu, nGd, nFu, nFd = Gu.size, Gd.size, Fu.size, Fd.size
    nG, nF = nGu + nGd, nFu + nFd
    out: dict[str, Any] = {}
    for name, constraint in (("equality", Gu), ("inequality", Fu)):
        if constraint.size > 0 and gradient(constraint, d).kind != "zeros":
            raise ValueError(
                f"the minimizer's {name} constraints cannot depend on the maximizer's variables"
            )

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
        code.declare_get(scale_cost, "_get_scale_cost")
    code.declare_get(f, "_get_cost")

    F = _stack([Fu, Fd])
    lambda_ = _stack([lambdaU, lambdaD])
    G = _stack([Gu, Gd])
    if nF > 0:
        mu = variable("mu__")
        code.declare_set(mu, "_set_mu")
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
        for name, scale in {"nuU": None, "nuD": None, "lambdaU": "U", "lambdaD": "D"}.items()
        if duals[name].size > 0
    }
    if nG > 0:
        code.declare_get(norminf(G), "_get_norminf_equalities")

    # initialization of the duals
    destinations = [v for v in (nuU, nuD) if v.size > 0]
    if destinations:
        code.declare_copy(
            destinations, [ones(v.size) for v in destinations], "_init_dual_equalities"
        )
    if nF > 0:
        destinations, sources = [], []
        if nFu > 0:
            destinations.append(lambdaU)
            sources.append(mu * ones(nFu) / Fu)
        if nFd > 0:
            destinations.append(lambdaD)
            sources.append(mu * ones(nFd) / Fd)
        code.declare_copy(destinations, sources, "_init_dual_inequalities")

    # Lagrangian
    lagrangian = f
    if nGu > 0:
        lagrangian = lagrangian + tensor_sum(nuU * Gu)
    if nGd > 0:
        lagrangian = lagrangian + tensor_sum(nuD * Gd)
    if nFu > 0:
        lagrangian = lagrangian - tensor_sum(lambdaU * Fu)
    if nFd > 0:
        lagrangian = lagrangian + tensor_sum(lambdaD * Fd)

    alpha_primal = variable("alphaPrimal__")
    alpha_dual_eq = variable("alphaDualEq__")
    alpha_dual_ineq = variable("alphaDualIneq__")
    code.declare_set(alpha_primal, "_set_alpha_primal")
    code.declare_set(alpha_dual_eq, "_set_alpha_dual_equalities")
    code.declare_set(alpha_dual_ineq, "_set_alpha_dual_inequalities")
    if options.add_eye_to_hessian:
        add_eye_u = variable("addEye2HessianU__")
        add_eye_d = variable("addEye2HessianD__")
        add_eye_eq = variable("addEye2HessianEq__")
        code.declare_set(add_eye_u, "_set_add_eye_u")
        code.declare_set(add_eye_d, "_set_add_eye_d")
        code.declare_set(add_eye_eq, "_set_add_eye_eq")
    else:
        add_eye_u = add_eye_d = add_eye_eq = zeros(())
    out["addEye2HessianU"] = add_eye_u
    out["addEye2HessianD"] = add_eye_d
    out["addEye2HessianEq"] = add_eye_eq

    # derivatives
    Lf_u = gradient(lagrangian, u)
    Lf_d = gradient(lagrangian, d)
    Lf_z = _stack([Lf_u, Lf_d])
    code.declare_get(norminf(Lf_z), "_get_norminf_gradient")
    # of the problem as written: the Lagrangian of the scaled problem is scale_cost times it
    out["Lf_z"] = Lf_z / scale_cost
    out["Lf_zz"] = _jacobian(out["Lf_z"], [u, d])
    nu_list = [nuU, nuD]
    lambda_list = [lambdaU, lambdaD]
    hessian_dd = gradient(Lf_d, d) - add_eye_d * eye(nD, nD)
    rows = [
        [gradient(Lf_u, u) + add_eye_u * eye(nU, nU), gradient(Lf_u, d)],
        [gradient(Lf_d, u), hessian_dd],
    ]
    for row, gradient_row in zip(rows, (Lf_u, Lf_d)):
        if nG > 0:
            row.append(_jacobian(gradient_row, nu_list))
        if nF > 0:
            row.append(_jacobian(gradient_row, lambda_list))
    if nG > 0:
        row = [_jacobian(G, [u, d]), -add_eye_eq * eye(nG, nG)]
        if nF > 0:
            row.append(zeros(nG, nF))
        rows.append(row)
    if nF > 0:
        row = [_jacobian(_stack([-Fu, Fd]), [u, d])]
        if nG > 0:
            row.append(zeros(nF, nG))
        row.append(diag(_stack([-Fu / lambdaU, Fd / lambdaD])))
        rows.append(row)
    newton_matrix = _stack([_stack(row, axis=1) for row in rows])
    out["Hess"] = newton_matrix
    out["HessU"] = newton_matrix
    pieces = [-Lf_z]
    if nG > 0:
        pieces.append(-G)
    if nFu > 0:
        pieces.append(Fu - repmat(reshape(mu, (1,)), (nFu,)) / lambdaU)
    if nFd > 0:
        pieces.append(-Fd + repmat(reshape(mu, (1,)), (nFd,)) / lambdaD)
    factor = ldl(newton_matrix)
    F_z = _jacobian(F, [u, d]) if nF > 0 else None
    if nF > 0 and not options.skip_affine:
        # affine direction: the Newton direction with mu = 0 (not in TensCalc, whose
        # ipmPDminmax_CS.m has no affine step although its C loop has one)
        affine_pieces = pieces[: len(pieces) - (nFu > 0) - (nFd > 0)]
        if nFu > 0:
            affine_pieces.append(Fu)
        if nFd > 0:
            affine_pieces.append(-Fd)
        dx_affine = mldivide(factor, _stack(affine_pieces))
        dz_affine = dx_affine[:nZ]
        dlambda_affine = dx_affine[nZ + nG :]
        new_F_affine = substitute_all(
            F, [(u, u + alpha_primal * dz_affine[:nU]), (d, d + alpha_primal * dz_affine[nU:])]
        )
        declare_affine_gets(
            code,
            [clp(F, F_z @ dz_affine), clp(lambda_, dlambda_affine)],
            new_F_affine,
            lambda_ + alpha_dual_ineq * dlambda_affine,
            gap,
        )
        # Mehrotra's correction, with the sign of each block of the right-hand side: the rows of
        # Fu are those of Fd times -1
        mehrotra = (F_z @ dz_affine) * dlambda_affine / lambda_
        if nFd > 0:
            pieces[-1] = pieces[-1] - mehrotra[nFu:]
        if nFu > 0:
            index = len(pieces) - 1 - (nFd > 0)
            pieces[index] = pieces[index] + mehrotra[:nFu]
    right = _stack(pieces)

    # maximizer's block, for its inertia
    row = [hessian_dd]
    if nGd > 0:
        row.append(gradient(Lf_d, nuD))
    if nFd > 0:
        row.append(gradient(Lf_d, lambdaD))
    rows_d = [row]
    if nGd > 0:
        row = [gradient(Gd, d), -add_eye_eq * eye(nGd, nGd)]
        if nFd > 0:
            row.append(zeros(nGd, nFd))
        rows_d.append(row)
    if nFd > 0:
        row = [gradient(Fd, d)]
        if nGd > 0:
            row.append(zeros(nFd, nGd))
        row.append(diag(Fd / lambdaD))
        rows_d.append(row)
    hessian_d = _stack([_stack(row, axis=1) for row in rows_d])
    out["HessD"] = hessian_d
    out["d_HessD"] = ldl_d(ldl(hessian_d))
    out["d_HessU"] = ldl_d(factor)
    code.declare_get(_inertia(out["d_HessD"]), "_get_hessian_d_inertia")
    code.declare_get(_inertia(out["d_HessU"]), "_get_hessian_inertia")
    if options.check_inertia:
        positive_desired = nU + nGd + nFd  # of the Newton matrix
        size_d = nD + nGd + nFd  # of the maximizer's block, whose negative ones should be nD
        code.declare_get(
            wrong_inertia(out["d_HessU"], positive_desired, nZ + nG + nF - positive_desired)
            + wrong_inertia(out["d_HessD"], size_d - nD, nD),
            "_get_wrong_inertia",
        )

    dx = mldivide(factor, right)
    out["b"] = right
    out["dx"] = dx
    code.declare_get(norminf(newton_matrix @ dx - right), "_get_direction_error")

    # update of the primal and dual variables
    dz = dx[:nZ]
    new_u = u + alpha_primal * dx[:nU]
    new_d = d + alpha_primal * dx[nU:nZ]
    destinations = [u, d]
    sources = [new_u, new_d]
    start = nZ
    for dual in nu_list:
        if dual.size > 0:
            destinations.append(dual)
            sources.append(dual + alpha_dual_eq * dx[start : start + dual.size])
            start += dual.size
    if nF > 0:
        dlambda = dx[nZ + nG :]
        new_lambda = lambda_ + alpha_dual_ineq * dlambda
        if nFu > 0:
            destinations.append(lambdaU)
            sources.append(new_lambda[:nFu])
        if nFd > 0:
            destinations.append(lambdaD)
            sources.append(new_lambda[nFu:])
        code.declare_get([clp(F, F_z @ dz), clp(lambda_, dlambda)], "_get_max_alphas")
        # at once: new_u and new_d depend on u and d through the Newton direction
        code.declare_get(
            tensor_min(substitute_all(F, [(u, new_u), (d, new_d)])), "_get_min_inequality"
        )
    code.declare_copy(destinations, sources, "_update_primal_dual")

    out.update(nZ=nZ, nG=nG, nF=nF, inertia_desired=(nU + nGd + nFd, nD))
    return out
