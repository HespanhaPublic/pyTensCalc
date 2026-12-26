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

with ``G = (Gu, Gd)``, factored with LDL (or LU, ``factorization="lu"``, which gives no inertia). ``aU``, ``aD`` and ``aE`` are the multiples of
``initial_regularization``; the solver can adjust them from the inertia of this matrix and of the
maximizer's block. The block ``-aE I`` of the equalities is in fact ``-aE I`` for ``Gu`` and
``+aE I`` for ``Gd`` (TensCalc subtracts both), or, with ``regularization="inertia_refinement"``,
``-aE diag(r)`` and ``+aE diag(r)``, with ``r`` the sums of the squares of the rows of ``G_z``:
each has the sign of the pivots that its rows should have (negative and positive),
so that it adds to them, also when the equalities are redundant. The update of the inequality duals is additive. With ``affine_step=True``, an
affine direction (the same system with ``mu = 0``) comes first: the solver loop sets ``mu`` from
the gap it would reach, and the last blocks of the right-hand side of the combined direction add
Mehrotra's correction ``(F_z dz_a) dlambda_a / lambda`` with the sign of each block (not in
TensCalc, whose ``ipmPDminmax_CS.m`` has no affine step).

Matrix inequalities (not in TensCalc's solvers) use the HKM direction of
:mod:`pytenscalc.solvers.ipm_build`, with each player's sign: the minimizer's ``Mu(u)`` positive
definite adds ``-tr(LambdaU Mu)`` to ``Lf`` and its ``K`` to the block of ``u``; the maximizer's
``Md(u, d)`` adds ``tr(LambdaD Md)`` to ``Lf`` and ``-K`` to the block of ``z`` (``K`` with the
derivatives in ``z``), so that the Newton matrix keeps its size and its expected inertia. The
right-hand side of ``z`` gets ``mu g - tr(LambdaU Mu_i)`` for the minimizer and
``-mu g + tr(LambdaD Md_i)`` for the maximizer, the gap ``tr(Lambda M)`` of each, and the line
search the smallest pivots of the LDL factorizations of ``M`` and ``Lambda`` (the duals take the
primal step with ``same_step=True``; with ``False``, the loop halves their own step until the
pivots of ``Lambda`` are positive, ``_get_min_dual_matrices``). With ``affine_step=True``, the
affine direction is the HKM direction with ``mu = 0``, and Mehrotra's correction ``C = sym(inv(M)
dM_a dLambda_a)`` enters the step of each ``Lambda`` as ``-C`` and the right-hand side of ``z`` as
``-tr(C Mu_i)`` (minimizer) or ``tr(C Md_i)`` (maximizer).
"""

from __future__ import annotations

from typing import Any

from ..codegen.core.computation import Computation
from ..symbolic.arithmetic import largest_step, norminf, tensor_sum
from ..symbolic.componentwise import abs as tc_abs
from ..symbolic.constructors import constant, eye, ones, variable, zeros
from ..symbolic.gradient import gradient
from ..symbolic.linalg import ldl, ldl_d, solve
from ..symbolic.node import Expression
from ..symbolic.shaping import diag, repmat, reshape
from ..symbolic.substitute import substitute_all
from ..symbolic.tprod import tprod
from .equilibrium_build import _jacobian, _stack
from .ipm_build import (
    INERTIA_TOLERANCE,
    NO_STEP_LIMIT,
    declare_refined_direction,
    direction_error,
    equalities_block,
    hkm_dual_step,
    hkm_newton_terms,
    newton_factor,
    newton_operand,
    newton_solve,
    pivot_counts,
    smallest_inequality,
    wrong_inertia,
)
from .options import MinmaxOptions, checks_signs_at_exit


def declare_minmax(
    code: Computation,
    objective: Expression,
    primal: tuple[Expression, Expression],
    equalities: tuple[Expression, Expression],
    inequalities: tuple[Expression, Expression],
    duals: dict[str, Expression],
    options: MinmaxOptions,
    matrix_inequalities: tuple[list[Expression], list[Expression]] = ([], []),
) -> dict[str, Any]:
    """Declare the computations of the min-max method (``ipmPDminmax_CS.m``).

    Args:
        code (Computation): where the declarations go; the sets of the primal and dual vectors must
            already be declared when they are not empty.
        objective (Expression): the cost ``f``, minimized over ``u`` and maximized over ``d``.
        primal (tuple[Expression, Expression]): vectors ``u`` and ``d`` of the minimizer's and
            the maximizer's variables.
        equalities (tuple[Expression, Expression]): vectors ``Gu`` and ``Gd``.
        inequalities (tuple[Expression, Expression]): vectors ``Fu`` and ``Fd``.
        duals (dict[str, Expression]): vectors ``nuU``, ``lambdaU``, ``nuD`` and ``lambdaD``
            (variables, or size 0 for absent constraints).
        options (MinmaxOptions): the options.
        matrix_inequalities (tuple[list[Expression], list[Expression]]): square matrices whose
            symmetric parts must be positive definite: the minimizer's (functions of ``u``) and
            the maximizer's (functions of ``u`` and ``d``); see the module's docstring.

    Returns:
        dict[str, Any]: the expressions that output expressions may use, by TensCalc's name
        without the trailing ``_`` (the dual matrices as ``minimizerLambda1``, ...,
        ``maximizerLambda1``, ...), the sizes ``nZ``, ``nG``, ``nF``, ``nM`` (the sum of the
        sizes of the matrix inequalities) and the desired inertia.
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
    # the symmetric parts, which are positive definite when x'Mx > 0 for every x != 0
    Mu = [(m + m.T) / 2 for m in matrix_inequalities[0]]
    Md = [(m + m.T) / 2 for m in matrix_inequalities[1]]
    nM = sum(m.shape[0] for m in Mu + Md)
    out: dict[str, Any] = {}
    named = [("equality", Gu), ("inequality", Fu)] + [("matrix inequality", m) for m in Mu]
    for name, constraint in named:
        if constraint.size > 0 and gradient(constraint, d).kind != "zeros":
            raise ValueError(
                f"the minimizer's {name} constraints cannot depend on the maximizer's variables"
            )
    # duals of the matrix inequalities
    duals_Mu: list[Expression] = []
    duals_Md: list[Expression] = []
    for matrices, matrix_duals, player in ((Mu, duals_Mu, "U"), (Md, duals_Md, "D")):
        for k, m in enumerate(matrices):
            dual = variable(f"Lambda{player}{k + 1}__", m.shape)
            code.declare_set(dual, f"_set_Lambda{player}{k + 1}")
            matrix_duals.append(dual)
    M = Mu + Md
    duals_M = duals_Mu + duals_Md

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
        code.declare_get(scale_cost, "_get_scale_cost")
    code.declare_get(f, "_get_cost")

    F = _stack([Fu, Fd]) if nF > 0 else zeros(0)
    lambda_ = _stack([lambdaU, lambdaD]) if nF > 0 else zeros(0)
    G = _stack([Gu, Gd])
    gap_M: Expression = zeros(())
    for m, dual in zip(M, duals_M):
        gap_M = gap_M + tensor_sum(dual * m)  # tr(Lambda M), both symmetric
    if nF + nM > 0:
        mu = variable("mu__")
        code.declare_set(mu, "_set_mu")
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
        for name, scale in {"nuU": None, "nuD": None, "lambdaU": "U", "lambdaD": "D"}.items()
        if duals[name].size > 0
    }
    for player, matrix_duals in (("minimizer", duals_Mu), ("maximizer", duals_Md)):
        for k, dual in enumerate(matrix_duals):
            out[f"{player}Lambda{k + 1}"] = dual / scale_cost
    if nG > 0:
        code.declare_get(norminf(G), "_get_norminf_equalities")

    # initialization of the duals
    destinations = [v for v in (nuU, nuD) if v.size > 0]
    if destinations:
        code.declare_copy(
            destinations, [ones(v.size) for v in destinations], "_init_dual_equalities"
        )
    if nF + nM > 0:
        destinations, sources = [], []
        if nFu > 0:
            destinations.append(lambdaU)
            sources.append(mu * ones(nFu) / Fu)
        if nFd > 0:
            destinations.append(lambdaD)
            sources.append(mu * ones(nFd) / Fd)
        # Lambda = mu inv(M)
        for m, dual in zip(M, duals_M):
            destinations.append(dual)
            sources.append(solve(ldl(m), mu * eye(*m.shape)))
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
    for m, dual in zip(Mu, duals_Mu):
        lagrangian = lagrangian - tensor_sum(dual * m)
    for m, dual in zip(Md, duals_Md):
        lagrangian = lagrangian + tensor_sum(dual * m)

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
    if options.adds_multiples:
        add_eye_u = variable("addEye2HessianU__")
        add_eye_d = variable("addEye2HessianD__")
        add_eye_eq = variable("addEye2HessianEq__")
        code.declare_set(add_eye_u, "_set_add_eye_u")
        code.declare_set(add_eye_d, "_set_add_eye_d")
        code.declare_set(add_eye_eq, "_set_add_eye_eq")
    else:
        add_eye_u = add_eye_d = add_eye_eq = zeros(())
    if options.adds_multiples:
        code.declare_get([add_eye_u, add_eye_d], "_get_hessian_multiples")
    # added at the exit to the ratio F / lambda of each inequality (_right_inertia_at_exit)
    inequality_multiple: Expression = zeros(())
    if nF + nM > 0 and checks_signs_at_exit("minmax", options):
        inequality_multiple = variable("addEye2HessianIneq__")
        code.declare_set(inequality_multiple, "_set_add_eye_ineq")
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
    # HKM terms of the matrix inequalities (module's docstring): (M, Lambda, its factorization,
    # derivatives in u or z, sign of the player)
    hessian_uu = gradient(Lf_u, u) + add_eye_u * eye(nU, nU)
    hessian_ud = gradient(Lf_u, d)
    hessian_du = gradient(Lf_d, u)
    hessian_dd = gradient(Lf_d, d) - add_eye_d * eye(nD, nD)
    right_z = -Lf_z
    affine_right_z = -Lf_z  # with mu = 0, for the affine direction
    matrix_steps: list[tuple[Expression, Expression, Expression, Expression, int]] = []
    for m, dual in zip(Mu, duals_Mu):
        factor_m = ldl(m)
        m_u = gradient(m, u)  # shape: (n, n, nU)
        coupling, trace_inv, trace_dual = hkm_newton_terms(factor_m, m_u, dual)
        hessian_uu = hessian_uu + coupling
        right_z = right_z + _stack([mu * trace_inv - trace_dual, zeros(nD)])
        affine_right_z = affine_right_z + _stack([-trace_dual, zeros(nD)])
        matrix_steps.append((m, dual, factor_m, m_u, 1))
    for m, dual in zip(Md, duals_Md):
        factor_m = ldl(m)
        m_z = _stack([gradient(m, u), gradient(m, d)], axis=2)  # shape: (n, n, nZ)
        coupling, trace_inv, trace_dual = hkm_newton_terms(factor_m, m_z, dual)
        hessian_uu = hessian_uu - coupling[:nU, :nU]
        hessian_ud = hessian_ud - coupling[:nU, nU:]
        hessian_du = hessian_du - coupling[nU:, :nU]
        hessian_dd = hessian_dd - coupling[nU:, nU:]
        right_z = right_z - mu * trace_inv + trace_dual
        affine_right_z = affine_right_z + trace_dual
        matrix_steps.append((m, dual, factor_m, m_z, -1))
    inertia_refinement = options.inertia_refinement
    block_gd: Expression = zeros(nGd, nGd)
    rows = [[hessian_uu, hessian_ud], [hessian_du, hessian_dd]]
    for row, gradient_row in zip(rows, (Lf_u, Lf_d)):
        if nG > 0:
            row.append(_jacobian(gradient_row, nu_list))
        if nF > 0:
            row.append(_jacobian(gradient_row, lambda_list))
    if nG > 0:
        G_z = _jacobian(G, [u, d])  # shape: (nG, nZ)
        # the maximizer's equalities have positive pivots (TensCalc subtracts the multiple in both
        # players' rows); the same block in the matrix and in the maximizer's own block, whose
        # inertia the solver reads
        block_gu: Expression = zeros(nGu, nGu)
        if nGu > 0:
            block_gu = equalities_block(add_eye_eq, G_z[:nGu, :], options)
        if nGd > 0:
            block_gd = equalities_block(-add_eye_eq, G_z[nGu:, :], options)
        row = [
            G_z,
            _stack(
                [
                    _stack([block_gu, zeros(nGu, nGd)], axis=1),
                    _stack([zeros(nGd, nGu), block_gd], axis=1),
                ]
            ),
        ]
        if nF > 0:
            row.append(zeros(nG, nF))
        rows.append(row)
    if nF > 0:
        row = [_jacobian(_stack([-Fu, Fd]), [u, d])]
        if nG > 0:
            row.append(zeros(nF, nG))
        ratio_u, ratio_d = Fu / lambdaU, Fd / lambdaD
        if nFu > 0:
            ratio_u = ratio_u + inequality_multiple
        if nFd > 0:
            ratio_d = ratio_d + inequality_multiple
        row.append(diag(_stack([-ratio_u, ratio_d])))
        rows.append(row)
    newton_matrix = _stack([_stack(row, axis=1) for row in rows])
    out["Hess"] = newton_matrix
    out["HessU"] = newton_matrix
    pieces = [right_z]
    if nG > 0:
        pieces.append(-G)
    if nFu > 0:
        pieces.append(Fu - repmat(reshape(mu, (1,)), (nFu,)) / lambdaU)
    if nFd > 0:
        pieces.append(-Fd + repmat(reshape(mu, (1,)), (nFd,)) / lambdaD)
    factor = newton_factor(newton_matrix, options)
    F_z = _jacobian(F, [u, d]) if nF > 0 else None
    corrections: list[Expression] = []  # Mehrotra's corrections of the dual matrices' steps
    if nF + nM > 0 and options.affine_step:
        # affine direction: the Newton direction with mu = 0 (not in TensCalc, whose
        # ipmPDminmax_CS.m has no affine step although its C loop has one; for the matrix
        # inequalities, the HKM direction with mu = 0)
        affine_pieces = [affine_right_z] + pieces[1 : len(pieces) - (nFu > 0) - (nFd > 0)]
        if nFu > 0:
            affine_pieces.append(Fu)
        if nFd > 0:
            affine_pieces.append(-Fd)
        dx_affine = newton_solve(factor, _stack(affine_pieces), options)
        dz_affine = dx_affine[:nZ]
        affine_point = [
            (u, u + alpha_primal * dz_affine[:nU]),
            (d, d + alpha_primal * dz_affine[nU:]),
        ]
        max_alphas_affine: list[Expression] = [constant(NO_STEP_LIMIT), constant(NO_STEP_LIMIT)]
        new_F_affine: Expression = zeros(0)
        new_gap_affine: Expression = zeros(())
        if nF > 0:
            dlambda_affine = dx_affine[nZ + nG :]
            new_F_affine = substitute_all(F, affine_point)
            max_alphas_affine = [
                largest_step(F, F_z @ dz_affine),
                largest_step(lambda_, dlambda_affine),
            ]
            new_lambda_affine = lambda_ + alpha_dual_ineq * dlambda_affine
            new_gap_affine = tensor_sum(new_F_affine * new_lambda_affine)
            # Mehrotra's correction, with the sign of each block of the right-hand side: the rows
            # of Fu are those of Fd times -1
            mehrotra = (F_z @ dz_affine) * dlambda_affine / lambda_
            if weight is not None:
                mehrotra = weight * mehrotra
            if nFd > 0:
                pieces[-1] = pieces[-1] - mehrotra[nFu:]
            if nFu > 0:
                index = len(pieces) - 1 - (nFd > 0)
                pieces[index] = pieces[index] + mehrotra[:nFu]
        new_matrices_affine: list[Expression] = []
        for m, dual, factor_m, m_z, sign in matrix_steps:
            dz_m = dz_affine[:nU] if sign > 0 else dz_affine
            ddual_affine, inv_m_dm = hkm_dual_step(factor_m, m_z, dual, dz_m, None)
            new_m = substitute_all(m, affine_point)
            new_gap_affine = new_gap_affine + tensor_sum(
                new_m * (dual + alpha_dual_ineq * ddual_affine)
            )
            # the duals take the primal step (same_step), as in the combined step
            new_matrices_affine += [new_m, dual + alpha_primal * ddual_affine]
            # Mehrotra's correction C = sym(inv(M) dM dLambda), of the affine changes; it enters
            # the step of the dual as -C and the right side as -tr(C M_i) for the minimizer,
            # tr(C M_i) for the maximizer
            correction = inv_m_dm @ ddual_affine
            correction = (correction + correction.T) / 2
            if weight is not None:
                correction = weight * correction
            trace_correction = tprod(correction, (-1, -2), m_z, (-1, -2, 1))
            if sign > 0:
                pieces[0] = pieces[0] - _stack([trace_correction, zeros(nD)])
            else:
                pieces[0] = pieces[0] + trace_correction
            corrections.append(correction)
        code.declare_get(max_alphas_affine, "_get_max_alphas_affine")
        code.declare_get(
            smallest_inequality(new_F_affine, new_matrices_affine), "_get_min_inequality_affine"
        )
        # rho: the gap after the affine step relative to the current gap;
        # sigma = rho ** affine_exponent
        code.declare_get(new_gap_affine / gap, "_get_rho")
    right = _stack(pieces)

    # maximizer's block, for its inertia
    row = [hessian_dd]
    if nGd > 0:
        row.append(gradient(Lf_d, nuD))
    if nFd > 0:
        row.append(gradient(Lf_d, lambdaD))
    rows_d = [row]
    if nGd > 0:
        Gd_d = gradient(Gd, d)  # shape: (nGd, nD)
        row = [Gd_d, block_gd]
        if nFd > 0:
            row.append(zeros(nGd, nFd))
        rows_d.append(row)
    if nFd > 0:
        row = [gradient(Fd, d)]
        if nGd > 0:
            row.append(zeros(nFd, nGd))
        row.append(diag(ratio_d))
        rows_d.append(row)
    hessian_d = _stack([_stack(row, axis=1) for row in rows_d])
    out["HessD"] = hessian_d
    if options.factorization == "ldl":
        out["d_HessD"] = ldl_d(ldl(newton_operand(hessian_d, options)))
        out["d_HessU"] = ldl_d(factor)
        code.declare_get(pivot_counts(out["d_HessD"], strict=True), "_get_hessian_d_inertia")
        code.declare_get(pivot_counts(out["d_HessU"], strict=True), "_get_hessian_inertia")
    if options.check_inertia:
        positive_desired = nU + nGd + nFd  # of the Newton matrix
        size_d = nD + nGd + nFd  # of the maximizer's block, whose negative ones should be nD
        tolerance = options.threshold(INERTIA_TOLERANCE)
        code.declare_get(
            wrong_inertia(
                out["d_HessU"],
                [diag(hessian_uu), diag(hessian_dd)] + rows[0][1:] + rows[1][2:],
                positive_desired,
                nZ + nG + nF - positive_desired,
                tolerance,
            )
            + wrong_inertia(
                out["d_HessD"], [diag(hessian_dd)] + rows_d[0][1:], size_d - nD, nD, tolerance
            ),
            "_get_wrong_inertia",
        )

    if inertia_refinement or options.factorization == "lu":
        dx = declare_refined_direction(code, newton_matrix, factor, right, options)
    else:
        dx = newton_solve(factor, right, options)
    out["b"] = right
    out["dx"] = dx
    code.declare_get(direction_error(newton_matrix, dx, right, options), "_get_direction_error")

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
        code.declare_get(
            [largest_step(F, F_z @ dz), largest_step(lambda_, dlambda)], "_get_max_alphas"
        )
    elif nM > 0:
        # no closed form for the matrix inequalities: the line search halves the step
        code.declare_get([constant(NO_STEP_LIMIT), constant(NO_STEP_LIMIT)], "_get_max_alphas")
    # at once: new_u and new_d depend on u and d through the Newton direction
    new_point = [(u, new_u), (d, new_d)]
    new_matrices: list[Expression] = []
    new_duals: list[Expression] = []
    for k, (m, dual, factor_m, m_z, sign) in enumerate(matrix_steps):
        ddual, _ = hkm_dual_step(factor_m, m_z, dual, dx[:nU] if sign > 0 else dz, mu)
        if corrections:
            ddual = ddual - corrections[k]
        destinations.append(dual)
        sources.append(dual + alpha_dual_ineq * ddual)
        new_matrices.append(substitute_all(m, new_point))
        if options.same_step:  # the duals take the primal step
            new_matrices.append(dual + alpha_primal * ddual)
        else:  # their own step, searched by the loop (_get_min_dual_matrices)
            new_duals.append(dual + alpha_dual_ineq * ddual)
    if nF + nM > 0:
        code.declare_get(
            smallest_inequality(substitute_all(F, new_point) if nF > 0 else zeros(0), new_matrices),
            "_get_min_inequality",
        )
    if new_duals:
        code.declare_get(smallest_inequality(zeros(0), new_duals), "_get_min_dual_matrices")
    code.declare_copy(destinations, sources, "_update_primal_dual")

    # the positive pivots of the Newton matrix and the negative of the maximizer's block, then the
    # negative of the matrix and the positive of the block
    inertia_desired = (nU + nGd + nFd, nD, nD + nGu + nFu, nGd + nFd)
    out.update(nZ=nZ, nG=nG, nF=nF, nM=nM, inertia_desired=inertia_desired)
    return out
