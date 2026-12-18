"""Symbolic part of the primal-dual interior-point method (port of ``ipmPD_CStimesLambda.m``).

The method minimizes ``f(u)`` subject to ``G(u) = 0`` and ``F(u) >= 0`` for a vector ``u``. Its
Newton system, with the Lagrangian ``L = f - lambda'F + nu'G``, is (``tenscalc/doc/ipm.tex``)::

    [ L_uu + aU I    G_u'      -F_u' diag(lambda) ] [dU     ]   [ -L_u             ]
    [ G_u           -aE I       0                 ] [dNu    ] = [ -G               ]
    [ -diag(lambda) F_u  0     -diag(F lambda)    ] [dLambda]   [ lambda F - mu    ]

where ``aU`` and ``aE`` are the small constants of ``add_eye_to_hessian``. The update of ``lambda``
is multiplicative: ``lambda (1 + alpha dLambda)``. :func:`declare_ipm` declares, in a
:class:`~pytenscalc.codegen.core.csparse.CSparse`, the sets, gets and copies that the solver loop
(:mod:`pytenscalc.solvers.ipm_solver`) calls. Their names start with ``_`` and follow TensCalc's
(``setMu__`` is ``_set_mu``).
"""

from __future__ import annotations

from typing import Any

from ..codegen.core.csparse import CSparse
from ..symbolic.arithmetic import clp, norminf, tensor_min, tensor_sum
from ..symbolic.componentwise import abs as tc_abs
from ..symbolic.componentwise import heaviside
from ..symbolic.constructors import eye, ones, variable, zeros
from ..symbolic.gradient import gradient
from ..symbolic.linalg import ldl, ldl_d, ldl_l, mldivide
from ..symbolic.node import Expression
from ..symbolic.shaping import concatenate, diag, repmat, reshape
from ..symbolic.substitute import substitute
from .options import OptimizeOptions

INERTIA_TOLERANCE = 1e-9  # pivots within this times the largest are neither positive nor negative


def wrong_inertia(diagonal: Expression, positive_max: int, negative_max: int) -> Expression:
    """Whether an LDL factorization's diagonal has more clearly positive or more clearly negative
    entries than a local solution allows (``check_inertia``).

    Args:
        diagonal (Expression): the diagonal of the factorization, a vector.
        positive_max (int): the number of positive eigenvalues at a local solution.
        negative_max (int): the number of negative eigenvalues at a local solution.

    Returns:
        Expression: a scalar, positive when the inertia is wrong and 0 otherwise. Entries within
        ``INERTIA_TOLERANCE`` times the largest absolute entry count as neither sign.
    """
    n = diagonal.size
    threshold = repmat(reshape(INERTIA_TOLERANCE * norminf(diagonal), (1,)), (n,))
    positive = tensor_sum(heaviside(diagonal - threshold))
    negative = tensor_sum(heaviside(-diagonal - threshold))
    return heaviside(positive - (positive_max + 0.5)) + heaviside(negative - (negative_max + 0.5))


def _block_matrix(rows: list[list[Expression]]) -> Expression:
    """Matrix from blocks (no block may have size 0)."""
    stacked = [row[0] if len(row) == 1 else concatenate(row, axis=1) for row in rows]
    return stacked[0] if len(stacked) == 1 else concatenate(stacked, axis=0)


def _stack(pieces: list[Expression]) -> Expression:
    """Vector from pieces, leaving out pieces of size 0."""
    kept = [p for p in pieces if p.size > 0]
    return kept[0] if len(kept) == 1 else concatenate(kept, axis=0)


def declare_ipm(
    code: CSparse,
    u: Expression,
    objective: Expression,
    equalities: Expression,
    inequalities: Expression,
    nu: Expression,
    lambda_: Expression,
    options: OptimizeOptions,
) -> dict[str, Any]:
    """Declare the computations of the interior-point method (``ipmPD_CStimesLambda.m``).

    Args:
        code (CSparse): where the declarations go; the sets of ``u``, ``nu`` and ``lambda_`` must
            already be declared when they are not empty.
        u (Expression): vector of primal variables (a variable).
        objective (Expression): the scalar cost, as a function of ``u``.
        equalities (Expression): vector ``G`` with the equality constraints ``G = 0``.
        inequalities (Expression): vector ``F`` with the inequality constraints ``F >= 0``.
        nu (Expression): vector of dual variables of the equalities (a variable, or size 0).
        lambda_ (Expression): vector of dual variables of the inequalities (a variable, or size 0).
        options (OptimizeOptions): the options.

    Returns:
        dict[str, Any]: the expressions that output expressions may use, by TensCalc's name
        without the trailing ``_`` (``Hess`` for ``Hess_``), and the sizes ``nU``, ``nG``,
        ``nF``. Those of the problem (``F``, ``G``, ``lambda``, ``nu``, ``mu``, ``Lf_u``,
        ``Lf_uu``) do not depend on the scaling options; those of the Newton system (``Hess``,
        ``dHess``, ``lHess``, ``b``, ``dx``) are of the scaled problem the solver works on.
    """
    f = objective
    F = inequalities
    G = equalities
    nU, nG, nF = u.size, G.size, F.size
    out: dict[str, Any] = {"u": u, "F": F, "G": G, "nu": nu, "lambda": lambda_}

    if nF > 0:
        # read before the scaling and the dual start, which divide by the inequalities
        code.declare_get(tensor_min(F), "_get_min_inequality_unscaled")

    # scaling: the solver works on scale_cost * f and scale_inequalities * F
    scale_inequalities: Expression = ones(nF)
    scale_cost: Expression = ones(())
    if nF > 0 and options.scale_inequalities:
        scale_inequalities = variable("scale4Ineq__", F.shape)
        code.declare_set(scale_inequalities, "_set_scale_inequalities")
        code.declare_copy(scale_inequalities, tc_abs(1 / F), "_scale_inequalities")
        F = scale_inequalities * F
    if options.scale_cost > 0:
        scale_cost = variable("scale4Cost__")
        code.declare_set(scale_cost, "_set_scale_cost")
        code.declare_copy(scale_cost, tc_abs(options.scale_cost / f), "_scale_cost")
        f = scale_cost * f
        code.declare_get(scale_cost, "_get_scale_cost")

    # multiples of the identity added to the Newton matrix
    if options.add_eye_to_hessian:
        add_eye_u = variable("addEye2HessianU__")
        add_eye_eq = variable("addEye2HessianEq__")
        code.declare_set(add_eye_u, "_set_add_eye_u")
        code.declare_set(add_eye_eq, "_set_add_eye_eq")
    else:
        add_eye_u = zeros(())
        add_eye_eq = zeros(())
    out["addEye2HessianU"] = add_eye_u
    out["addEye2HessianEq"] = add_eye_eq

    code.declare_get(f, "_get_cost")

    # Lagrangian and its derivatives
    f_u = gradient(f, u)
    lagrangian = f
    if nF > 0:
        F_u = gradient(F, u)  # shape: (nF, nU)
        gap = tensor_sum(lambda_ * F)
        lagrangian = lagrangian - gap
    else:
        F_u = zeros(0, nU)
    if nG > 0:
        G_u = gradient(G, u)  # shape: (nG, nU)
        lagrangian = lagrangian + tensor_sum(nu * G)
    else:
        G_u = zeros(0, nU)
    lagrangian_u = gradient(lagrangian, u)  # shape: (nU,)
    lagrangian_uu = gradient(lagrangian_u, u)  # shape: (nU, nU)
    # the outputs are those of the problem as written: the Lagrangian of the scaled problem is
    # scale_cost times the Lagrangian of the original problem
    out["Lf_u"] = lagrangian_u / scale_cost
    out["Lf_uu"] = lagrangian_uu / scale_cost
    code.declare_get(lagrangian_u, "_get_gradient")
    code.declare_get(norminf(lagrangian_u), "_get_norminf_gradient")

    # barrier parameter and initialization of the duals
    if nF > 0:
        mu = variable("mu__")
        code.declare_set(mu, "_set_mu")
        mu_ones = repmat(reshape(mu, (1,)), (nF,))
        code.declare_copy(lambda_, mu_ones / F, "_init_dual_inequalities")
        code.declare_get(
            [gap, tensor_min(F), tensor_min(lambda_)], "_get_gap_min_inequality_min_dual"
        )
    else:
        mu = zeros(())
        mu_ones = zeros(0)
    # the barrier problem of the scaled problem is that of the original with mu / scale_cost
    out["mu"] = mu / scale_cost
    # duals of the problem as written; the solver's own are those of the scaled problem
    out["duals"] = {}
    if nF > 0:
        out["lambda"] = out["duals"]["lambda"] = scale_inequalities * lambda_ / scale_cost
    if nG > 0:
        out["nu"] = out["duals"]["nu"] = nu / scale_cost

    if nG > 0:
        code.declare_copy(nu, ones(nG), "_init_dual_equalities")
        # least-squares estimate of nu
        matrix0 = _block_matrix([[eye(nU, nU), G_u.T], [G_u, -add_eye_eq * eye(nG, nG)]])
        right0 = -f_u if nF == 0 else F_u.T @ lambda_ - f_u
        solution0 = mldivide(ldl(matrix0), _stack([right0, zeros(nG)]))
        code.declare_copy(nu, solution0[nU:], "_init_dual_equalities_least_squares")
        code.declare_get(norminf(G), "_get_norminf_equalities")

    # step sizes
    alpha_primal = variable("alphaPrimal__")
    alpha_dual_eq = variable("alphaDualEq__")
    alpha_dual_ineq = variable("alphaDualIneq__")
    code.declare_set(alpha_primal, "_set_alpha_primal")
    code.declare_set(alpha_dual_eq, "_set_alpha_dual_equalities")
    code.declare_set(alpha_dual_ineq, "_set_alpha_dual_inequalities")

    # Newton step
    hessian_block = lagrangian_uu + add_eye_u * eye(nU, nU)
    rows = [[hessian_block]]
    if nG > 0:
        rows[0].append(G_u.T)
        rows.append([G_u, -add_eye_eq * eye(nG, nG)])
    if nF > 0:
        F_u_lambda = diag(lambda_) @ F_u  # shape: (nF, nU)
        rows[0].append(-F_u_lambda.T)
        if nG > 0:
            rows[1].append(zeros(nG, nF))
            rows.append([-F_u_lambda, zeros(nF, nG), -diag(F * lambda_)])
        else:
            rows.append([-F_u_lambda, -diag(F * lambda_)])
    newton_matrix = _block_matrix(rows)
    out["Hess"] = newton_matrix
    factor = ldl(newton_matrix)
    out["dHess"] = ldl_d(factor)
    out["lHess"] = ldl_l(factor)
    code.declare_get(
        [tensor_sum(heaviside(out["dHess"])), tensor_sum(heaviside(-out["dHess"]))],
        "_get_hessian_inertia",
    )
    if options.check_inertia:
        code.declare_get(wrong_inertia(out["dHess"], nU, nF + nG), "_get_wrong_inertia")
    pieces = [-lagrangian_u]
    if nG > 0:
        pieces.append(-G)
    if nF > 0:
        pieces.append(lambda_ * F - mu_ones)
    right = _stack(pieces)
    dx = mldivide(factor, right)
    out["b"] = right
    out["dx"] = dx
    code.declare_get(norminf(newton_matrix @ dx - right), "_get_direction_error")

    # update of the primal and dual variables
    du = dx[:nU]
    new_u = u + alpha_primal * du
    code.declare_get(tensor_sum(du * (hessian_block @ du)), "_get_curvature")
    destinations = [u]
    sources = [new_u]
    if nG > 0:
        destinations.append(nu)
        sources.append(nu + alpha_dual_eq * dx[nU : nU + nG])
    if nF > 0:
        dlambda = dx[nU + nG :]
        destinations.append(lambda_)
        sources.append(lambda_ * (ones(nF) + alpha_dual_ineq * dlambda))
        code.declare_get([clp(F, F_u @ du), clp(ones(nF), dlambda)], "_get_max_alphas")
        code.declare_get(tensor_min(substitute(F, u, new_u)), "_get_min_inequality")
    code.declare_copy(destinations, sources, "_update_primal_dual")

    out.update(nU=nU, nG=nG, nF=nF)
    return out
