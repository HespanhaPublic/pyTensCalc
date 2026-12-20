"""Symbolic part of the primal-dual interior-point method (port of ``ipmPD_CStimesLambda.m``).

The method minimizes ``f(u)`` subject to ``G(u) = 0`` and ``F(u) >= 0`` for a vector ``u``. Its
Newton system, with the Lagrangian ``L = f - lambda'F + nu'G``, is (``tenscalc/doc/ipm.tex``)::

    [ L_uu + aU I    G_u'      -F_u' diag(lambda) ] [dU     ]   [ -L_u             ]
    [ G_u           -aE I       0                 ] [dNu    ] = [ -G               ]
    [ -diag(lambda) F_u  0     -diag(F lambda)    ] [dLambda]   [ lambda F - mu    ]

where ``aU`` and ``aE`` are the small constants of ``add_eye_to_hessian``. The update of ``lambda``
is multiplicative: ``lambda (1 + alpha dLambda)``. With ``skip_affine=False``, an affine direction
(the same system with ``mu = 0``) comes first: the solver loop sets ``mu`` from the gap it would
reach, and the right-hand side of the combined direction adds Mehrotra's correction
``(F_u dU_a) lambda dLambda_a`` to the last block (``ipmPD_CS.m``). :func:`declare_ipm` declares, in a
:class:`~pytenscalc.codegen.core.csparse.CSparse`, the sets, gets and copies that the solver loop
(:mod:`pytenscalc.solvers.ipm_solver`) calls. Their names start with ``_`` and follow TensCalc's
(``setMu__`` is ``_set_mu``).

Matrix inequalities ``M(u)`` positive definite (``matrix_ge``, not in TensCalc's solvers; ``M`` is
replaced by its symmetric part, positive definite when ``x'Mx > 0`` for all ``x``) use the
log-det barrier, in primal-dual form (the HKM direction of semidefinite programming): each has a
symmetric dual matrix ``Lambda``, the Lagrangian gets ``-tr(Lambda M)`` and the central path is
``Lambda = mu inv(M)``. Linearized and symmetrized, that condition gives::

    dLambda = mu inv(M) - Lambda - sym(inv(M) dM Lambda),    dM = M_u dU

which is eliminated from the Newton system: the Hessian block gets
``K_ij = tr(M_i inv(M) M_j Lambda)`` (symmetric and positive semidefinite, ``M_i`` the derivative
of ``M`` in ``u_i``) and the first block of the right-hand side gets
``mu tr(inv(M) M_i) - tr(Lambda M_i)``. The duality gap adds ``tr(Lambda M)``. No closed form gives
the largest step that keeps ``M`` and ``Lambda`` positive definite: the line search halves the step
until the smallest pivot of their LDL factorizations, part of the smallest inequality, is positive
(the duals take the primal step, ``coupled_alphas=True``). The solver loop counts an ``n`` by
``n`` matrix inequality as ``n`` inequalities.
"""

from __future__ import annotations

from typing import Any

from ..codegen.core.csparse import CSparse
from ..symbolic.arithmetic import clp, norminf, tensor_min, tensor_sum
from ..symbolic.componentwise import abs as tc_abs
from ..symbolic.componentwise import heaviside
from ..symbolic.constructors import constant, eye, ones, variable, zeros
from ..symbolic.gradient import gradient
from ..symbolic.linalg import ldl, ldl_d, ldl_l, mldivide
from ..symbolic.node import Expression
from ..symbolic.shaping import concatenate, diag, repmat, reshape
from ..symbolic.substitute import substitute
from ..symbolic.tprod import tprod
from .options import OptimizeOptions

INERTIA_TOLERANCE = 1e-9  # pivots within this times the largest are neither positive nor negative
NO_STEP_LIMIT = 1e10  # largest step along the direction when no scalar inequality limits it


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


def declare_affine_gets(
    code: CSparse,
    max_alphas: list[Expression],
    new_inequalities: Expression,
    new_duals: Expression,
    gap: Expression,
) -> None:
    """Declare the gets of the affine step (``skip_affine=False``, ``ipmPD_CS.m``), which the
    solver loop calls before the combined step.

    Args:
        code (CSparse): where the declarations go.
        max_alphas (list[Expression]): the largest primal and dual steps along the affine
            direction that keep the inequalities and their duals positive (``getMaxAlphas_a__``).
        new_inequalities (Expression): the inequalities after a step of ``alpha_primal`` along the
            affine direction.
        new_duals (Expression): their duals after a step of ``alpha_dual_ineq``.
        gap (Expression): the duality gap ``lambda'F`` at the current point.
    """
    code.declare_get(max_alphas, "_get_max_alphas_affine")
    code.declare_get(tensor_min(new_inequalities), "_get_min_inequality_affine")
    # rho: the gap after the affine step relative to the current gap; sigma = rho ** delta
    code.declare_get(tensor_sum(new_inequalities * new_duals) / gap, "_get_rho")


def smallest_inequality(F: Expression, matrices: list[Expression]) -> Expression:
    """The smallest of the inequalities ``F`` and of the pivots of the LDL factorizations of the
    matrices of the matrix inequalities: positive when all hold strictly.

    Args:
        F (Expression): the inequalities, a vector (size 0 when there are none).
        matrices (list[Expression]): the symmetric matrices that must be positive definite.

    Returns:
        Expression: a scalar.
    """
    return tensor_min(_stack([F] + [ldl_d(ldl(m)) for m in matrices]))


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
    matrix_inequalities: list[Expression] | None = None,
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
        matrix_inequalities (list[Expression] | None): square matrices, functions of ``u``,
            whose symmetric parts must be positive definite (log-det barrier, see the module's
            docstring).

    Returns:
        dict[str, Any]: the expressions that output expressions may use, by TensCalc's name
        without the trailing ``_`` (``Hess`` for ``Hess_``), and the sizes ``nU``, ``nG``,
        ``nF`` and ``nM`` (the sum of the sizes of the matrix inequalities). Those of the problem (``F``, ``G``, ``lambda``, ``nu``, ``mu``, ``Lf_u``,
        ``Lf_uu``) do not depend on the scaling options; those of the Newton system (``Hess``,
        ``dHess``, ``lHess``, ``b``, ``dx``) are of the scaled problem the solver works on.
    """
    f = objective
    F = inequalities
    G = equalities
    # the symmetric parts, which are positive definite when x'Mx > 0 for every x != 0
    M = [(m + m.T) / 2 for m in matrix_inequalities or []]
    nU, nG, nF = u.size, G.size, F.size
    nM = sum(m.shape[0] for m in M)
    if nM > 0 and not options.skip_affine:
        raise NotImplementedError(
            "matrix inequalities need skip_affine=True (no affine step with the log-det barrier)"
        )
    if nM > 0 and not options.coupled_alphas:
        raise NotImplementedError(
            "matrix inequalities need coupled_alphas=True (their duals take the primal step)"
        )
    # duals of the matrix inequalities
    duals_M: list[Expression] = []
    for k, m in enumerate(M):
        dual = variable(f"Lambda{k + 1}__", m.shape)
        code.declare_set(dual, f"_set_Lambda{k + 1}")
        duals_M.append(dual)
    out: dict[str, Any] = {"u": u, "F": F, "G": G, "nu": nu, "lambda": lambda_}
    # duals of the problem as written; the solver's own are those of the scaled problem
    out["duals"] = {}

    if nF + nM > 0:
        # read before the scaling and the dual start, which divide by the inequalities
        code.declare_get(smallest_inequality(F, M), "_get_min_inequality_unscaled")

    # barrier parameter
    if nF + nM > 0:
        mu = variable("mu__")
        code.declare_set(mu, "_set_mu")
    else:
        mu = zeros(())

    # scaling: the solver works on scale_cost * f and scale_inequalities * F
    scale_inequalities: Expression = ones(nF)
    scale_cost: Expression = ones(())
    if nF > 0 and options.scale_inequalities:
        scale_inequalities = variable("scale4Ineq__", F.shape)
        code.declare_set(scale_inequalities, "_set_scale_inequalities")
        code.declare_copy(scale_inequalities, tc_abs(1 / F), "_scale_inequalities")
        F = scale_inequalities * F
    elif nM > 0 and options.scale_inequalities:
        # the loop calls it; the matrix inequalities are not scaled
        code.declare_copy(mu, mu, "_scale_inequalities")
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
    gap_M: Expression = zeros(())
    for m, dual in zip(M, duals_M):
        gap_M = gap_M + tensor_sum(dual * m)  # tr(Lambda M), both symmetric
    lagrangian = lagrangian - gap_M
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

    # initialization of the duals: lambda F = mu, Lambda = mu inv(M)
    init_destinations: list[Expression] = []
    init_sources: list[Expression] = []
    if nF > 0:
        mu_ones = repmat(reshape(mu, (1,)), (nF,))
        init_destinations.append(lambda_)
        init_sources.append(mu_ones / F)
    else:
        mu_ones = zeros(0)
    for m, dual in zip(M, duals_M):
        init_destinations.append(dual)
        init_sources.append(mldivide(ldl(m), mu * eye(*m.shape)))
    if nF + nM > 0:
        code.declare_copy(init_destinations, init_sources, "_init_dual_inequalities")
        full_gap = (gap if nF > 0 else zeros(())) + gap_M
        code.declare_get(
            [
                full_gap,
                smallest_inequality(F, M),
                smallest_inequality(lambda_ if nF > 0 else zeros(0), duals_M),
            ],
            "_get_gap_min_inequality_min_dual",
        )
    for k, dual in enumerate(duals_M):
        out[f"Lambda{k + 1}"] = out["duals"][f"Lambda{k + 1}"] = dual / scale_cost
    # the barrier problem of the scaled problem is that of the original with mu / scale_cost
    out["mu"] = mu / scale_cost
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
    right_u = -lagrangian_u
    matrix_steps: list[tuple[Expression, Expression, Expression, Expression]] = []
    for m, dual in zip(M, duals_M):
        # HKM direction of the log-det barrier (module's docstring)
        n = m.shape[0]
        factor_m = ldl(m)
        m_u = gradient(m, u)  # shape: (n, n, nU)
        inv_m_m_u = mldivide(factor_m, m_u)  # inv(M) M_j, shape: (n, n, nU)
        times_dual = tprod(inv_m_m_u, (1, -1, 3), dual, (-1, 2))  # inv(M) M_j Lambda
        coupling = tprod(m_u, (-2, -1, 1), times_dual, (-1, -2, 2))  # shape: (nU, nU)
        hessian_block = hessian_block + (coupling + coupling.T) / 2
        trace_inv_m_m_u = tprod(inv_m_m_u, (-1, -2, 1), eye(n, n), (-1, -2))  # shape: (nU,)
        trace_dual_m_u = tprod(dual, (-1, -2), m_u, (-1, -2, 1))  # shape: (nU,)
        right_u = right_u + mu * trace_inv_m_m_u - trace_dual_m_u
        matrix_steps.append((m, dual, factor_m, m_u))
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
    pieces = [right_u]
    if nG > 0:
        pieces.append(-G)
    if nF > 0:
        pieces.append(lambda_ * F - mu_ones)
    if nF > 0 and not options.skip_affine:
        # affine direction: the Newton direction with mu = 0 (ipmPD_CS.m)
        dx_affine = mldivide(factor, _stack(pieces[:-1] + [lambda_ * F]))
        du_affine = dx_affine[:nU]
        dlambda_affine = dx_affine[nU + nG :]  # relative, as dlambda below
        new_F_affine = substitute(F, u, u + alpha_primal * du_affine)
        new_lambda_affine = lambda_ * (ones(nF) + alpha_dual_ineq * dlambda_affine)
        declare_affine_gets(
            code,
            [clp(F, F_u @ du_affine), clp(ones(nF), dlambda_affine)],
            new_F_affine,
            new_lambda_affine,
            gap,
        )
        # Mehrotra's correction: the product of the affine changes of F and lambda
        pieces[-1] = pieces[-1] + (F_u @ du_affine) * lambda_ * dlambda_affine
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
    elif nM > 0:
        # no closed form for the matrix inequalities: the line search halves the step
        code.declare_get([constant(NO_STEP_LIMIT), constant(NO_STEP_LIMIT)], "_get_max_alphas")
    new_matrices: list[Expression] = []
    for m, dual, factor_m, m_u in matrix_steps:
        n = m.shape[0]
        m_du = tprod(m_u, (1, 2, -1), du, (-1,))  # dM, shape: (n, n)
        product = mldivide(factor_m, m_du) @ dual  # inv(M) dM Lambda
        ddual = mu * mldivide(factor_m, eye(n, n)) - dual - (product + product.T) / 2
        destinations.append(dual)
        sources.append(dual + alpha_dual_ineq * ddual)
        # the duals take the primal step (coupled_alphas)
        new_matrices += [substitute(m, u, new_u), dual + alpha_primal * ddual]
    if nF + nM > 0:
        code.declare_get(
            smallest_inequality(substitute(F, u, new_u), new_matrices), "_get_min_inequality"
        )
    code.declare_copy(destinations, sources, "_update_primal_dual")

    out.update(nU=nU, nG=nG, nF=nF, nM=nM)
    return out
