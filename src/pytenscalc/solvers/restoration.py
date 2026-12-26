"""The restoration phase of the filter line search (option ``line_search="filter"``), after
Section 3.3 of A. Wächter and L. T. Biegler, *On the implementation of an interior-point filter
line-search algorithm for large-scale nonlinear programming*, Mathematical Programming
106(1):25-57, 2006 (DOI 10.1007/s10107-004-0559-y).

When no step along the direction is accepted, the solver leaves the cost aside and looks for a point
near the current one, ``u_R``, that violates the equalities ``G(u) = 0`` less. It solves

    minimize    rho sum(p + n) + zeta/2 sum((D (u - u_R))^2)
    subject to  G(u) - p + n = 0,  p >= 0,  n >= 0,  F(u) >= 0

in ``u``, ``p`` and ``n``. For the best ``p`` and ``n``, the sum is the violation ``|G(u)|_1``; the
second term keeps ``u`` near ``u_R``. This is an optimization like any other, solved by the same
loop (:func:`~pytenscalc.solvers.ipm_solver.ipm_solve`), which stops as soon as the filter accepts
its iterate.

The two problems share one Newton system, in ``u`` and the multipliers ``nu`` of ``G`` and
``lambda`` of ``F``, so the generated code has a single factorization. In that of the restoration,
``p``, ``n`` and their multipliers ``z_p`` and ``z_n`` are eliminated: with
``dz_p = rho - nu - z_p - dnu`` and ``dz_n = rho + nu - z_n + dnu``, the linearized equalities become

    G_u du - (p / z_p + n / z_n) dnu = -(G - p + n) + (mu - p (rho - nu)) / z_p
                                                    - (mu - n (rho + nu)) / z_n

which has the form of those of the optimization with another diagonal and another right-hand side.
The variables of :class:`~pytenscalc.solvers.ipm_build.RestorationTerms` hold what differs. The
other computations of the restoration (its cost, its errors, its steps) have names that start with
``_restoration`` (:func:`declare_restoration`).
"""

from __future__ import annotations

import dataclasses
from typing import Any

from ..codegen.core.computation import Computation
from ..symbolic.arithmetic import largest_step, maximum, minimum, norminf, tensor_min, tensor_sum
from ..symbolic.componentwise import abs as tc_abs
from ..symbolic.componentwise import log, sqrt
from ..symbolic.constructors import ones, variable, zeros
from ..symbolic.node import Expression
from ..symbolic.shaping import concatenate
from ..symbolic.substitute import substitute
from .ipm_build import DAMPING, DUAL_SAFEGUARD, RestorationTerms, _pieces, _stack, _variables_of
from .options import OptimizeOptions

RHO = 1000.0  # the weight of the violation
PREFIX = "_restoration"  # of the names of its methods
# the methods of the optimization that the restoration calls: those of the Newton system
SHARED = frozenset(
    {
        "_compute_direction",
        "_refine_direction",
        "_get_relative_direction_error",
        "_get_hessian_inertia",
        "_get_norminf_dual_equalities",
        "_init_dual_equalities_least_squares",
        "_reset_dual_equalities",
        "_set_add_eye_u",
        "_set_add_eye_eq",
        "_set_alpha_primal",
        "_set_alpha_dual_equalities",
        "_set_alpha_dual_inequalities",
        "_set_mu",
    }
)


class RestorationSolver:
    """The restoration's part of a generated solver, with the names of the methods that the
    solver's loop calls: ``_get_cost`` is ``_restoration_get_cost`` of the optimization.

    Args:
        obj (Any): the instance of the optimization's class.

    Attributes:
        inertia_desired (tuple[int, int]): the inertia of the shared Newton matrix at a solution.
    """

    inertia_desired: tuple[int, int]

    def __init__(self, obj: Any) -> None:
        self._obj = obj
        n, n_equalities, n_inequalities = obj.sizes
        self.inertia_desired = (n, n_equalities + n_inequalities)

    def _set_add_eye_ineq(self, value: float) -> None:
        """Set the multiple of the inequalities of the shared Newton matrix, which has none when the
        optimization has no inequalities: those of the slacks are eliminated."""
        if self._obj.sizes[2] > 0:
            self._obj._set_add_eye_ineq(value)

    def __getattr__(self, name: str) -> Any:
        method = getattr(self._obj, f"{PREFIX}{name}", None)
        if method is None and name in SHARED:
            method = getattr(self._obj, name, None)
        if method is None:
            raise AttributeError(f"the restoration phase has no method {name}")
        return method


def restoration_options(options: OptimizeOptions) -> OptimizeOptions:
    """The options of the restoration of an optimization: its cost has a scale of its own, its
    inequalities are already scaled, and its solution needs no check."""
    return dataclasses.replace(
        options, scale_cost=0.0, scale_inequalities=False, check_inertia=False
    )


def declare_restoration(code: Computation, terms: RestorationTerms) -> None:
    """Declare the computations of the restoration phase in those of the optimization.

    Args:
        code (Computation): the computation of the optimization, where the declarations go.
        terms (RestorationTerms): its Newton system and the variables that adapt it.
    """
    u, G, F, nu, lambda_ = terms.u, terms.G, terms.F, terms.nu, terms.lambda_
    nU, nG, nF = u.size, G.size, F.size
    slacks = variable("restorationSlacks__", 2 * nG)  # p, then n
    slack_duals = variable("restorationSlackDuals__", 2 * nG)  # z_p, then z_n
    # what remains of G - p + n in the right-hand side, with the second-order corrections
    residual = variable("restorationResidual__", nG)
    mu = variable("mu__")
    if nF == 0:  # else the optimization sets it
        code.declare_set(mu, f"{PREFIX}_set_mu")
    p, n = slacks[:nG], slacks[nG:]
    alpha_primal, alpha_dual_eq, alpha_dual_ineq = terms.alphas

    # the start, from the optimization's iterate and barrier parameter, and the end
    code.declare_copy(
        [terms.active, terms.reference, terms.proximal],
        [ones(()), u, sqrt(mu) / maximum(tc_abs(u), ones(nU)) ** 2],
        f"{PREFIX}_begin",
    )
    code.declare_copy(
        [terms.active, terms.equality_diagonal, terms.equality_shift],
        [zeros(()), zeros(nG), zeros(nG)],
        f"{PREFIX}_end",
    )
    code.declare_copy(
        terms.variables, _pieces(terms.reference, terms.variables), f"{PREFIX}_return_to_reference"
    )
    # p and n on the central path for u = u_R, equations (33) and (34) of the paper
    mu_start = maximum(mu, norminf(G))
    half = (mu_start - RHO * G) / (2 * RHO)
    negative = half + sqrt(half**2 + mu_start * G / (2 * RHO))
    code.declare_copy(slacks, concatenate([G + negative, negative]), f"{PREFIX}_init_primal")
    duals = [*(_variables_of(lambda_) if nF > 0 else []), slack_duals]
    inequalities = _stack([F, slacks])
    all_duals = _stack([lambda_, slack_duals])
    code.declare_copy(
        [*duals, terms.equality_diagonal],
        [*_pieces(mu / inequalities, duals), (p * p + n * n) / mu],
        f"{PREFIX}_init_dual_inequalities",
    )

    # the errors of the first-order conditions
    # of the Lagrangian with respect to p and n
    slacks_u = RHO - concatenate([nu, -nu]) - slack_duals
    norm_gradient = maximum(norminf(terms.lagrangian_u), norminf(slacks_u))
    violation = G - p + n
    code.declare_get(norm_gradient, f"{PREFIX}_get_norminf_gradient")
    code.declare_get(norminf(violation), f"{PREFIX}_get_norminf_equalities")
    code.declare_get(
        [
            tensor_sum(all_duals * inequalities),
            tensor_min(inequalities),
            tensor_min(all_duals),
        ],
        f"{PREFIX}_get_gap_min_inequality_min_dual",
    )
    code.declare_get(tensor_min(inequalities), f"{PREFIX}_get_min_inequality_unscaled")
    complementarity = norminf(all_duals * inequalities - mu)
    error = maximum(maximum(norm_gradient, complementarity), norminf(violation))
    code.declare_get(error, f"{PREFIX}_get_barrier_error")

    # the Newton system: the diagonal and the right-hand side of the equalities
    z_p, z_n = slack_duals[:nG], slack_duals[nG:]
    eliminated = (mu - p * (RHO - nu)) / z_p - (mu - n * (RHO + nu)) / z_n

    def shift(remaining: Expression) -> Expression:
        return remaining - G - eliminated

    code.declare_copy(
        [residual, terms.equality_diagonal, terms.equality_shift],
        [violation, p / z_p + n / z_n, shift(violation)],
        f"{PREFIX}_reset_equality_shift",
    )
    # the direction of the variables eliminated
    du, dnu, dlambda = terms.dx[:nU], terms.dx[nU : nU + nG], terms.dx[nU + nG :]
    signed = concatenate([dnu, -dnu])
    dslack_duals = slacks_u - signed
    dslacks = (mu - slacks * (slack_duals + dslack_duals)) / slack_duals

    # the step
    new_u = u + alpha_primal * du
    new_slacks = slacks + alpha_primal * dslacks
    code.declare_get(
        [
            largest_step(inequalities, _stack([terms.F_u @ du, dslacks])),
            largest_step(_stack([ones(nF), slack_duals]), _stack([dlambda, dslack_duals])),
        ],
        f"{PREFIX}_get_max_alphas",
    )

    def after(expression: Expression) -> Expression:
        """An expression after the step."""
        moved = substitute(expression, terms.variables, new_u)
        return substitute(moved, [slacks], new_slacks)

    code.declare_get(tensor_min(after(inequalities)), f"{PREFIX}_get_min_inequality")
    corrected = alpha_primal * residual + after(violation)
    code.declare_copy(
        [residual, terms.equality_shift],
        [corrected, shift(corrected)],
        f"{PREFIX}_correct_equalities",
    )
    new_lambda = lambda_ * (ones(nF) + alpha_dual_ineq * dlambda)
    new_duals = _stack([new_lambda, slack_duals + alpha_dual_ineq * dslack_duals])
    code.declare_copy(
        [*terms.variables, slacks, nu, *duals],
        [
            *_pieces(new_u, terms.variables),
            new_slacks,
            nu + alpha_dual_eq * dnu,
            *_pieces(new_duals, duals),
        ],
        f"{PREFIX}_update_primal_dual",
    )
    bound = mu / inequalities
    safe = minimum(maximum(all_duals, bound / DUAL_SAFEGUARD), DUAL_SAFEGUARD * bound)
    code.declare_copy(duals, _pieces(safe, duals), f"{PREFIX}_safeguard_duals")

    # what the filter compares (pytenscalc.solvers.filter_search)
    move = u - terms.reference
    cost = RHO * tensor_sum(slacks) + 0.5 * tensor_sum(terms.proximal * move**2)
    barrier = cost - mu * (tensor_sum(log(inequalities)) - DAMPING * tensor_sum(F))
    slope = (
        RHO * tensor_sum(dslacks)
        + tensor_sum(terms.proximal * move * du)
        - mu * tensor_sum(_stack([terms.F_u @ du, dslacks]) / inequalities)
        + DAMPING * mu * tensor_sum(terms.F_u @ du)
    )
    violation_1 = tensor_sum(tc_abs(violation))
    code.declare_get(cost, f"{PREFIX}_get_cost")
    code.declare_get([barrier, violation_1, slope], f"{PREFIX}_get_barrier")
    code.declare_get([after(barrier), after(violation_1)], f"{PREFIX}_get_barrier_trial")
