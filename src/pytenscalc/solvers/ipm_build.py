"""Symbolic part of the primal-dual interior-point method (port of ``ipmPD_CStimesLambda.m``).

The method minimizes ``f(u)`` subject to ``G(u) = 0`` and ``F(u) >= 0`` for a vector ``u``. Its
Newton system, with the Lagrangian ``L = f - lambda'F + nu'G``, is (``tenscalc/doc/ipm.tex``)::

    [ L_uu + aU I    G_u'      -F_u' diag(lambda) ] [dU     ]   [ -L_u             ]
    [ G_u           -aE I       0                 ] [dNu    ] = [ -G               ]
    [ -diag(lambda) F_u  0     -diag(F lambda)    ] [dLambda]   [ lambda F - mu    ]

where ``aU`` and ``aE`` are the small constants of ``initial_regularization``. The update of ``lambda``
is multiplicative: ``lambda (1 + alpha dLambda)``. With ``affine_step=True``, an affine direction
(the same system with ``mu = 0``) comes first: the solver loop sets ``mu`` from the gap it would
reach, and the right-hand side of the combined direction adds Mehrotra's correction
``(F_u dU_a) lambda dLambda_a`` to the last block (``ipmPD_CS.m``). :func:`declare_ipm` declares, in a
:class:`~pytenscalc.codegen.core.computation.Computation`, the sets, gets and copies that the solver loop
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
(the duals take the primal step with ``same_step=True``; with ``False``, the loop halves their
own step until the pivots of ``Lambda`` are positive, ``_get_min_dual_matrices``). The solver loop
counts an ``n`` by ``n`` matrix inequality as ``n`` inequalities. With ``affine_step=True``, the
affine direction is the HKM direction with ``mu = 0`` (``dLambda_a = -Lambda - sym(inv(M) dM_a
Lambda)``), the gap
after the affine step adds ``tr(M Lambda)`` at the new point, and Mehrotra's correction
``C = sym(inv(M) dM_a dLambda_a)`` enters the first block of the right-hand side as
``-tr(C M_i)`` and the step of ``Lambda`` as ``-C``.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

from ..codegen.core.computation import Computation
from ..symbolic.arithmetic import (
    largest_step,
    maximum,
    minimum,
    norminf,
    tensor_min,
    tensor_sum,
    where,
)
from ..symbolic.componentwise import abs as tc_abs
from ..symbolic.componentwise import double, heaviside, log, single
from ..symbolic.constructors import constant, eye, ones, variable, zeros
from ..symbolic.gradient import gradient
from ..symbolic.linalg import ldl, ldl_d, ldl_l, lu, solve
from ..symbolic.node import Expression
from ..symbolic.shaping import concatenate, diag, repmat, reshape
from ..symbolic.substitute import substitute
from ..symbolic.tprod import tprod
from .options import TINY, OptimizeOptions, checks_signs_at_exit

# pivots within this times the largest entry of the matrix are neither positive nor negative
# (wrong_inertia)
INERTIA_TOLERANCE = 1e-9
LARGEST_PIVOT = 1e30  # check_inertia takes larger pivots, or NaN, as a factorization that failed
# of the term DAMPING mu sum(F) of the barrier function (line_search="filter"; Section 3.7 of the paper
# of pytenscalc.solvers.filter_search): without it, the barrier function has no minimum when an
# inequality can grow for ever at no cost, and the iterates drift
DAMPING = 1e-5
DUAL_SAFEGUARD = 1e10  # the duals stay within this factor of mu / F (line_search="filter")
NO_STEP_LIMIT = 1e10  # largest step along the direction when no scalar inequality limits it


def wrong_inertia(
    diagonal: Expression,
    blocks: list[Expression],
    positive_max: int,
    negative_max: int,
    tolerance: float = INERTIA_TOLERANCE,
) -> Expression:
    """Whether an LDL factorization's diagonal has more clearly positive or more clearly negative
    entries than a local solution allows (``check_inertia``).

    Flat directions of convex problems give pivots that are 0 but for rounding, so pivots small
    with respect to the entries of the matrix count as neither sign. The entries, not the pivots,
    set the scale: eliminating an equality first leaves a pivot of ``1 / delta_G`` (1e9 with the
    default multiple), next to which wrong pivots of the order of the Hessian would look small.

    A pivot within the tolerance of 0 counts as neither sign, since rounding may have chosen it: the
    flat directions of a convex problem. But the pivot of an equality eliminated first is its
    multiple, as small as those, with a sign that means something: ``[[t, a], [a, b]]`` with a small
    ``t`` has one positive and one negative eigenvalue, and its pivots are ``t`` and about
    ``-a^2 / t``, huge and of the opposite sign. So as many small pivots of a sign count as there are
    huge ones of the other.

    Args:
        diagonal (Expression): the diagonal of the factorization, a vector.
        blocks (list[Expression]): the entries of the matrix that set the scale: the diagonals of
            the Hessians (the largest entries of a semidefinite one) and the constraints' Jacobians
            (a linear program has nothing else). The min-max solver's diagonal of the inequalities
            (``F / lambda``) must not be there: it grows without bound for inactive ones. Whole
            blocks, not slices of the matrix, for which ``c-blocks`` would write one instruction per
            entry.
        positive_max (int): the number of positive eigenvalues at a local solution.
        negative_max (int): the number of negative eigenvalues at a local solution.
        tolerance (float): pivots within this times the largest absolute entry of
            ``blocks`` count as neither sign (default ``INERTIA_TOLERANCE``, for double precision; the solvers pass
            ``options.threshold(INERTIA_TOLERANCE)``).

    Returns:
        Expression: a scalar, positive when the inertia is wrong, 0 when it is right, and negative
        (in Python, NaN) when the factorization failed, which shows neither.
    """
    n = diagonal.size
    size = norminf(_stack([reshape(norminf(b), (1,)) for b in blocks if b.size > 0]))
    threshold = repmat(reshape(tolerance * size, (1,)), (n,))
    huge = repmat(reshape(size / math.sqrt(tolerance), (1,)), (n,))

    above = tensor_sum(heaviside(diagonal))  # pivots above 0; one that is 0 counts as 1/2

    def excess(pivots: Expression, right_sign: Expression, most: int) -> Expression:
        """Whether more than ``most`` of ``pivots`` are positive: the clear ones, and the small ones
        with a partner. ``right_sign`` is the number above 0."""
        clear = tensor_sum(heaviside(pivots - threshold))
        partners = tensor_sum(heaviside(-pivots - huge))
        # 0.75: a pivot that is 0 adds 1/2 at most
        return heaviside(clear + minimum(right_sign - clear, partners) - (most + 0.75))

    # a factorization that failed (NaN or infinite pivots) shows nothing: negative (in Python, NaN)
    failed = 1 - heaviside(LARGEST_PIVOT - norminf(diagonal))
    wrong = excess(diagonal, above, positive_max) + excess(-diagonal, n - above, negative_max)
    return wrong - 10 * failed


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


def hkm_newton_terms(
    factor_m: Expression, m_u: Expression, dual: Expression
) -> tuple[Expression, Expression, Expression]:
    """Terms of the HKM direction of a matrix inequality ``M`` positive definite in the Newton
    system, once its dual step is eliminated (module's docstring).

    Args:
        factor_m (Expression): the LDL factorization of ``M`` (``n`` by ``n``).
        m_u (Expression): the derivatives ``M_i`` of ``M`` in the variables, shape ``(n, n, nU)``.
        dual (Expression): the dual matrix ``Lambda``, shape ``(n, n)``.

    Returns:
        tuple[Expression, Expression, Expression]: ``K`` (``K_ij = tr(M_i inv(M) M_j Lambda)``,
        symmetrized, shape ``(nU, nU)``), ``g`` (``g_i = tr(inv(M) M_i)``, shape ``(nU,)``) and
        ``tr(Lambda M_i)`` (shape ``(nU,)``).
    """
    n = factor_m.shape[0]
    inv_m_m_u = solve(factor_m, m_u)  # inv(M) M_j, shape: (n, n, nU)
    times_dual = tprod(inv_m_m_u, (1, -1, 3), dual, (-1, 2))  # inv(M) M_j Lambda
    coupling = tprod(m_u, (-2, -1, 1), times_dual, (-1, -2, 2))  # shape: (nU, nU)
    trace_inv_m_m_u = tprod(inv_m_m_u, (-1, -2, 1), eye(n, n), (-1, -2))  # shape: (nU,)
    trace_dual_m_u = tprod(dual, (-1, -2), m_u, (-1, -2, 1))  # shape: (nU,)
    return (coupling + coupling.T) / 2, trace_inv_m_m_u, trace_dual_m_u


def hkm_dual_step(
    factor_m: Expression,
    m_u: Expression,
    dual: Expression,
    du: Expression,
    mu: Expression | None,
) -> tuple[Expression, Expression]:
    """The HKM step of a dual matrix, ``mu inv(M) - Lambda - sym(inv(M) dM Lambda)`` with
    ``dM = M_u du`` (module's docstring).

    Args:
        factor_m (Expression): the LDL factorization of ``M`` (``n`` by ``n``).
        m_u (Expression): the derivatives of ``M`` in the variables, shape ``(n, n, nU)``.
        dual (Expression): the dual matrix ``Lambda``, shape ``(n, n)``.
        du (Expression): the step of the variables, shape ``(nU,)``.
        mu (Expression | None): the barrier parameter; ``None`` for ``mu = 0`` (the affine
            direction).

    Returns:
        tuple[Expression, Expression]: the step of ``Lambda`` and ``inv(M) dM``, both of shape
        ``(n, n)``.
    """
    n = factor_m.shape[0]
    m_du = tprod(m_u, (1, 2, -1), du, (-1,))  # dM, shape: (n, n)
    inv_m_dm = solve(factor_m, m_du)  # inv(M) dM, shape: (n, n)
    product = inv_m_dm @ dual  # inv(M) dM Lambda
    if mu is None:
        return -dual - (product + product.T) / 2, inv_m_dm
    return mu * solve(factor_m, eye(n, n)) - dual - (product + product.T) / 2, inv_m_dm


def direction_error(
    matrix: Expression, dx: Expression, right: Expression, options: OptimizeOptions
) -> Expression:
    """The error of the Newton direction that the solver's loop tests (option
    ``relative_direction_error``).

    Args:
        matrix (Expression): the Newton matrix ``W``, shape (n, n).
        dx (Expression): the direction, shape (n,).
        right (Expression): the right-hand side ``b``, shape (n,).
        options (OptimizeOptions): the options.

    Returns:
        Expression: ``|W dx - b|`` (infinity norm), or, with ``relative_direction_error``, that
        norm over ``| |W| |dx| | + |b|``; a scalar.
    """
    error = norminf(matrix @ dx - right)
    if not options.relative_direction_error:
        return error
    size = norminf(tc_abs(matrix) @ tc_abs(dx)) + norminf(right)
    return error / maximum(size, TINY[options.precision])


VANISHING_ROW = 1e-8
"""The sum of the squares of an equality's gradient below which the equality's multiple is not scaled
by it (:func:`equalities_block`)."""


def equalities_block(
    add_eye_eq: Expression, jacobian: Expression, options: OptimizeOptions
) -> Expression:
    """The equalities' diagonal block of the Newton matrix: minus a multiple of the identity,
    scaled per row with ``regularization="inertia_refinement"``. The min-max solver negates the multiple of the
    maximizer's equalities, since their pivots are positive.

    Args:
        add_eye_eq (Expression): the multiple, a scalar.
        jacobian (Expression): the equalities' Jacobian, shape (nG, n).
        options (OptimizeOptions): the options.

    Returns:
        Expression: ``-add_eye_eq * I``, or, with ``regularization="inertia_refinement"``, the
        diagonal matrix of ``-add_eye_eq`` times the sum of the squares of each row of ``jacobian``,
        or times 1 for a row of nearly zero (``VANISHING_ROW``), which would make the Newton matrix
        singular: the gradient of ``x[0]**2 + x[1]**2 - 1`` at 0; shape (nG, nG).
    """
    rows = jacobian.shape[0]
    if not options.inertia_refinement:
        return -add_eye_eq * eye(rows, rows)
    row_sizes = tprod(jacobian * jacobian, (1, -1))  # shape: (nG,)
    row_sizes = row_sizes + heaviside(VANISHING_ROW - row_sizes)
    return diag(-add_eye_eq * row_sizes)


def pivot_counts(diagonal: Expression, strict: bool) -> list[Expression]:
    """The numbers of positive and of negative pivots of an LDL factorization, which the solver's
    loop compares with the desired inertia.

    ``heaviside`` counts a zero pivot as one half in both numbers, so a factorization that failed
    can have the desired ones. With ``strict``, zeros count in neither number, so that the multiples
    grow. NaN counts in neither in C, and makes the numbers NaN in Python.

    Args:
        diagonal (Expression): the diagonal of the factorization, shape (n,).
        strict (bool): whether zeros and NaN count in neither number (the min-max solver, and
            ``regularization="inertia_refinement"``, whose multiples start at 0).

    Returns:
        list[Expression]: the two numbers, scalars.
    """
    smallest = 1e-30 if strict else 0.0  # so that heaviside(0 - smallest) is 0, not 1/2
    signs = [heaviside(pivots - smallest) for pivots in (diagonal, -diagonal)]
    return [tensor_sum(sign) for sign in signs]


def newton_operand(x: Expression, options: OptimizeOptions) -> Expression:
    """A matrix to factor, or a right-hand side, of the Newton system: in single precision with
    ``precision="mixed"``, else unchanged."""
    return single(x) if options.precision == "mixed" else x


def newton_factor(matrix: Expression, options: OptimizeOptions) -> Expression:
    """The factorization of the Newton matrix (option ``factorization``): LDL, or LU with the guard
    of its pivots.

    Args:
        matrix (Expression): the Newton matrix, shape (n, n).
        options (OptimizeOptions): the options.

    Returns:
        Expression: the factorization of its :func:`newton_operand`.
    """
    operand = newton_operand(matrix, options)
    if options.factorization != "lu":
        return ldl(operand)
    return lu(
        operand,
        options.threshold(options.lu_pivot_threshold),
        options.threshold(options.stage_lu_pivot_threshold),
    )


def newton_solve(factor: Expression, right: Expression, options: OptimizeOptions) -> Expression:
    """The solution of the Newton system: solved in single precision with ``precision="mixed"``,
    and returned in double.

    Args:
        factor (Expression): the factorization of the Newton matrix (of its
            :func:`newton_operand`).
        right (Expression): the right-hand side, shape (n,).
        options (OptimizeOptions): the options.

    Returns:
        Expression: the solution, shape (n,).
    """
    solution = solve(factor, newton_operand(right, options))
    return double(solution) if options.precision == "mixed" else solution


def declare_refined_direction(
    code: Computation,
    newton_matrix: Expression,
    factor: Expression,
    right: Expression,
    options: OptimizeOptions,
) -> Expression:
    """Declare the Newton direction as a variable, so that the solver's loop decides when to refine
    it (``regularization="inertia_refinement"``, and ``factorization="lu"``): the copies ``_compute_direction`` and ``_refine_direction``
    and the get ``_get_relative_direction_error``.

    Args:
        code (Computation): where the declarations go.
        newton_matrix (Expression): the Newton matrix ``W``, shape (n, n).
        factor (Expression): its factorization (:func:`newton_factor`).
        right (Expression): the right-hand side ``b``, shape (n,).
        options (OptimizeOptions): the options.

    Returns:
        Expression: the direction, a variable of shape (n,).
    """
    dx = variable("dx__", newton_matrix.shape[0])
    code.declare_copy(dx, newton_solve(factor, right, options), "_compute_direction")
    residual = right - newton_matrix @ dx
    # one step of iterative refinement, with the same factors
    code.declare_copy(dx, dx + newton_solve(factor, residual, options), "_refine_direction")
    code.declare_get(
        norminf(residual) / maximum(norminf(right), TINY[options.precision]),
        "_get_relative_direction_error",
    )
    return dx


def _variables_of(vector: Expression) -> list[Expression]:
    """The variables that a vector stacks: itself, or the pieces of a concatenation of vectors."""
    return [vector] if vector.kind == "variable" else list(vector.operands)


def _packed_gradient(f: Expression, variables: list[Expression]) -> Expression:
    """The gradient with respect to the vector that stacks some vectors, along the last axis."""
    return concatenate([gradient(f, v) for v in variables], axis=f.ndim)


def _pieces(vector: Expression, variables: list[Expression]) -> list[Expression]:
    """A vector cut into pieces with the sizes of some vectors, in order."""
    if len(variables) == 1:
        return [vector]
    ends = [sum(v.size for v in variables[: k + 1]) for k in range(len(variables))]
    return [vector[end - v.size : end] for v, end in zip(variables, ends)]


def _block_matrix(rows: list[list[Expression]]) -> Expression:
    """Matrix from blocks (no block may have size 0)."""
    stacked = [row[0] if len(row) == 1 else concatenate(row, axis=1) for row in rows]
    return stacked[0] if len(stacked) == 1 else concatenate(stacked, axis=0)


def _stack(pieces: list[Expression]) -> Expression:
    """Vector from pieces, leaving out pieces of size 0."""
    kept = [p for p in pieces if p.size > 0]
    return kept[0] if len(kept) == 1 else concatenate(kept, axis=0)


@dataclasses.dataclass
class RestorationTerms:
    """What the Newton system of ``line_search="filter"`` shares with its restoration phase
    (:mod:`pytenscalc.solvers.restoration`), a problem with another cost and more variables, which
    are eliminated from its Newton system: the variables that tell the two systems apart, and the
    parts of the optimization that the restoration's computations use.

    Attributes:
        active (Expression): a scalar variable, not 0 during a restoration.
        reference (Expression): the variable ``u_R``, shape (nU,).
        proximal (Expression): the variable ``zeta D^2``, shape (nU,).
        equality_diagonal (Expression): the variable subtracted from the diagonal of the equalities'
            block, shape (nG,); 0 in the optimization.
        equality_shift (Expression): the variable subtracted from their right-hand side ``-G``.
        variables (list[Expression]): the primal variables, which ``u`` stacks.
        u (Expression): the vector of primal variables.
        G (Expression): the equalities.
        F (Expression): the scaled inequalities, or size 0.
        F_u (Expression): their Jacobian.
        nu (Expression): the multipliers of the equalities.
        lambda_ (Expression): those of the inequalities, or size 0.
        lagrangian_u (Expression): the gradient of the Lagrangian, of the problem that ``active``
            chooses.
        dx (Expression): the direction, in ``u``, ``nu`` and (relative) ``lambda_``.
        alphas (tuple[Expression, Expression, Expression]): the steps of the primal variables, of
            ``nu`` and of ``lambda_``.
    """

    active: Expression
    reference: Expression
    proximal: Expression
    equality_diagonal: Expression
    equality_shift: Expression
    variables: list[Expression]
    u: Expression
    G: Expression
    F: Expression
    F_u: Expression
    nu: Expression
    lambda_: Expression
    lagrangian_u: Expression
    dx: Expression
    alphas: tuple[Expression, Expression, Expression]


def declare_ipm(
    code: Computation,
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
        code (Computation): where the declarations go; the sets of ``u``, ``nu`` and ``lambda_`` must
            already be declared when they are not empty.
        u (Expression): vector of primal variables (a variable, or a concatenation of them).
        objective (Expression): the scalar cost, as a function of ``u``.
        equalities (Expression): vector ``G`` with the equality constraints ``G = 0``.
        inequalities (Expression): vector ``F`` with the inequality constraints ``F >= 0``.
        nu (Expression): vector of dual variables of the equalities (a variable, or size 0).
        lambda_ (Expression): vector of dual variables of the inequalities (a variable, a
            concatenation of them, or size 0).
        options (OptimizeOptions): the options.
        matrix_inequalities (list[Expression] | None): square matrices, functions of ``u``,
            whose symmetric parts must be positive definite (log-det barrier, see the module's
            docstring).

    Returns:
        dict[str, Any]: the expressions that output expressions may use, by TensCalc's name
        without the trailing ``_`` (``Hess`` for ``Hess_``), and the sizes ``nU``, ``nG``,
        ``nF`` and ``nM`` (the sum of the sizes of the matrix inequalities). Those of the problem (``F``, ``G``, ``lambda``, ``nu``, ``mu``, ``Lf_u``,
        ``Lf_uu``) do not depend on the scaling options; those of the Newton system (``Hess``,
        ``dHess``, ``lHess``, ``b``, ``dx``) are of the scaled problem the solver works on. With
        ``line_search="filter"`` and equalities, ``restoration`` is the :class:`RestorationTerms`.
    """
    f = objective
    F = inequalities
    G = equalities
    # the symmetric parts, which are positive definite when x'Mx > 0 for every x != 0
    M = [(m + m.T) / 2 for m in matrix_inequalities or []]
    nU, nG, nF = u.size, G.size, F.size
    variables = _variables_of(u)
    duals_F = _variables_of(lambda_) if nF > 0 else []
    nM = sum(m.shape[0] for m in M)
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
    if options.adds_multiples:
        add_eye_u = variable("addEye2HessianU__")
        add_eye_eq = variable("addEye2HessianEq__")
        code.declare_set(add_eye_u, "_set_add_eye_u")
        code.declare_set(add_eye_eq, "_set_add_eye_eq")
    else:
        add_eye_u = zeros(())
        add_eye_eq = zeros(())
    if options.adds_multiples:
        code.declare_get([add_eye_u], "_get_hessian_multiples")
    # added at the exit to the ratio F / lambda of each inequality (_right_inertia_at_exit)
    inequality_multiple: Expression = zeros(())
    if nF + nM > 0 and checks_signs_at_exit("optimize", options):
        inequality_multiple = variable("addEye2HessianIneq__")
        code.declare_set(inequality_multiple, "_set_add_eye_ineq")
    out["addEye2HessianU"] = add_eye_u
    out["addEye2HessianEq"] = add_eye_eq

    code.declare_get(f, "_get_cost")

    # Lagrangian and its derivatives
    f_u = _packed_gradient(f, variables)
    lagrangian = f
    gap_M: Expression = zeros(())
    for m, dual in zip(M, duals_M):
        gap_M = gap_M + tensor_sum(dual * m)  # tr(Lambda M), both symmetric
    lagrangian = lagrangian - gap_M
    if nF > 0:
        F_u = _packed_gradient(F, variables)  # shape: (nF, nU)
        gap = tensor_sum(lambda_ * F)
        if options.line_search == "filter":
            lagrangian = lagrangian - tensor_sum((lambda_ - DAMPING * mu) * F)
        else:
            lagrangian = lagrangian - gap
    else:
        F_u = zeros(0, nU)
    if nG > 0:
        G_u = _packed_gradient(G, variables)  # shape: (nG, nU)
        lagrangian = lagrangian + tensor_sum(nu * G)
    else:
        G_u = zeros(0, nU)
    lagrangian_u = _packed_gradient(lagrangian, variables)  # shape: (nU,)
    lagrangian_uu = _packed_gradient(lagrangian_u, variables)  # shape: (nU, nU)
    restores = options.line_search == "filter" and nG > 0
    if restores:
        # the same Newton system serves the restoration phase, whose cost in u is
        # sum(proximal * (u - reference)**2) / 2
        restoration_active = variable("restorationActive__")
        reference = variable("restorationReference__", nU)
        proximal = variable("restorationProximal__", nU, nonneg=True)
        equality_diagonal = variable("restorationEqualityDiagonal__", nG)
        cost_u = where(restoration_active, proximal * (u - reference), f_u)
        cost_uu = where(restoration_active, diag(proximal), _packed_gradient(f_u, variables))
        constraints_u = _packed_gradient(lagrangian - f, variables)
        lagrangian_u = cost_u + constraints_u
        lagrangian_uu = cost_uu + _packed_gradient(constraints_u, variables)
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
        init_destinations.extend(duals_F)
        init_sources.extend(_pieces(mu_ones / F, duals_F))
    else:
        mu_ones = zeros(0)
    for m, dual in zip(M, duals_M):
        init_destinations.append(dual)
        init_sources.append(solve(ldl(m), mu * eye(*m.shape)))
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
        block_eq = equalities_block(add_eye_eq, G_u, options)  # shape: (nG, nG)
        matrix0 = _block_matrix([[eye(nU, nU), G_u.T], [G_u, block_eq]])
        start_u = cost_u if restores else f_u
        right0 = -start_u if nF == 0 else F_u.T @ lambda_ - start_u
        solution0 = solve(ldl(matrix0), _stack([right0, zeros(nG)]))
        code.declare_copy(nu, solution0[nU:], "_init_dual_equalities_least_squares")
        code.declare_get(norminf(G), "_get_norminf_equalities")

    # step sizes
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

    # Newton step
    hessian_block = lagrangian_uu + add_eye_u * eye(nU, nU)
    right_u = -lagrangian_u
    affine_right_u = -lagrangian_u  # the right side with mu = 0, for the affine direction
    matrix_steps: list[tuple[Expression, Expression, Expression, Expression]] = []
    for m, dual in zip(M, duals_M):
        # HKM direction of the log-det barrier (module's docstring)
        factor_m = ldl(m)
        m_u = _packed_gradient(m, variables)  # shape: (n, n, nU)
        coupling, trace_inv_m_m_u, trace_dual_m_u = hkm_newton_terms(factor_m, m_u, dual)
        hessian_block = hessian_block + coupling
        right_u = right_u + mu * trace_inv_m_m_u - trace_dual_m_u
        affine_right_u = affine_right_u - trace_dual_m_u  # mu = 0
        matrix_steps.append((m, dual, factor_m, m_u))
    rows = [[hessian_block]]
    if nG > 0:
        rows[0].append(G_u.T)
        rows.append([G_u, block_eq - diag(equality_diagonal) if restores else block_eq])
    if nF > 0:
        F_u_lambda = diag(lambda_) @ F_u  # shape: (nF, nU)
        block_ineq = -diag((F + inequality_multiple * lambda_) * lambda_)  # shape: (nF, nF)
        rows[0].append(-F_u_lambda.T)
        if nG > 0:
            rows[1].append(zeros(nG, nF))
            rows.append([-F_u_lambda, zeros(nF, nG), block_ineq])
        else:
            rows.append([-F_u_lambda, block_ineq])
    newton_matrix = _block_matrix(rows)
    out["Hess"] = newton_matrix
    factor = newton_factor(newton_matrix, options)
    if options.factorization == "ldl":
        out["dHess"] = ldl_d(factor)
        out["lHess"] = ldl_l(factor)
    if options.factorization == "ldl" and not options.skips_inertia:
        counts = pivot_counts(out["dHess"], options.inertia_refinement)
        code.declare_get(counts, "_get_hessian_inertia")
    if options.check_inertia:
        code.declare_get(
            wrong_inertia(
                out["dHess"],
                [diag(hessian_block), G_u, F_u_lambda if nF > 0 else F_u],
                nU,
                nF + nG,
                options.threshold(INERTIA_TOLERANCE),
            ),
            "_get_wrong_inertia",
        )
    pieces = [right_u]
    filter_search = options.line_search == "filter"
    if filter_search and nM > 0:
        raise ValueError('line_search="filter" does not accept matrix inequalities')
    if nG > 0 and filter_search:
        # the second-order correction adds what the linearization of the equalities left
        equality_shift = variable("equalityShift__", nG)
        pieces.append(-G - equality_shift)
    elif nG > 0:
        pieces.append(-G)
    if nF > 0:
        pieces.append(lambda_ * F - mu_ones)
    corrections: list[Expression] = []  # Mehrotra's corrections of the dual matrices' steps
    if nF + nM > 0 and options.affine_step:
        # affine direction: the Newton direction with mu = 0 (ipmPD_CS.m; for the matrix
        # inequalities, the HKM direction with mu = 0, as in the report)
        affine_pieces = [affine_right_u]
        if nG > 0:
            affine_pieces.append(-G)
        if nF > 0:
            affine_pieces.append(lambda_ * F)
        dx_affine = newton_solve(factor, _stack(affine_pieces), options)
        du_affine = dx_affine[:nU]
        if options.inertia_refinement:
            # the affine direction, whose right side does not depend on the correction, tests the
            # accuracy of the factorization: no other solve does when it is accurate
            affine_right = _stack(affine_pieces)
            affine_residual = affine_right - newton_matrix @ dx_affine
            code.declare_get(
                norminf(affine_residual) / maximum(norminf(affine_right), TINY[options.precision]),
                "_get_relative_affine_error",
            )
        max_alphas_affine: list[Expression] = [constant(NO_STEP_LIMIT), constant(NO_STEP_LIMIT)]
        new_inequalities_affine: list[Expression] = []
        new_gap_affine: Expression = zeros(())
        if nF > 0:
            dlambda_affine = dx_affine[nU + nG :]  # relative, as dlambda below
            new_F_affine = substitute(F, variables, u + alpha_primal * du_affine)
            new_lambda_affine = lambda_ * (ones(nF) + alpha_dual_ineq * dlambda_affine)
            max_alphas_affine = [
                largest_step(F, F_u @ du_affine),
                largest_step(ones(nF), dlambda_affine),
            ]
            new_inequalities_affine.append(new_F_affine)
            new_gap_affine = tensor_sum(new_F_affine * new_lambda_affine)
            # Mehrotra's correction: the product of the affine changes of F and lambda
            mehrotra = (F_u @ du_affine) * lambda_ * dlambda_affine
            pieces[-1] = pieces[-1] + (mehrotra if weight is None else weight * mehrotra)
        new_matrices_affine: list[Expression] = []
        for m, dual, factor_m, m_u in matrix_steps:
            ddual_affine, inv_m_dm = hkm_dual_step(factor_m, m_u, dual, du_affine, None)
            new_m = substitute(m, variables, u + alpha_primal * du_affine)
            new_dual = dual + alpha_dual_ineq * ddual_affine
            new_gap_affine = new_gap_affine + tensor_sum(new_m * new_dual)
            # the duals take the primal step (same_step), as in the combined step
            new_matrices_affine += [new_m, dual + alpha_primal * ddual_affine]
            # Mehrotra's correction C = sym(inv(M) dM dLambda), of the affine changes; it
            # enters the right side as -tr(C M_j) and the step of the dual as -C
            correction = inv_m_dm @ ddual_affine
            correction = (correction + correction.T) / 2
            if weight is not None:
                correction = weight * correction
            right_u = right_u - tprod(correction, (-1, -2), m_u, (-1, -2, 1))
            corrections.append(correction)
        pieces[0] = right_u
        code.declare_get(max_alphas_affine, "_get_max_alphas_affine")
        code.declare_get(
            smallest_inequality(
                _stack(new_inequalities_affine) if nF > 0 else zeros(0), new_matrices_affine
            ),
            "_get_min_inequality_affine",
        )
        # rho: the gap after the affine step relative to the current gap;
        # sigma = rho ** affine_exponent
        code.declare_get(new_gap_affine / full_gap, "_get_rho")
    right = _stack(pieces)
    if options.inertia_refinement or options.factorization == "lu":
        dx = declare_refined_direction(code, newton_matrix, factor, right, options)
    else:
        dx = newton_solve(factor, right, options)
    out["b"] = right
    out["dx"] = dx
    code.declare_get(direction_error(newton_matrix, dx, right, options), "_get_direction_error")

    # update of the primal and dual variables
    du = dx[:nU]
    new_u = u + alpha_primal * du
    code.declare_get(tensor_sum(du * (hessian_block @ du)), "_get_curvature")
    destinations = list(variables)
    sources = _pieces(new_u, variables)
    if nG > 0:
        destinations.append(nu)
        sources.append(nu + alpha_dual_eq * dx[nU : nU + nG])
    if nF > 0:
        dlambda = dx[nU + nG :]
        destinations.extend(duals_F)
        sources.extend(_pieces(lambda_ * (ones(nF) + alpha_dual_ineq * dlambda), duals_F))
        code.declare_get(
            [largest_step(F, F_u @ du), largest_step(ones(nF), dlambda)], "_get_max_alphas"
        )
    elif nM > 0:
        # no closed form for the matrix inequalities: the line search halves the step
        code.declare_get([constant(NO_STEP_LIMIT), constant(NO_STEP_LIMIT)], "_get_max_alphas")
    new_matrices: list[Expression] = []
    new_duals: list[Expression] = []
    for k, (m, dual, factor_m, m_u) in enumerate(matrix_steps):
        ddual, _ = hkm_dual_step(factor_m, m_u, dual, du, mu)
        if corrections:
            ddual = ddual - corrections[k]
        destinations.append(dual)
        sources.append(dual + alpha_dual_ineq * ddual)
        new_matrices.append(substitute(m, variables, new_u))
        if options.same_step:  # the duals take the primal step
            new_matrices.append(dual + alpha_primal * ddual)
        else:  # their own step, searched by the loop (_get_min_dual_matrices)
            new_duals.append(dual + alpha_dual_ineq * ddual)
    if nF + nM > 0:
        code.declare_get(
            smallest_inequality(substitute(F, variables, new_u), new_matrices),
            "_get_min_inequality",
        )
    if filter_search:
        # the barrier function, the violation and the derivative of the first along the direction
        # (pytenscalc.solvers.filter_search)
        barrier, slope = f, tensor_sum(f_u * du)
        logarithms = zeros(())
        error = norminf(lagrangian_u)
        if nF > 0:
            logarithms = tensor_sum(log(F) - DAMPING * F)
            barrier = f - mu * logarithms
            slope = slope - mu * tensor_sum((F_u @ du) * (1 / F - DAMPING))
            error = maximum(error, norminf(F * lambda_ - mu_ones))
            bound = DUAL_SAFEGUARD * mu_ones / F
            smallest = mu_ones / (DUAL_SAFEGUARD * F)
            safe = minimum(maximum(lambda_, smallest), bound)
            code.declare_copy(duals_F, _pieces(safe, duals_F), "_safeguard_duals")
        violation = zeros(())
        if nG > 0:
            violation = tensor_sum(tc_abs(G))
            error = maximum(error, norminf(G))
            shift = alpha_primal * (G + equality_shift) + substitute(G, variables, new_u) - G
            code.declare_copy(equality_shift, shift, "_correct_equalities")
            code.declare_copy(equality_shift, zeros(nG), "_reset_equality_shift")
        code.declare_get([barrier, violation, slope], "_get_barrier")
        code.declare_get(
            [substitute(barrier, variables, new_u), substitute(violation, variables, new_u)],
            "_get_barrier_trial",
        )
        if nF > 0:
            code.declare_get(error, "_get_barrier_error")
        if nG > 0:
            # what the restoration phase reads and sets (pytenscalc.solvers.restoration), with the
            # sum of the (damped) logarithms apart from its factor mu, which that phase changes
            smallest = smallest_inequality(F, []) if nF > 0 else ones(())
            code.declare_get([f, logarithms, violation, smallest], "_get_merit")
            code.declare_get(norminf(nu), "_get_norminf_dual_equalities")
            code.declare_copy(nu, zeros(nG), "_reset_dual_equalities")
            out["restoration"] = RestorationTerms(
                active=restoration_active,
                reference=reference,
                proximal=proximal,
                equality_diagonal=equality_diagonal,
                equality_shift=equality_shift,
                variables=variables,
                u=u,
                G=G,
                F=F,
                F_u=F_u,
                nu=nu,
                lambda_=lambda_,
                lagrangian_u=lagrangian_u,
                dx=dx,
                alphas=(alpha_primal, alpha_dual_eq, alpha_dual_ineq),
            )
    if new_duals:
        code.declare_get(smallest_inequality(zeros(0), new_duals), "_get_min_dual_matrices")
    code.declare_copy(destinations, sources, "_update_primal_dual")

    out.update(nU=nU, nG=nG, nF=nF, nM=nM)
    return out
