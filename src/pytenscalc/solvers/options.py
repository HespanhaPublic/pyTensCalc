"""Options of the interior-point solvers (port of ``lib/private/parameters4*.m``).

The defaults are TensCalc's: they affect iteration counts. Each field gives the TensCalc name of the
option.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..codegen.backends.c.c_backend import (
    MAX_OPERANDS_FOR_O1,
    MAX_OPERANDS_PER_FUNCTION,
    MIN_INSTRUCTIONS_FOR_LOOP,
)
from ..codegen.core.orderings import LDL_ORDERINGS


@dataclass(frozen=True)
class OptimizeOptions:
    """Options of :func:`pytenscalc.solvers.optimize` (``parameters4all.m``,
    ``parameters4optimize.m`` and ``class2optimizeCS.m``).

    Attributes:
        grad_tolerance (float): largest infinity norm of the gradient of the Lagrangian at which
            the first-order optimality conditions hold (``gradTolerance``).
        equal_tolerance (float): largest infinity norm of the equality constraints at which they
            hold (``equalTolerance``).
        desired_duality_gap (float): duality gap that ends the optimization
            (``desiredDualityGap``).
        scale_inequalities (bool): multiply each inequality by a constant so that it starts as
            ``1 >= 0`` (``scaleInequalities``).
        scale_cost (float): when nonzero, multiply the cost by a constant so that it starts at this
            value; the cost must not start at zero (``scaleCost``).
        mu_factor_aggressive (float): factor of the barrier parameter after good progress, with
            the equalities satisfied and a small gradient (``muFactorAggressive``).
        mu_factor_conservative (float): factor of the barrier parameter after good progress with a
            large gradient (``muFactorConservative``).
        skip_affine (bool): skip the affine search direction (``skipAffine``, default ``True``,
            as ``ipmPD_CStimesLambda``). With ``False``, each iteration first takes a step along
            the affine direction (the Newton direction with ``mu = 0``), sets ``mu`` to
            ``sigma * gap / nF`` with ``sigma`` the gap it would reach relative to the current one,
            raised to ``delta``, and takes the step along the direction with Mehrotra's
            correction, as ``ipmPD_CS.m``; the update of ``lambda`` stays multiplicative. Not on
            the JAX backend.
        delta (int): exponent of the barrier update after an affine step, 2 or 3 (``delta``);
            unused when ``skip_affine``.
        alpha_min (float): smallest step of the line search (``alphaMin``).
        alpha_max (float): largest step of the line search (``alphaMax``).
        coupled_alphas (bool): same step for the primal and dual variables
            (``coupledAlphas``).
        add_eye_to_hessian (bool): add small multiples of the identity to the Newton matrix
            (``addEye2Hessian``).
        adjust_add_eye_to_hessian (bool): adjust those multiples while solving
            (``adjustAddEye2Hessian``).
        use_inertia (bool): adjust them from the inertia of the Newton matrix instead of the
            curvature (``useInertia``).
        check_inertia (bool): when the exit tests pass, check that the Newton matrix (and, for a
            min-max, the maximizer's block) has the inertia of a local solution, and return
            ``WRONG_INERTIA`` instead of ``SUCCESS`` when it does not (default ``True``, ``False``
            for the equilibrium solver; not in TensCalc, whose solvers return success at any
            stationary point). It costs almost nothing: it counts the signs of the pivots of the
            last factorization. Pivots within ``1e-9`` times the largest one count as neither positive nor
            negative, so the flat directions of convex problems do not fail the check. The
            equilibrium solver has no such inertia and refuses it.
        add_eye_to_hessian_tolerance (float): the solver only stops once the multiple added to the
            Hessian is below this value (``addEye2HessianUtolerance``).
        smaller_newton_matrix (bool): eliminate the inequality duals from the Newton matrix
            (``smallerNewtonMatrix``); only ``False`` is implemented.
        use_ldl (bool): factor the Newton matrix with LDL instead of LU (``useLDL``); only ``True``
            is implemented.
        verbose_level (int): 0 and 1 silent (TensCalc's level 1 only adds the solve time, which
            pytenscalc always reports), 2 a summary of each solve, 3 a line per iteration
            (``solverVerboseLevel``).
        c_max_operands_per_function (int): C backend only: long dependency groups are split
            into C functions that read at most this number of operands (as TensCalc's
            ``maxInstructionsPerFunction``, which counts instructions); smaller functions compile
            faster with ``-O1``.
        c_max_operands_for_o1 (int): C backend only: computations with more operands are
            compiled with ``-O0`` instead of ``-O1`` (faster to build, slower to run).
        c_flags (tuple[str, ...] | None): C backends only: the compiler's optimization flags,
            such as ``("-O3",)`` or ``("-Os",)`` (TensCalc's ``compilerOptimization``); default
            ``None``: ``-O1`` (with ``-funroll-loops`` on ``c-blocks``), or ``-O0`` above
            ``c_max_operands_for_o1`` operands.
        c_min_instructions_for_loop (int): C backend only: runs of at least this number of
            similar instructions, at constant steps in memory, are written as loops (TensCalc's
            ``minInstructions4loop``), and so are as many terms of a long instruction or
            entries of a copy; 0 writes no loops.
        c_ldl_ordering (str): C backends only: the ordering of the Newton matrix's LDL
            factorization: ``"stages"`` (the default: on ``c-blocks``, ordered and factored on
            the stages of the matrix's blocks, ``codegen/core/stage_ldl.py``, where the matrix
            has stages, and so is the equilibrium solver's LU, its rows first permuted to put a
            nonzero on every diagonal entry, ``codegen/core/stage_lu.py``; elsewhere, and on
            ``c``, minimum degree), ``"minimum_degree"``
            (SuperLU's) or ``"grouped"`` (the grouped minimum degree, whose factor repeats stage
            by stage: 1.04 to 1.08 times the fill on the benchmarks).
    """

    grad_tolerance: float = 1e-4
    equal_tolerance: float = 1e-4
    desired_duality_gap: float = 1e-5
    scale_inequalities: bool = True
    scale_cost: float = 0.0
    mu_factor_aggressive: float = 0.2
    mu_factor_conservative: float = 0.95
    skip_affine: bool = True
    delta: int = 3
    alpha_min: float = 1e-7
    alpha_max: float = 1.0
    coupled_alphas: bool = True
    add_eye_to_hessian: bool = True
    adjust_add_eye_to_hessian: bool = True
    use_inertia: bool = False
    check_inertia: bool = True
    add_eye_to_hessian_tolerance: float = 1e-6
    smaller_newton_matrix: bool = False
    use_ldl: bool = True
    verbose_level: int = 2
    c_max_operands_per_function: int = MAX_OPERANDS_PER_FUNCTION
    c_max_operands_for_o1: int = MAX_OPERANDS_FOR_O1
    c_flags: tuple[str, ...] | None = None
    c_min_instructions_for_loop: int = MIN_INSTRUCTIONS_FOR_LOOP
    c_ldl_ordering: str = "stages"

    def __post_init__(self) -> None:
        if self.smaller_newton_matrix:
            raise NotImplementedError("smaller_newton_matrix=True is not implemented (ipmPD_CS.m)")
        if not self.use_ldl:
            raise NotImplementedError("use_ldl=False is not implemented (ipmPD_CS.m)")
        if self.delta not in (2, 3):
            raise ValueError(f"delta must be 2 or 3 (not {self.delta})")
        if self.c_ldl_ordering not in LDL_ORDERINGS:
            raise ValueError(
                f"c_ldl_ordering must be one of {LDL_ORDERINGS} (not {self.c_ldl_ordering!r})"
            )


@dataclass(frozen=True)
class EquilibriumOptions(OptimizeOptions):
    """Options of :func:`pytenscalc.solvers.equilibrium` (``parameters4all.m`` and
    ``parameters4equilibrium.m``): the fields of :class:`OptimizeOptions`, with these defaults
    changed and ``use_inertia`` unused.

    Attributes:
        add_eye_to_hessian (bool): declare the multiples of the identity (``addEye2Hessian``,
            default ``False``). As in TensCalc, the full Newton matrix
            (``smaller_newton_matrix=False``) does not use them.
        adjust_add_eye_to_hessian (bool): adjust the second multiple from the error of the Newton
            direction (``adjustAddEye2Hessian``, default ``False``).
        add_eye_to_hessian_tolerance (float): ``addEye2Hessian1tolerance``.
        use_ldl (bool): solve the normal equations ``W'W dx = W'b`` with LDL instead of factoring
            the (non-symmetric) Newton matrix ``W`` with LU (``useLDL``, default ``False``).
            Advised for sparse games: faster on ``python-sparse``, as fast on ``python-scipy``;
            for dense ones ``W'W`` is dense and LU is faster.
        lu_pivot_threshold (float): with LU (``use_ldl=False``), the C backend, whose pivots are
            fixed when the code is generated, replaces each pivot smaller in absolute value than
            ``lu_pivot_threshold`` times the largest absolute value in its column of ``W`` by
            that value, with its sign, instead of dividing by a pivot that may be 0 near the
            solution (default ``1e-8``, about the square root of the machine precision, as
            SuperLU_DIST; 0 turns it off; not in TensCalc). The Python backends pivot at run time
            and ignore it.
        stage_lu_pivot_threshold (float): the same guard for the stage LU of ``c-blocks``
            (default 0, off: on the unicycle MPC-MHE's closed loop it changed no solve and cost
            1.12 times the time per Newton step; not in TensCalc).
        lu_refinement_steps (int): with LU, the most steps of iterative refinement of the Newton
            direction, ``dx += W \\ (b - W dx)`` with the same factors, which recover the accuracy
            lost to the perturbed pivots (default 2; 0 turns it off; not in TensCalc).
        lu_refinement_tolerance (float): with LU, the direction is refined only while its residual
            relative to the right-hand side, ``|b - W dx|_inf / |b|_inf``, is above this value
            (default 1e-8, above the residuals of up to 1e-10 left by unperturbed pivots; 0 refines
            every time; not in TensCalc).
    """

    add_eye_to_hessian: bool = False
    adjust_add_eye_to_hessian: bool = False
    check_inertia: bool = False  # the equilibrium solver has no such inertia
    use_ldl: bool = False
    lu_pivot_threshold: float = 1e-8
    stage_lu_pivot_threshold: float = 0.0
    lu_refinement_steps: int = 2
    lu_refinement_tolerance: float = 1e-8

    @property
    def refines_direction(self) -> bool:
        """Whether the solver can refine the Newton direction: LU with ``lu_refinement_steps > 0``
        (the generated code then has ``_refine_direction``)."""
        return not self.use_ldl and self.lu_refinement_steps > 0

    def __post_init__(self) -> None:
        if self.smaller_newton_matrix:
            raise NotImplementedError(
                "smaller_newton_matrix=True is not implemented (ipmPDeqlat_CS.m)"
            )
        if self.check_inertia:
            raise ValueError("check_inertia is not available for the equilibrium solver")
        if not self.lu_pivot_threshold >= 0:
            raise ValueError(f"lu_pivot_threshold must be >= 0 (not {self.lu_pivot_threshold})")
        if not self.stage_lu_pivot_threshold >= 0:
            raise ValueError(
                f"stage_lu_pivot_threshold must be >= 0 (not {self.stage_lu_pivot_threshold})"
            )
        if self.lu_refinement_steps < 0:
            raise ValueError(f"lu_refinement_steps must be >= 0 (not {self.lu_refinement_steps})")
        if not self.lu_refinement_tolerance >= 0:
            raise ValueError(
                f"lu_refinement_tolerance must be >= 0 (not {self.lu_refinement_tolerance})"
            )


@dataclass(frozen=True)
class MinmaxOptions(OptimizeOptions):
    """Options of :func:`pytenscalc.solvers.minmax` (``parameters4all.m`` and
    ``parameters4minmax.m``): the fields of :class:`OptimizeOptions`, with these defaults changed
    and ``use_inertia`` unused (the adjustment always uses the inertia).

    Attributes:
        add_eye_to_hessian (bool): add multiples of the identity to the Hessians in the minimizer's
            and the maximizer's variables and to the equality block (``addEye2Hessian``, default
            ``True``).
        adjust_add_eye_to_hessian (bool): adjust them from the inertia of the Newton matrix and of
            the maximizer's block (``adjustAddEye2Hessian``, default ``False``).
        add_eye_to_hessian_tolerance (float): the solver only stops once the multiple added for
            the minimizer is below this value (``addEye2HessianUtolerance``).
        add_eye_to_hessian_d_tolerance (float): same for the maximizer
            (``addEye2HessianDtolerance``).
    """

    adjust_add_eye_to_hessian: bool = False
    add_eye_to_hessian_d_tolerance: float = 1e-6
