"""Options of the interior-point solvers (port of ``lib/private/parameters4*.m``).

The defaults are mostly TensCalc's (they affect iteration counts); the main exception is
``regularization``. Each field gives the TensCalc name of the option.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..codegen.backends.c.c_backend import (
    MAX_OPERANDS_FOR_O1,
    MAX_OPERANDS_PER_FUNCTION,
    MIN_INSTRUCTIONS_FOR_LOOP,
    COptions,
)
from ..codegen.core.computation import PRECISIONS
from ..codegen.core.orderings import LDL_ORDERINGS
from ..codegen.core.rewrites import DEFAULT_ROUNDS, DEFAULT_RULES, OBJECTIVES, check_rules

MEASURED_OBJECTIVES: tuple[str, ...] = ("measured_memory", "measured_code_size")
"""The values of ``rewrite_objective`` that measure the generated code."""

REWRITE_OBJECTIVES: tuple[str, ...] = (*OBJECTIVES, *MEASURED_OBJECTIVES)
"""Every value of ``rewrite_objective``."""

MACHINE_EPSILON: dict[str, float] = {"double": 2.0**-52, "single": 2.0**-23, "mixed": 2.0**-23}
"""The machine epsilon of the Newton direction in each value of ``precision``."""

TINY: dict[str, float] = {"double": 1e-300, "single": 1e-30, "mixed": 1e-300}
"""A positive number far below any value of the computations, in each value of ``precision``:
the floor of the denominators of relative errors and sizes (1e-300 is 0 in single precision,
whose smallest normal number is 1.2e-38)."""


SOLVER_PRECISIONS: tuple[str, ...] = (*PRECISIONS, "mixed")
"""The values of ``precision``."""

LINE_SEARCHES: tuple[str, ...] = ("distance", "filter")
"""The values of ``line_search``: how ``tc.optimize`` chooses the length of a step."""

CONVEXITIES: tuple[str, ...] = ("detect", "assume", "ignore")
"""The values of ``convexity``: whether to leave out the inertia of a convex problem."""

REGULARIZATIONS: tuple[str, ...] = ("none", "fixed", "curvature", "inertia", "inertia_refinement")
"""The values of ``regularization``: whether multiples of the identity are added to the Newton
matrix, and how they are adjusted."""

FACTORIZATIONS: tuple[str, ...] = ("ldl", "lu")
"""The values of ``factorization`` in ``tc.optimize`` and ``tc.minmax``."""

EQUILIBRIUM_FACTORIZATIONS: tuple[str, ...] = ("lu", "normal_equations")
"""The values of ``factorization`` in ``tc.equilibrium``."""


def precision_threshold(value: float, precision: str) -> float:
    """A threshold on rounding errors, chosen for double precision, in another precision: the
    same power of the machine epsilon, rounded to one significant digit (in single precision,
    ``1e-7`` becomes ``8e-4``, ``1e-8`` becomes ``3e-4`` and ``1e-9`` becomes ``1e-4``).

    Args:
        value (float): the threshold in double precision (0 stays 0).
        precision (str): ``"double"`` (the value unchanged), ``"single"`` or ``"mixed"``.

    Returns:
        float: the threshold.
    """
    if precision == "double" or value <= 0:
        return value
    power = math.log(value) / math.log(MACHINE_EPSILON["double"])
    return float(f"{MACHINE_EPSILON[precision] ** power:.0e}")


@dataclass(frozen=True)
class OptimizeOptions:
    """Options of :func:`pytenscalc.solvers.optimize` (``parameters4all.m``,
    ``parameters4optimize.m`` and ``class2optimizeCS.m``).

    Attributes:
        gradient_tolerance (float): largest infinity norm of the gradient of the Lagrangian at which
            the first-order optimality conditions hold (``gradTolerance``).
        equalities_tolerance (float): largest infinity norm of the equality constraints at which they
            hold (``equalTolerance``).
        gap_tolerance (float): duality gap that ends the optimization
            (``desiredDualityGap``). When the cost is so large that rounding keeps the gap above it,
            a gap of 1e-12 times the cost ends it too.
        scale_inequalities (bool): multiply each inequality by a constant so that it starts as
            ``1 >= 0`` (``scaleInequalities``).
        slack_inequalities (bool): give each inequality ``F >= 0`` a new variable, its slack ``s``,
            and solve with ``s >= 0`` and ``F == s`` instead, so that the starting point may violate
            the inequalities (as in Ipopt; not in TensCalc). Each solve starts the slacks at ``F``,
            or at 0.01 where ``F`` is smaller. Only in ``tc.optimize``, not for matrix inequalities.
            The Newton matrix is larger. ``F >= 0`` holds only at the solution, up to
            ``equalities_tolerance``: a cost with ``log(F)`` still needs a start with ``F > 0``. A
            nonlinear inequality becomes a nonlinear equality, so a convex problem is no longer one,
            and ``convexity="assume"`` is an error unless every inequality is linear.
        scale_cost (float): when nonzero, multiply the cost by a constant so that it starts at this
            value; the cost must not start at zero, or the solver stops with the reason
            ``CANNOT_SCALE_COST`` (``scaleCost``). ``gradient_tolerance`` and ``gap_tolerance``, and the
            smallest multiple of the Hessian, are multiplied by the same constant.
        mu_factor_fast (float): factor of the barrier parameter after good progress, with
            the equalities satisfied and a small gradient (``muFactorAggressive``).
        mu_factor_slow (float): factor of the barrier parameter after good progress with a
            large gradient (``muFactorConservative``).
        affine_step (bool | None): compute, without taking it, a step along the affine direction
            (the Newton direction with ``mu = 0``) before the step of each iteration (the opposite
            of ``skipAffine``). By default (``None``), only where ``tc.optimize`` proves that the
            problem is convex or takes it as such (``convexity``), except on the JAX backend and with
            ``line_search="filter"``; the solver's class has the choice made, ``True`` or ``False``. ``False`` by default in ``tc.equilibrium`` and ``tc.minmax``. The affine step sets
            ``mu`` to ``sigma * gap / nF`` with ``sigma`` the gap it would reach relative to the
            current one, raised to ``affine_exponent``, and the step that follows is along the
            direction with Mehrotra's correction, as ``ipmPD_CS.m``; the update of ``lambda`` stays
            multiplicative. An iteration whose affine step is too short to set ``mu`` from ``sigma``
            first raises ``mu`` to ``sigma * gap / nF`` when it is below, and after the step updates it
            as with ``affine_step=False`` (not in TensCalc, which keeps ``mu``). Not in the JAX loop.
        affine_exponent (int): exponent of the barrier update after an affine step, 2 or 3
            (``delta``); unused without ``affine_step``.
        weight_correction (bool): multiply Mehrotra's correction by the affine step ``alpha_a``
            (not in TensCalc): the correction cancels the second-order term of the
            complementarity only for a full step, and a step ``alpha`` with the whole correction
            leaves an error ``-alpha (1 - alpha) c``, largest after short affine steps. The affine
            step is then also searched more finely (``AFFINE_BISECTIONS``), since a short one
            weighs the correction less. ``True`` by default, but ``False`` in ``tc.equilibrium``;
            unused without ``affine_step``.
        affine_gradient_condition (bool): set ``mu`` from ``sigma`` only when the gradient is
            also small (at most ``gradient_tolerance``, or 1e-4 when larger, 1e-3 in the games),
            and otherwise update ``mu`` as with ``affine_step=False`` (not in TensCalc, whose choice
            from ``sigma`` looks at the complementarity alone); unused without ``affine_step``.
        min_step (float): smallest step of the line search (``alphaMin``).
        max_step (float): largest step of the line search (``alphaMax``).
        same_step (bool): same step for the primal and dual variables
            (``coupledAlphas``). With ``False``, the duals of the inequalities take the largest
            step that keeps them positive (for the dual matrices of matrix inequalities, not in
            TensCalc, a step halved until they are positive definite).
        line_search (str | None): how the solver chooses the length of a step. ``"distance"``
            takes the longest step that keeps the inequalities positive. ``"filter"``, only in
            ``tc.optimize``, also asks the step to reduce the cost (with the barrier) or the
            violation of the equalities, as Ipopt does (Wächter and Biegler, 2006), and decreases
            ``mu`` by Ipopt's rule (:mod:`pytenscalc.solvers.filter_search`). When no step does,
            it looks for a nearby point that violates the equalities less
            (:mod:`pytenscalc.solvers.restoration`), which adds up to 40% to the generated code of
            problems with equalities. It accepts neither ``affine_step`` nor matrix inequalities,
            and the backend ``jax`` runs it with ``loop="python"``; ``same_step`` and
            ``mu_factor_slow`` are then not used. By default (``None``), ``tc.optimize`` takes
            ``"filter"`` for a problem that it does not recognize as convex, and ``"distance"`` for
            the others and wherever the filter is not accepted: with matrix inequalities,
            ``affine_step=True`` or another ``regularization``, and on the backend ``jax``; the
            solver's class has the choice made. ``"distance"`` in ``tc.equilibrium`` and
            ``tc.minmax``.
        check_inertia (bool): when the exit tests pass, check that the Newton matrix (and, for a
            min-max, the maximizer's block) has the inertia of a local solution, and return
            ``WRONG_INERTIA`` instead of ``SUCCESS`` when it does not (default ``True``, ``False``
            for the equilibrium solver; not in TensCalc, whose solvers return success at any
            stationary point). It counts the signs of the pivots. With the default
            ``regularization`` of ``tc.optimize``, and with ``"inertia_refinement"`` or ``"fixed"`` in
            ``tc.minmax``, those of the last factorization, and if they are wrong, of up to three
            more (six with inequalities) with other multiples of the identity: the check then holds whatever the scale of
            the problem, and rounding in flat directions does not fail it. With
            the others, those of the last factorization: pivots within ``1e-9`` times the largest
            entry of the matrix (for a min-max, of its rows of the primal variables) then count as neither
            positive nor negative, so the flat directions of convex problems do not fail the check,
            except those that come from an equality. When the factorization failed, the check is skipped, and the
            printed summary says so. Left out when the problem is taken as convex (``convexity``).
            The equilibrium solver has no such inertia and refuses it.
        regularization_tolerance (float): the solver only stops once the multiple added to the
            Hessian is below this value (``addEye2HessianUtolerance``), or, with
            ``regularization="inertia_refinement"``, once this value gives the right inertia.
        relative_direction_error (bool): test the error of the Newton direction relative to the
            sizes of the system's terms, ``|W dx - b| / (| |W| |dx| | + |b|)`` (infinity norms;
            ``|W|`` and ``|dx|`` take the absolute values of the entries), instead of the absolute
            ``|W dx - b|`` (default ``False``, as TensCalc). With ``regularization`` ``"curvature"``
            or ``"inertia"``, the test raises the multiples of the identity when this error is above
            ``1e-7``; with the relative error, it no longer depends on the units of the variables
            and constraints. Not in TensCalc.
        regularization (str): the small multiples of the identity added to the Newton matrix, which
            keep it regular (``addEye2Hessian``), and how they are adjusted while solving
            (``adjustAddEye2Hessian``):
            ``"none"``, no multiples (a problem whose Newton matrix has pivots that are always 0
            is then refused, or its solves fail);
            ``"fixed"``, multiples that keep their initial values (``initial_regularization`` of
            ``solve``);
            ``"inertia_refinement"`` (the default, not in TensCalc), each adjusted for its own
            purpose: the Hessian's only from the number of positive pivots (0 when there are
            enough), the equalities' in proportion to the barrier parameter, raised only when the
            direction stays inaccurate after iterative refinement, and times the sum of the squares
            of each equality's row of the Jacobian, so that it follows the units of the equality
            (but for a row of nearly zero, where that sum is taken as 1);
            ``"curvature"`` (TensCalc's default), both from the curvature along the Newton
            direction and from the direction's error; or
            ``"inertia"`` (TensCalc's ``useInertia``), the same with the inertia of the Newton
            matrix, the numbers of its positive and negative pivots, read when the curvature is
            not positive. ``relative_direction_error`` does not change ``"inertia_refinement"``.
        convexity (str): a convex problem needs no inertia: every stationary point is a global
            minimum. With ``"detect"`` (the default), the solver generator tries to prove that the
            problem is convex (:mod:`~pytenscalc.solvers.convexity`) and, if it does, leaves out
            ``check_inertia`` and, with ``regularization="inertia_refinement"``, the counts of the
            pivots at each step. ``"assume"`` does it without a proof, on the user's word: on a
            problem that is not convex, the solver may then report a saddle point or a maximum as
            a solution. ``"ignore"`` never does it. The attribute ``convexity`` of the class says
            what was found, and why. Only in :func:`~pytenscalc.solvers.optimize`; not in TensCalc.
        refinement_steps (int): with ``regularization="inertia_refinement"``, the most steps of
            iterative refinement of the Newton direction, with the same factors.
        refinement_tolerance (float): with ``regularization="inertia_refinement"``, the direction is
            refined only while its residual relative to the right-hand side,
            ``|b - W dx| / |b|`` (infinity norms), is above this value.
        factorization (str): the factorization of the Newton matrix (``useLDL``): ``"ldl"``, for
            its symmetric form, or ``"lu"``, which finds pivots also where the diagonal is 0. LU
            does not give the inertia, so it needs ``check_inertia=False`` and a
            ``regularization`` that does not use the inertia: ``"none"``, ``"fixed"`` or, in
            ``tc.optimize``, ``"curvature"``. The solver then does not tell a minimum from
            another stationary point, unless the problem is convex.
        lu_pivot_threshold (float): with ``factorization="lu"``, the C backend, whose pivots are
            fixed when the code is generated, replaces each pivot smaller in absolute value than
            ``lu_pivot_threshold`` times the largest absolute value in its column of the Newton
            matrix ``W`` by that value, with its sign, instead of dividing by a pivot that may be 0
            near the solution (default ``1e-8``, about the square root of the machine precision, as
            SuperLU_DIST; 0 turns it off; not in TensCalc). The Python backends pivot at run time
            and ignore it.
        stage_lu_pivot_threshold (float): the same guard for the stage LU of ``c-blocks``
            (default 0, off: on the closed loop of the unicycle MPC-MHE, an equilibrium, it changed
            no solve and cost 1.12 times the time per Newton step; not in TensCalc).
        lu_refinement_steps (int): with LU, the most steps of iterative refinement of the Newton
            direction, ``dx += W \\ (b - W dx)`` with the same factors, which recover the accuracy
            lost to the perturbed pivots (default 2; 0 turns it off; not in TensCalc).
        lu_refinement_tolerance (float): with LU, the direction is refined only while its residual
            relative to the right-hand side, ``|b - W dx|_inf / |b|_inf``, is above this value
            (default 1e-8, above the residuals of up to 1e-10 left by unperturbed pivots; 0 refines
            every time; not in TensCalc).
        verbose_level (int): 0 and 1 silent (TensCalc's level 1 only adds the solve time, which
            pytenscalc always reports), 2 the progress of the build and a summary of each solve,
            3 a line per iteration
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
        c_reuse_memory (bool): backend ``c`` only: values local to a dependency group share
            memory slots (TensCalc's ``reuseMemory``); False gives each value a slot of its own
            (more memory, the same values).
        c_share_local_memory (bool): backend ``c`` only, with ``c_reuse_memory``: the local
            values of all groups share one region of slots (TensCalc's ``reuseLocalMemory``),
            not only those of each group: 10-24% fewer slots on the benchmarks.
        c_unroll_loops (int | None): backend ``c-blocks`` only: the generator unrolls the
            innermost loops by this factor (the same values); None (the default) unrolls by 8
            with MSVC's default flags, which have no ``-funroll-loops``, and not otherwise
            (``COptions.unroll_loops``).
        c_ldl_ordering (str): C backends only: the ordering of the Newton matrix's LDL
            factorization: ``"stages"`` (the default: on ``c-blocks``, ordered and factored on
            the stages of the matrix's blocks, ``codegen/core/stage_ldl.py``, where the matrix
            has stages, and so is the equilibrium solver's LU, its rows first permuted to put a
            nonzero on every diagonal entry, ``codegen/core/stage_lu.py``; elsewhere, and on
            ``c``, minimum degree), ``"minimum_degree"``
            (SuperLU's) or ``"grouped"`` (the grouped minimum degree, whose factor repeats stage
            by stage: 1.04 to 1.08 times the fill on the benchmarks).
        rewrite_rules (tuple[str, ...]): the rules of the e-graph of code generation that add
            alternative forms of the expressions before the cheapest is chosen, by name
            (:data:`pytenscalc.codegen.core.rewrites.RULES`); not in TensCalc. Not applied to
            expressions of more than 1000 nodes, which come from formulas written term by term,
            since the build would take minutes.
        rewrite_rounds (int): the most rounds of the rules: with more, a rule applies to the forms
            other rules added (a round adds at most one level of nested rewrites).
        rewrite_objective (str): what the choice among the forms minimizes: an estimate made
            before any code exists (``"estimated_operations"``, the arithmetic operations;
            ``"estimated_memory"``, the entries stored; ``"estimated_code_size"``, the nodes), or
            a measure of the generated code:
            ``"measured_memory"`` (memory slots on the C backends, entries on the Python ones) or
            ``"measured_code_size"`` (bytes of the source) generates the code with each estimate and
            keeps the best, which costs one more code generation per estimate.
        precision (str): the floating-point type of the generated computations: ``"double"``
            (the default, 64 bits) or ``"single"`` (32 bits, machine epsilon ``1.2e-7``; not in
            TensCalc), on the backends ``c``, ``c-blocks`` (``float`` in C) and the Python
            ones (float32 arrays; not on ``jax``). The solver loop keeps its scalars (the
            barrier parameter, the gap, the norms, the steps and the tests) in double, and the
            classes take and return float64 arrays either way. In single precision, the
            solver's thresholds on rounding errors (on the error of the Newton direction, the
            pivots counted by ``check_inertia``, and ``lu_pivot_threshold`` and
            ``lu_refinement_tolerance``) become the same power of the machine epsilon
            (:func:`precision_threshold`: ``1e-7`` becomes ``8e-4``); the tolerances of the
            solution (``gradient_tolerance``, ``equalities_tolerance``, ``gap_tolerance``) keep
            their values, which single precision may not reach on badly scaled problems
            (loosen them then), and ``min_step`` (``1e-7``) is already about the machine
            epsilon. With ``"mixed"``, only the factorization of the Newton matrix and the
            solves with it are in single precision, and everything else (the variables, the
            Newton matrix, the right-hand side) in double, with the thresholds of ``"single"``:
            it reaches the tolerances of the solution where ``"single"`` often does not.
    """

    gradient_tolerance: float = 1e-4
    equalities_tolerance: float = 1e-4
    gap_tolerance: float = 1e-5
    scale_inequalities: bool = True
    slack_inequalities: bool = False
    scale_cost: float = 0.0
    mu_factor_fast: float = 0.2
    mu_factor_slow: float = 0.95
    affine_step: bool | None = None
    affine_exponent: int = 3
    weight_correction: bool = True
    affine_gradient_condition: bool = False
    min_step: float = 1e-7
    max_step: float = 1.0
    same_step: bool = True
    line_search: str | None = None
    check_inertia: bool = True
    regularization_tolerance: float = 1e-6
    relative_direction_error: bool = False
    regularization: str = "inertia_refinement"
    convexity: str = "detect"
    refinement_steps: int = 2
    refinement_tolerance: float = 1e-8
    factorization: str = "ldl"
    lu_pivot_threshold: float = 1e-8
    stage_lu_pivot_threshold: float = 0.0
    lu_refinement_steps: int = 2
    lu_refinement_tolerance: float = 1e-8
    verbose_level: int = 2
    c_max_operands_per_function: int = MAX_OPERANDS_PER_FUNCTION
    c_max_operands_for_o1: int = MAX_OPERANDS_FOR_O1
    c_flags: tuple[str, ...] | None = None
    c_min_instructions_for_loop: int = MIN_INSTRUCTIONS_FOR_LOOP
    c_ldl_ordering: str = "stages"
    c_reuse_memory: bool = True
    c_share_local_memory: bool = True
    c_unroll_loops: int | None = None
    rewrite_rules: tuple[str, ...] = DEFAULT_RULES
    rewrite_rounds: int = DEFAULT_ROUNDS
    rewrite_objective: str = "estimated_operations"
    precision: str = "double"

    def __post_init__(self) -> None:
        self._check_common()
        self._check_choice("factorization", FACTORIZATIONS)
        self._check_choice("regularization", REGULARIZATIONS)
        if self.factorization == "lu":
            if self.check_inertia:
                raise ValueError(
                    'factorization="lu" does not give the inertia: it needs check_inertia=False'
                )
            if self.regularization in ("inertia", "inertia_refinement"):
                raise ValueError(
                    'factorization="lu" does not give the inertia, which '
                    f'regularization="{self.regularization}" uses: choose "none", "fixed" or, in '
                    'tc.optimize, "curvature"'
                )

    def _check_choice(self, name: str, values: tuple[str, ...]) -> None:
        """Check that an option has one of its values."""
        if getattr(self, name) not in values:
            raise ValueError(f"{name} must be one of {values} (not {getattr(self, name)!r})")

    def _check_common(self) -> None:
        """Check the options that every solver validates the same way."""
        check_rules(self.rewrite_rules)
        if self.rewrite_objective not in REWRITE_OBJECTIVES:
            raise ValueError(
                f"unknown rewrite_objective {self.rewrite_objective!r} "
                f"(the objectives: {list(REWRITE_OBJECTIVES)})"
            )
        if self.rewrite_rounds < 1:
            raise ValueError(f"rewrite_rounds must be at least 1 (not {self.rewrite_rounds})")
        if self.line_search is not None and self.line_search not in LINE_SEARCHES:
            raise ValueError(
                f"line_search must be one of {LINE_SEARCHES} (not {self.line_search!r})"
            )
        if self.line_search == "filter":
            if isinstance(self, (EquilibriumOptions, MinmaxOptions)):
                raise ValueError('line_search="filter" is only for tc.optimize')
            if self.affine_step or self.regularization != "inertia_refinement":
                raise ValueError(
                    'line_search="filter" needs affine_step=False and '
                    'regularization="inertia_refinement"'
                )
        if self.slack_inequalities and isinstance(self, (EquilibriumOptions, MinmaxOptions)):
            raise ValueError("slack_inequalities is only for tc.optimize")
        if self.affine_exponent not in (2, 3):
            raise ValueError(f"affine_exponent must be 2 or 3 (not {self.affine_exponent})")
        if self.c_ldl_ordering not in LDL_ORDERINGS:
            raise ValueError(
                f"c_ldl_ordering must be one of {LDL_ORDERINGS} (not {self.c_ldl_ordering!r})"
            )
        if self.convexity not in CONVEXITIES:
            raise ValueError(f"convexity must be one of {CONVEXITIES} (not {self.convexity!r})")
        if self.convexity == "assume" and isinstance(self, (EquilibriumOptions, MinmaxOptions)):
            raise ValueError('convexity="assume" is only for tc.optimize')
        if self.refinement_steps < 0:
            raise ValueError(f"refinement_steps must be >= 0 (not {self.refinement_steps})")
        if not self.refinement_tolerance >= 0:
            raise ValueError(f"refinement_tolerance must be >= 0 (not {self.refinement_tolerance})")
        for name in (
            "lu_pivot_threshold",
            "stage_lu_pivot_threshold",
            "lu_refinement_steps",
            "lu_refinement_tolerance",
        ):
            if not getattr(self, name) >= 0:
                raise ValueError(f"{name} must be >= 0 (not {getattr(self, name)})")
        if self.precision not in SOLVER_PRECISIONS:
            raise ValueError(
                f"precision must be one of {SOLVER_PRECISIONS} (not {self.precision!r})"
            )

    def threshold(self, value: float) -> float:
        """A threshold on rounding errors, chosen for double precision, in the options'
        precision (:func:`precision_threshold`).

        Args:
            value (float): the threshold in double precision.

        Returns:
            float: the threshold.
        """
        return precision_threshold(value, self.precision)

    def c_options(self) -> COptions:
        """The options of the C generators, from the ``c_*`` options (except ``c_flags``, which
        go to the compiler).

        Returns:
            COptions: the options.
        """
        return COptions(
            max_operands_per_function=self.c_max_operands_per_function,
            max_operands_for_o1=self.c_max_operands_for_o1,
            min_instructions_for_loop=self.c_min_instructions_for_loop,
            ldl_ordering=self.c_ldl_ordering,
            reuse_memory=self.c_reuse_memory,
            share_local_memory=self.c_share_local_memory,
            unroll_loops=self.c_unroll_loops,
        )

    @property
    def adds_multiples(self) -> bool:
        """bool: whether multiples of the identity are added to the Newton matrix."""
        return self.regularization != "none"

    @property
    def adjusts_multiples(self) -> bool:
        """bool: whether those multiples are adjusted while solving."""
        return self.regularization not in ("none", "fixed")

    @property
    def inertia_refinement(self) -> bool:
        """bool: whether each multiple is adjusted for its own purpose
        (``regularization="inertia_refinement"``)."""
        return self.regularization == "inertia_refinement"

    @property
    def refines_direction(self) -> bool:
        """bool: whether the solver's loop can refine the direction of an LU: ``factorization="lu"``
        with ``lu_refinement_steps > 0``."""
        return self.factorization == "lu" and self.lu_refinement_steps > 0

    @property
    def skips_inertia(self) -> bool:
        """bool: whether the multiples are adjusted without counting the pivots: a convex problem
        (``convexity="assume"``, also set when a proof was found) with ``inertia_refinement``."""
        return self.convexity == "assume" and self.inertia_refinement

    @property
    def code_precision(self) -> str:
        """str: the default precision of the computation
        (:class:`~pytenscalc.codegen.core.computation.Computation`): ``"double"`` with
        ``precision="mixed"``, whose conversions (``tc.single``) choose the single-precision
        part."""
        return "double" if self.precision == "mixed" else self.precision


@dataclass(frozen=True)
class EquilibriumOptions(OptimizeOptions):
    """Options of :func:`pytenscalc.solvers.equilibrium` (``parameters4all.m`` and
    ``parameters4equilibrium.m``): the fields of :class:`OptimizeOptions`, with these defaults
    changed.

    Attributes:
        affine_step (bool | None): ``False``.
        line_search (str | None): ``"distance"``.
        regularization (str): ``"none"``, the only value: the Newton matrix of an equilibrium is not
            symmetric, and TensCalc's multiples of the identity do not enter it either.
        weight_correction (bool): ``False``: with ``True``, more solves of the unicycle's MPC-MHE
            fail (48 of 370 instead of 24).
        factorization (str): ``"lu"`` (the default) factors the (non-symmetric) Newton matrix ``W``;
            ``"normal_equations"`` solves ``W'W dx = W'b`` with LDL (``useLDL``).
            Advised for sparse games: faster on ``python-sparse``, as fast on ``python-scipy``;
            for dense ones ``W'W`` is dense and LU is faster.
        lu_pivot_threshold, stage_lu_pivot_threshold, lu_refinement_steps, lu_refinement_tolerance:
            as in :class:`OptimizeOptions`.
    """

    affine_step: bool | None = False
    line_search: str | None = "distance"
    check_inertia: bool = False  # the equilibrium solver has no such inertia
    regularization: str = "none"
    weight_correction: bool = False
    factorization: str = "lu"

    def __post_init__(self) -> None:
        self._check_common()
        self._check_choice("factorization", EQUILIBRIUM_FACTORIZATIONS)
        self._check_choice("regularization", ("none",))
        if self.check_inertia:
            raise ValueError("check_inertia is not available for the equilibrium solver")


@dataclass(frozen=True)
class MinmaxOptions(OptimizeOptions):
    """Options of :func:`pytenscalc.solvers.minmax` (``parameters4all.m`` and
    ``parameters4minmax.m``): the fields of :class:`OptimizeOptions`, with these defaults changed.

    Attributes:
        affine_step (bool | None): ``False``.
        line_search (str | None): ``"distance"``.
        regularization (str): the multiples of the identity added to the Hessians in the minimizer's
            and the maximizer's variables and to the equality block: adjusted from the inertia of
            the Newton matrix and of the maximizer's block, with ``"inertia_refinement"`` (the
            default) or ``"inertia"`` (TensCalc's rule), as in :class:`OptimizeOptions`;
            ``"fixed"``, which keeps their initial values; or ``"none"``. There is no
            ``"curvature"``.
        regularization_tolerance (float): the solver only stops once the multiple added for
            the minimizer is below this value (``addEye2HessianUtolerance``).
        regularization_tolerance_max (float): same for the maximizer
            (``addEye2HessianDtolerance``).
        relative_direction_error (bool): as in :class:`OptimizeOptions`, but ``True`` by default:
            with ``"inertia"`` and the absolute error, the equalities' multiple grew until it broke
            the inertia, and the others with it. Unused by ``"inertia_refinement"``.
        repel_wrong_inertia (bool): with
            ``regularization="inertia_refinement"``, raise the minimizer's multiple until a
            stationary point that is not a local min-max repels the iterates (lines 7 and 8 of
            Algorithm 1 of Chinchilla, Yang and Hespanha, 2024). Without it, the solver never
            reports such a point as a solution either, but can stay at it until ``max_iter``. It
            costs a few more factorizations in the steps that need the maximizer's multiple.
            Not in TensCalc.
    """

    affine_step: bool | None = False
    line_search: str | None = "distance"
    repel_wrong_inertia: bool = False
    relative_direction_error: bool = True
    regularization_tolerance_max: float = 1e-6

    def __post_init__(self) -> None:
        super().__post_init__()
        self._check_choice("regularization", ("none", "fixed", "inertia", "inertia_refinement"))
        if self.repel_wrong_inertia and not self.inertia_refinement:
            raise ValueError('repel_wrong_inertia=True needs regularization="inertia_refinement"')


def checks_signs_at_exit(variant: str, options: OptimizeOptions) -> bool:
    """Whether the inertia at a solution is that of the signs of the pivots
    (``ipm_solver._right_inertia_at_exit``): with ``regularization="inertia_refinement"``, and with the fixed
    multiples of a min-max.

    Args:
        variant (str): ``"optimize"``, ``"equilibrium"`` or ``"minmax"``.
        options (OptimizeOptions): the options.

    Returns:
        bool: whether it is.
    """
    if variant == "equilibrium" or options.skips_inertia:
        return False
    fixed = variant == "minmax" and options.regularization == "fixed"
    return options.inertia_refinement or (
        fixed and options.check_inertia and options.factorization == "ldl"
    )
