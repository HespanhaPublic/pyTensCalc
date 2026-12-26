Differences from the published algorithms
=========================================

pyTensCalc's solvers are based on two papers:

.. [TC] J. P. Hespanha, "TensCalc: A toolbox to generate fast code to solve nonlinear constrained
   minimizations and compute Nash equilibria", *Mathematical Programming Computation*,
   14:451-496, 2022, https://doi.org/10.1007/s12532-022-00216-2.

.. [MM] M. Chinchilla, G. Yang, J. P. Hespanha, "Newton and interior-point methods for
   (constrained) nonconvex-nonconcave minmax optimization with stability and instability
   guarantees", *Mathematics of Control, Signals, and Systems*, 36:381-421, 2024,
   https://doi.org/10.1007/s00498-023-00371-4 (arXiv 2205.08038).

This page lists where pyTensCalc does something other than what these papers describe. The
differences are of two kinds, marked at the end of each item:

- *(TensCalc)*: TensCalc's MATLAB code already differs from the paper, and pyTensCalc follows the
  code;
- *(pyTensCalc)*: a change made by pyTensCalc itself.

The :doc:`tenscalc-users` covers the differences from TensCalc that a user sees (names,
conventions, results), and :doc:`changes` ranks the changes by their effect on speed, code size,
build time and robustness; this page is about the algorithms.

Building expressions
--------------------

- Expressions are immutable nodes compared by a structural hash; the caches of derivatives and
  substitutions live on the nodes. *(pyTensCalc)*
- Simplifications: all those of TensCalc's ``tprod_simplify.m``, and the operands of ``plus`` are
  sorted, where [TC]_ (Section 8) lists only the removal of ``+0``, ``×0`` and ``×1``.
  *(TensCalc)* pyTensCalc also keeps a ``ones`` factor that TensCalc lost and removes unused
  summations. *(pyTensCalc)*
- Constraints can be written with ``>=`` and ``<=``, besides ``==``, ``>`` and ``<``.
  *(pyTensCalc)*

Symbolic processing of the solvers
----------------------------------

- **Minimization.** The Newton system is solved for the relative step :math:`\Delta\lambda/\lambda`
  of the inequality multipliers, which are then updated as :math:`\lambda (1 + \alpha
  \Delta\lambda/\lambda)`; [TC]_ (the linearization of the optimality conditions) solves for
  :math:`\Delta\lambda`. *(TensCalc)*
- **Matrix inequalities.** :func:`tc.optimize <pytenscalc.solvers.optimize_solver.optimize>`, ``tc.minmax`` and
  ``tc.equilibrium`` accept ``matrix_ge`` and ``matrix_le``, which TensCalc's solvers refuse, through the log-det barrier in primal-dual form
  (the HKM direction of semidefinite programming): each matrix :math:`M(u)` (its symmetric part)
  has a dual matrix :math:`\Lambda`, whose step :math:`\Delta\Lambda = \mu M^{-1} - \Lambda -
  \mathrm{sym}(M^{-1}\,\Delta M\,\Lambda)` is eliminated from the Newton system; the Hessian block
  gets :math:`\mathrm{tr}(M_i M^{-1} M_j \Lambda)`. With :math:`\Lambda = \mu M^{-1}` eliminated
  instead (a primal barrier), each decrease of :math:`\mu` changes the gradient, which then never
  gets small enough for the fast decrease of :math:`\mu`: 100 Newton steps did not reach the
  tolerance on the largest eigenvalue of a 4 by 4 matrix, against 10. The line search halves the
  step until :math:`M` and :math:`\Lambda` stay positive definite (the pivots of their LDL
  factorizations); with ``same_step=False``, the dual matrices take a step of their own,
  halved until they stay positive definite. The affine step
  (``affine_step=True``) uses the HKM direction with :math:`\mu = 0`, the gap
  :math:`\mathrm{tr}(M\Lambda)` after the affine step, and Mehrotra's correction
  :math:`\mathrm{sym}(M^{-1}\,\Delta M_a\,\Delta\Lambda_a)`. The min-max solver accepts matrix inequalities for both players:
  the minimizer's add their :math:`\mathrm{tr}(M_i M^{-1} M_j \Lambda)` to the Hessian, the
  maximizer's subtract theirs (its Lagrangian has :math:`+\mathrm{tr}(\Lambda M)`), so that the
  symmetric Newton matrix keeps its size and its expected inertia. The equilibrium solver accepts
  them for both players (not in the latent constraints): each player's add theirs to the rows of
  that player's variables and of the latent variables in its Lagrangian, with the derivatives in
  all the variables, since each player minimizes its own cost. *(pyTensCalc)*
- **Equilibrium.** Only the whole Newton matrix is built, where
  [TC]_ eliminates :math:`\Delta\lambda`, and the multiples of the identity of
  ``regularization`` are not added to it. The option ``factorization="normal_equations"`` factors the normal equations
  :math:`W'W` with LDL instead of factoring the Newton matrix :math:`W` with LU. *(TensCalc)* A
  zero-sum game issues a warning that advises the min-max solver, and the argument
  ``typical_instance`` orders the LU of the C backend from the values of :math:`W` at
  a given instance, where [TC]_ orders it from random values or from a saved matrix
  (``typical_values`` of ``sparsity_lu.m``). *(pyTensCalc)*
- **Latent variables.** Equilibria may have latent variables :math:`x`, with equalities
  :math:`H(u, d, x) = 0` and a multiplier per player, which [TC]_'s algorithm does not have.
  *(TensCalc)*
- **Stopping test of the equilibrium.** The gradient test uses the sum of the
  :math:`\infty`-norms of the gradients of the four Lagrangians. *(TensCalc)*

Code generation
---------------

- The generated C code keeps its state in a struct of fixed size passed by pointer (no global
  variables, no ``malloc``, several instances at once), loaded in Python with :mod:`ctypes`; [TC]_
  keeps it in one global array. *(pyTensCalc)*
- The C solver loop is generated from pyTensCalc's Python solver loop, and gives the same iterates
  bit for bit; it is not TensCalc's template ``ipmPD_CSsolver.c``. *(pyTensCalc)*
- The scalar instructions are split into ``noinline`` functions of at most 300 operands, compiled
  with ``-O1`` (``-O0`` above 3 million operands); [TC]_ uses 100 instructions per function and
  compiles with ``-O0`` by default (option ``compilerOptimization``). *(pyTensCalc)*
- Runs of at least 8 similar instructions of any type become loops, as do the terms of long
  instructions and copies; [TC]_ (Remark 7.1) loops over runs of at least 50 instructions, and only
  for ``sum``, ``sumprod`` and ``div``. *(pyTensCalc)*
- Instructions are numbered in topological order as they are built (TensCalc's sort by Gwinner's
  algorithm is not used), nonzeros are stored in row-major order, memory is reused first-fit within
  each dependency group and, for the values local to a group, across groups (TensCalc's
  ``reuseLocalMemory``, off there; options ``c_reuse_memory`` and ``c_share_local_memory``), and
  values that nothing reads get no memory. *(pyTensCalc)*
- Besides C, the code can be generated in Python: ``python`` (dense numpy), ``python-sparse``
  (sparse, with QDLDL and an ordering computed at run time) and ``python-scipy`` (SciPy's sparse
  matrices, QDLDL for LDL and ``splu`` for LU). These are closer to TensCalc's option of factoring with UMFPACK than to
  permutations fixed when the code is generated. *(pyTensCalc)*
- The generated solvers are kept in a cache (:doc:`the package pedigrees <pedigrees/guide>`).
  *(pyTensCalc)*

The solver loop
---------------

These apply to minimization and equilibrium; the min-max solver has its own section below.

- **Initial multipliers.** The equality multipliers :math:`\nu` start at a least-squares estimate
  for minimization and at 1 for equilibria; [TC]_ (Step 1) starts at :math:`\nu_0 = 0`.
  *(TensCalc)*
- **Scaling.** The inequalities are scaled (``scale_inequalities``, on by default), and so may be
  the cost (``scale_cost``); [TC]_ leaves these out. *(TensCalc)* The outputs are returned
  unscaled, and with ``scale_cost`` the tolerance on the gradient is scaled as the cost, where TensCalc
  scales only the one on the gap and can stop far from the optimum; a cost that is 0 at the start stops
  the solver with the reason ``CANNOT_SCALE_COST``. *(pyTensCalc)*
- **Starts outside the inequalities.** With ``slack_inequalities=True`` (off by default), ``tc.optimize``
  replaces each inequality :math:`F \ge 0` by :math:`s \ge 0` and :math:`F = s`, with the new variable
  :math:`s` starting at :math:`\max(F, 0.01)`, as Ipopt does. *(pyTensCalc)*
- **Step size.** The largest step allowed by the linearization of :math:`F`, times 0.99, then
  checked on the true :math:`F`, halving the step as needed, and set to 0 below ``min_step``;
  [TC]_ computes the largest step from :math:`F` itself. *(TensCalc)* The first step tried can end on
  the boundary of the inequalities, where rounding decides their sign: a negative value that is small
  next to the one just before counts as inside, where TensCalc needs a positive one. *(pyTensCalc)*
- **Update of the barrier parameter.** :math:`\mu` is multiplied by 0.2 (or raised to the power
  1.5, if smaller) after a long step close to the central path; otherwise it is raised by 1.1 (at most to
  :math:`\mu_0`), with the inequality multipliers reset, when the step is below 0.1, multiplied by
  ``mu_factor_slow`` (0.95) after a step above 0.99 with small equalities (after every
  other step, in equilibria), and left unchanged otherwise; it is divided by 0.95 when no variable
  moves; it never goes below the desired gap divided by twice the number of
  inequalities. [TC]_ uses the factors 1/3 and 0.75. *(TensCalc)* In ``tc.optimize``, and in
  ``tc.minmax`` with its default ``regularization``, "close" and "small" are relative to :math:`\mu`: the gradient and the equalities may be as large as
  :math:`10\mu`, where TensCalc (and ``tc.equilibrium``, and ``tc.minmax`` with the other rules)
  compares them with fixed thresholds. *(pyTensCalc)*
- **Regularization.** The multiples of the identity added to the Newton matrix are adjusted while
  solving. With ``regularization="curvature"``, the default in TensCalc but not here, they are
  multiplied by 0.75 or 10 (at most :math:`10^2`), from the curvature and the error of the Newton
  direction, or from the inertia with
  ``regularization="inertia"`` (``useInertia`` in TensCalc); [TC]_ (Remark 4.1) adds a fixed
  :math:`\sqrt{\varepsilon}`. *(TensCalc)* With ``relative_direction_error``, the error of the
  Newton direction is tested relative to the sizes of the system's terms,
  :math:`\|W\,dx - b\|_\infty / (\|\,|W|\,|dx|\,\|_\infty + \|b\|_\infty)` (off by default, on in
  ``tc.minmax``). *(pyTensCalc)*
  ``regularization="inertia_refinement"``, the default of ``tc.optimize`` and ``tc.minmax``, adjusts each multiple for
  its own purpose: the Hessian's :math:`\delta_u` from the inertia alone, 0 when it is that of a
  minimum; the equalities' :math:`\delta_G = \max(10^{-9}\mu, 10^{-12})` (:math:`10^{-6}\mu` in ``tc.minmax``), scaled by the sum
  of the squares of each equality's row of the Jacobian (taken as 1 for a row of nearly zero, so that
  the solver can start where the gradient of an equality is zero), and raised only when the direction
  stays inaccurate after iterative refinement. *(pyTensCalc)*
- **Convex problems.** When the rules of disciplined convex programming prove a minimization convex
  (option ``convexity``), the inertia is neither counted nor checked, and the Hessian's multiple
  starts at :math:`10^{-10}` instead of 0. *(pyTensCalc)*
- **Stopping.** When the multiple added to the Hessian is adjusted, the solver also waits for it to
  fall below ``regularization_tolerance`` (:math:`10^{-6}`). In ``tc.optimize`` and ``tc.minmax`` with the default
  ``regularization``, when only this test fails, the :term:`inertia` is computed again with that multiple and a
  larger one for the equalities, since rounding can choose the sign of a pivot in a direction where the
  cost is flat *(pyTensCalc)*; TensCalc returns its status as a bit mask, where pyTensCalc returns one reason and the values of the
  exit tests (:class:`~pytenscalc.solvers.result.SolveResult`), and
  ``max_iter`` is 200 by default. *(TensCalc)* A starting point on or outside the boundary of the
  inequalities stops with the reason ``VIOLATED_INEQUALITIES`` instead of producing NaN.
  *(pyTensCalc)*
- **NaN in the line search.** A trial point where an inequality is NaN (a logarithm of a negative
  number, or the factorization of a matrix that is not positive definite) counts as outside the
  inequalities, and the step is shortened; TensCalc stops with status 4. The reason ``NAN`` remains for a
  NaN at the smallest step. *(pyTensCalc)*
- **NaN in the Newton direction.** When a pivot of the Newton matrix is exactly 0, the direction is
  NaN; ``tc.optimize`` and ``tc.minmax`` then raise the multiples of the identity (by 10 with ``"curvature"`` and
  ``"inertia"``, as for a wrong inertia with the default rule) and factor again, until the direction is finite, where TensCalc takes the step and stops
  with status 4. *(pyTensCalc)*
- **Filter line search.** With ``line_search="filter"``, the default where the problem is not
  recognized as convex and the filter can be used, ``tc.optimize`` chooses the step and
  :math:`\mu` as Ipopt does, and has its restoration phase (:ref:`the explanation <optimization-filter>`).
  *(pyTensCalc)*
- **Affine step.** With ``affine_step=True``, the default where the problem is known to be convex, each
  iteration first computes, without taking it, a step along the
  affine direction (the Newton direction with :math:`\mu = 0`), sets :math:`\mu` to
  :math:`\sigma \lambda'F / n_F` with :math:`\sigma` the gap the step would reach relative to the
  current one, raised to ``affine_exponent`` (2 or 3), and then steps along the direction with Mehrotra's
  correction, as TensCalc's ``ipmPD_CS.m``. After an affine step too short to set :math:`\mu`
  (shorter than half of ``max_step``, or taken while the equalities are not yet nearly satisfied), TensCalc leaves :math:`\mu` unchanged for the iteration,
  which stalls the solver when every affine step is short; pyTensCalc then raises :math:`\mu` to the value above
  when it is smaller, for the iterates to leave the boundary, and updates it after the step by
  the rules used without the affine step. TensCalc has had no affine step by default since 2022
  (``ipmPD_CStimesLambda.m``). In minimization, the update of :math:`\lambda` stays
  multiplicative, as in ``ipmPD_CStimesLambda.m``, where ``ipmPD_CS.m``'s is additive.
  *(pyTensCalc)* On the lasso and the soft-margin SVM of [TC]_ at N = 25, it takes 8.4 and 7.0
  Newton steps per solve on average (with TensCalc's options), against 15.6 and 18.1 without it and 9.4 and 8.1 in [TC]_'s
  runs. On the square-root lasso of TensCalc's ``robustRegressL1.m`` it fails from every
  :math:`\mu_0` tried (:math:`10^{-3}` to 1), its cost growing to about :math:`10^8`: Mehrotra's
  correction, computed from a long affine direction whose step is short, turns the direction
  uphill; ``weight_correction=True`` (the correction multiplied by the affine step) solves it in 10
  steps. *(pyTensCalc)*

The min-max solver
------------------

[TC]_ treats a min-max problem as a Nash equilibrium. pyTensCalc follows TensCalc's
``ipmPDminmax_CS.m``, which implements [MM]_ (Algorithm 1) only in part.

- **Inertia control.** It is off by default in TensCalc, whose default solver takes plain Newton
  steps, with the multiples fixed at :math:`10^{-9}` (here, ``regularization="fixed"``). On [MM]_'s
  Example 2, an equilibrium that is not a local min-max, it reports success at (0, 0).
  *(TensCalc)* Here it is on by default (``regularization="inertia_refinement"``, below). With
  ``check_inertia=True`` (the default), pyTensCalc also checks the inertia when
  the exit tests pass, with or without the adjustment, and returns ``WRONG_INERTIA`` instead of
  ``SUCCESS`` at a stationary point that is not a local min-max; the optimization solver has the
  same option. *(pyTensCalc)*
- **Lines 7-8 of [MM]_'s Algorithm 1 are missing**: raising the multiple :math:`\epsilon_x` until
  :math:`J_{zz} + \mu E` loses the desired inertia, the step that repels equilibria that are not
  min-max points. With ``regularization="inertia"``, Example 2 still converges to (0, 0), and the solver exits
  with ``"regularization_max"`` in ``unmet``. *(TensCalc)* The option
  ``repel_wrong_inertia`` adds the step (off by default). *(pyTensCalc)*
- **The multiples are carried across iterations.** With ``regularization="inertia"``, they are
  multiplied by 0.75 or 10 (at most :math:`10^2`, at most 30 tries per iteration, each raised when its own
  count is short); they are never reset to 0
  away from the equilibrium nor frozen near it, so they depend on the history of the iterations,
  not only on the current point as [MM]_'s Theorems 3 and 4 assume. *(TensCalc)*
- **The rule that adjusts the multiples.** TensCalc's rule (``regularization="inertia"``) differs here in three ways. The multiple of the
  maximizer's equalities is positive, as their pivots should be, also without the adjustment; in
  TensCalc it is negative, so an equality of the maximizer that repeats another leaves a pivot of
  the wrong sign, and the minimizer's multiple grows to its maximum in vain. The error of the Newton
  direction is relative (``relative_direction_error``, on by default here): with the absolute
  error, the equalities' multiple grew until it broke the inertia. A pivot that is 0 or NaN counts
  as missing. *(pyTensCalc)*
- **Separate multiples.** With ``regularization="inertia_refinement"``, the default, the multiples of the two
  Hessians start each iteration from :math:`10^{-10}`, or from a third of their last values, and
  grow until the inertia is right: the maximizer's from its own block, then the minimizer's from the
  Newton matrix. They do not grow with the error of the direction. *(pyTensCalc)*
- **Inertia.** It is checked by two counts (the positive eigenvalues of the Newton matrix and the
  negative eigenvalues of the maximizer's block), not by full inertia triples; there is no static
  :math:`\Gamma` as in [MM]_'s Remark 1, and the equality rows get an extra
  :math:`-\epsilon_{eq}`. *(TensCalc)* The LDL factorization with 1×1 pivots gets the counts right
  where TensCalc's 2×2 blocks did not, but it can break down on a zero pivot (not tested).
  *(pyTensCalc)*
- **No slack variables.** The Newton matrix has rows :math:`\mathrm{diag}(F/\lambda)` instead, the
  inequalities are scaled, :math:`\lambda_0 = \mu/F` and :math:`\nu_0 = 1`; [MM]_ uses slack
  variables scaled by :math:`S^{-1}`. *(TensCalc)*
- **Barrier parameter, step and stopping** as in the solver loop above, where [MM]_ uses
  :math:`b \leftarrow \sigma b` when :math:`\|g\| \le b`, :math:`\alpha \in (0, 1]` and
  :math:`\|g\| \le \delta_s`. *(TensCalc)* Two errors of TensCalc are fixed: the update of the
  multiples compares their value, not a flag, with the maximum, and the equality constraints of
  both players are stacked, not put side by side. *(pyTensCalc)*
- **Affine step.** ``affine_step=True`` works as in the solver loop above, with Mehrotra's
  correction signed as each block of the right-hand side. TensCalc's ``ipmPDminmax_CS.m`` has no
  affine step, although its C loop does. *(pyTensCalc)*
- Not checked: whether the schedule of the multiples meets [MM]_'s stability condition (46).

Linear algebra
--------------

- **LDL.** The ordering is SuperLU's minimum degree on the structure of :math:`A + A'`
  (``MMD_AT_PLUS_A``), not SYMAMD as in [TC]_; on ``c-blocks``, the Newton matrix is ordered and
  factored on the stages of its blocks where it has them (``c_ldl_ordering="stages"``, the
  default). *(pyTensCalc)* Every ordering eliminates a structurally zero diagonal entry only after
  it is filled: the scalar orderings postpone it until one of its neighbours is eliminated, the
  stage orderings that do not are rejected (the matrix is then factored entry by entry), and
  ``python-sparse`` moves from QDLDL to that fixed ordering once QDLDL meets a zero pivot. When a
  solution of QDLDL's factors has a large residual, ``python-sparse`` and ``python-scipy`` solve the
  system again with pivoting. [TC]_
  does nothing of the kind: its SYMAMD ordering avoided these pivots on the paper's soft-margin SVM
  at N = 10, where SuperLU's minimum degree did not. *(pyTensCalc)* The factorization reads only
  the lower triangle. *(pyTensCalc)* The inertia is taken from the signs of ``ldl_d``, which [TC]_
  leaves out. *(TensCalc)*
- **LU.** The ordering is chosen with threshold pivoting 0.01 on random values in [1, 1.5]
  *(TensCalc)*, computed with SuperLU *(pyTensCalc)*; [TC]_ uses COLAMD on values in [0, 1]. On
  ``c-blocks``, a matrix with stages is factored by an LU on the stages instead. *(pyTensCalc)*
- **LU in the C code of the solvers: perturbed pivots.** This is the default factorization of the
  equilibrium solver, and an option of the other two. As in [TC]_, the pivots of the
  LU factorization are fixed when the code is generated, chosen from random values of the Newton
  matrix. Near a solution, one of them can cancel to 0 at run time, and [TC]_ then stops with a
  singular Newton matrix (the matrix game of ``test_scaling_is_transparent``, solved to
  :math:`10^{-9}`). pyTensCalc replaces each pivot smaller than :math:`\tau = 10^{-8}` times the
  largest entry of its column by that value, with its sign (option ``lu_pivot_threshold``; the
  stage LU of ``c-blocks`` has its own, ``stage_lu_pivot_threshold``, off by default, since no
  problem tried needs it there). This is
  the static pivoting with perturbation of SuperLU_DIST; generated solvers with fixed pivots, such
  as CVXGEN and ECOS, use LDL with regularization instead. The LDL paths keep
  ``regularization`` with the inertia check, since ECOS's sign-forcing regularization would
  hide a wrong inertia. *(pyTensCalc)*
- **LU in the C code of the equilibrium solver: conditional iterative refinement.** With perturbed
  pivots, the factors are those of a nearby matrix :math:`\tilde W`, and the direction
  :math:`dx = \tilde W^{-1} b` loses accuracy. pyTensCalc refines it with the same factors,
  :math:`dx \leftarrow dx + \tilde W^{-1}(b - W\,dx)`, at most twice (option
  ``lu_refinement_steps``), and only while the relative residual
  :math:`\|b - W\,dx\|_\infty / \|b\|_\infty` is above :math:`10^{-8}` (option
  ``lu_refinement_tolerance``). The test is made at run time by the solver loop, since the
  generated code has no branches: the code computes the direction, the residual and one refinement
  as separate functions, and the loop calls the refinement only when needed. *(pyTensCalc)*

  - Unperturbed pivots leave relative residuals of :math:`10^{-16}` to :math:`1.2\cdot 10^{-10}`
    (a matrix game and ``mpcmhe_dcmotor``), and pivots perturbed with :math:`\tau = 10^{-2}` or
    :math:`10^{-4}` leave :math:`10^{-6}` to :math:`5\cdot 10^{-3}`; one refinement step brings an
    unperturbed solve to about :math:`10^{-15}`. So the refinement runs only when a pivot was
    perturbed.
  - A refinement made at every step doubled the generated code (the product with :math:`W` and two
    triangular solves cost about as much as the factorization of a banded matrix) and made the
    closed loop of ``mpcmhe_dcmotor`` 3 times slower than TensCalc (median 1.1 against 0.35 ms per
    solve). With the run-time test, the median is 0.155 ms, with the same Newton steps as
    TensCalc in all 460 solves; the remaining cost is the residual of each step (first solve
    0.31 ms, against 0.21 ms with no refinement).
- A matrix that is not factored, given to ``solve`` or ``mrdivide``, is factored with LU on the
  fly. *(pyTensCalc)*

Interface
---------

- :func:`~pytenscalc.solvers.optimize_solver.optimize`,
  :func:`~pytenscalc.solvers.equilibrium_solver.equilibrium` and :func:`~pytenscalc.solvers.minmax_solver.minmax`
  return classes whose instances have ``set_*``, ``solve`` and ``get_outputs``; the C code exports
  functions ``<prefix>_create``, ``<prefix>_init``, ``<prefix>_solve`` and ``<prefix>_free``.
  *(pyTensCalc)*
