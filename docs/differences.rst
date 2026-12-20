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

- Expressions are immutable nodes compared by a structural hash, with no global table; the caches
  of derivatives and substitutions live on the nodes. [TC]_ (Section 3) keeps every expression in
  the global table of ``Tcalculus``. *(pyTensCalc)*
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
- **Matrix inequalities.** :func:`tc.optimize <pytenscalc.solvers.optimize.optimize>` accepts ``matrix_ge`` and
  ``matrix_le``, which TensCalc's solvers refuse, through the log-det barrier in primal-dual form
  (the HKM direction of semidefinite programming): each matrix :math:`M(u)` (its symmetric part)
  has a dual matrix :math:`\Lambda`, whose step :math:`\Delta\Lambda = \mu M^{-1} - \Lambda -
  \mathrm{sym}(M^{-1}\,\Delta M\,\Lambda)` is eliminated from the Newton system; the Hessian block
  gets :math:`\mathrm{tr}(M_i M^{-1} M_j \Lambda)`. With :math:`\Lambda = \mu M^{-1}` eliminated
  instead (a primal barrier), each decrease of :math:`\mu` changes the gradient, which then never
  gets small enough for the fast decrease of :math:`\mu`: 100 Newton steps did not reach the
  tolerance on the largest eigenvalue of a 4 by 4 matrix, against 10. The line search halves the
  step until :math:`M` and :math:`\Lambda` stay positive definite (the pivots of their LDL
  factorizations); the affine step and uncoupled step sizes are not available with them. The
  equilibrium and min-max solvers refuse matrix inequalities. *(pyTensCalc)*
- **Equilibrium.** Only the full Newton matrix is built (``smaller_newton_matrix=False``), where
  [TC]_ eliminates :math:`\Delta\lambda`, and the multiples of the identity of
  ``add_eye_to_hessian`` are not added to it. The option ``use_ldl`` factors the normal equations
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
  each dependency group, and values that nothing reads get no memory. *(pyTensCalc)*
- Besides C, the code can be generated in Python: ``python`` (dense numpy), ``python-sparse``
  (sparse, with QDLDL and an ordering computed at run time) and ``python-scipy`` (SciPy's sparse
  matrices and ``splu``). These are closer to TensCalc's option of factoring with UMFPACK than to
  permutations fixed when the code is generated. *(pyTensCalc)*
- Not kept: the cmex and MATLAB class wrappers, UMFPACK's atomic factorizations, the typical values
  that guide the orderings (``tc.equilibrium``'s ``typical_instance`` sets the pivot order of its LU on ``"c"`` instead), and the assembly output. Added: the cache of generated solvers
  (:doc:`the package pedigrees <pedigrees/guide>`). *(pyTensCalc)*

The solver loop
---------------

These apply to minimization and equilibrium; the min-max solver has its own section below.

- **Initial multipliers.** The equality multipliers :math:`\nu` start at a least-squares estimate
  for minimization and at 1 for equilibria; [TC]_ (Step 1) starts at :math:`\nu_0 = 0`.
  *(TensCalc)*
- **Scaling.** The inequalities are scaled (``scale_inequalities``, on by default), and so may be
  the cost (``scale_cost``); [TC]_ leaves these out. *(TensCalc)* The outputs are returned
  unscaled. *(pyTensCalc)*
- **Step size.** The largest step allowed by the linearization of :math:`F`, times 0.99, then
  checked on the true :math:`F`, halving the step as needed, and set to 0 below ``alpha_min``;
  [TC]_ computes the largest step from :math:`F` itself. *(TensCalc)*
- **Update of the barrier parameter.** :math:`\mu` is multiplied by 0.2 (or raised to the power
  1.5, if smaller) after a long step close to the central path, and by 0.95 otherwise; it is raised
  by 1.1, with the inequality multipliers reset, when the step is below 0.1; it is divided by 0.95
  when nothing moves; it never goes below the desired gap divided by twice the number of
  inequalities. [TC]_ uses the factors 1/3 and 0.75. *(TensCalc)*
- **Regularization.** The multiples of the identity added to the Newton matrix are adjusted while
  solving (multiplied by 0.75 or 10, at most :math:`10^2`), from the curvature and the error of the
  Newton direction, or from the inertia with ``use_inertia``; [TC]_ (Remark 4.1) adds a fixed
  :math:`\sqrt{\varepsilon}`. *(TensCalc)*
- **Stopping.** When the multiple added to the Hessian is adjusted, the solver also waits for it to
  fall below ``add_eye_to_hessian_tolerance`` (:math:`10^{-6}`); the status is a bit mask, and
  ``max_iter`` is 200 by default. *(TensCalc)* A starting point on or outside the boundary of the
  inequalities stops with the status ``VIOLATED_CONSTRAINTS`` instead of producing NaN.
  *(pyTensCalc)*
- **Affine step.** With ``skip_affine=False``, each iteration first takes a step along the
  affine direction (the Newton direction with :math:`\mu = 0`), sets :math:`\mu` to
  :math:`\sigma \lambda'F / n_F` with :math:`\sigma` the gap the step would reach relative to the
  current one, raised to ``delta`` (2 or 3), and then steps along the direction with Mehrotra's
  correction, as TensCalc's ``ipmPD_CS.m``. The default, ``skip_affine=True``, is that of TensCalc
  since 2022 (``ipmPD_CStimesLambda.m``). In minimization, the update of :math:`\lambda` stays
  multiplicative, as in ``ipmPD_CStimesLambda.m``, where ``ipmPD_CS.m``'s is additive.
  *(pyTensCalc)* On the lasso and the soft-margin SVM of [TC]_ at N = 25, it takes 8.4 and 7.0
  Newton steps per solve on average, against 15.6 and 18.1 without it and 9.4 and 8.1 in [TC]_'s
  runs. It has no recovery from short steps (no raise of :math:`\mu` nor reset of the
  multipliers): started from :math:`\mu_0 = 10^{-3}`, the square-root lasso of TensCalc's
  ``robustRegressL1.m`` does not converge in 100 steps, while it converges in 8 from
  :math:`\mu_0 = 1` (the script's value) and in 13 without the affine step. *(TensCalc)*
- **Not ported:** the sensitivity outputs.

The min-max solver
------------------

[TC]_ treats a min-max problem as a Nash equilibrium. pyTensCalc follows TensCalc's
``ipmPDminmax_CS.m``, which implements [MM]_ (Algorithm 1) only in part.

- **Inertia control is off by default** (``adjust_add_eye_to_hessian=False``, with the multiples
  fixed at :math:`10^{-9}`), so the default solver takes plain Newton steps. On [MM]_'s Example 2,
  an equilibrium that is not a local min-max, TensCalc's default solver reports success at (0, 0).
  *(TensCalc)* With ``check_inertia=True`` (the default), pyTensCalc checks the inertia when
  the exit tests pass, with or without the adjustment, and returns ``WRONG_INERTIA`` instead of
  ``SUCCESS`` at a stationary point that is not a local min-max; the optimization solver has the
  same option. *(pyTensCalc)*
- **Lines 7-8 of [MM]_'s Algorithm 1 are missing**: raising the multiple :math:`\epsilon_x` until
  :math:`J_{zz} + \mu E` loses the desired inertia, the step that repels equilibria that are not
  min-max points. With the adjustment on, Example 2 still converges to (0, 0), and the solver exits
  with ``LARGE_ADD_EYE``. *(TensCalc)*
- **The multiples are carried across iterations** (multiplied by 0.75 or 10, at most
  :math:`10^2`, at most 30 tries per iteration, both raised together); they are never reset to 0
  away from the equilibrium nor frozen near it, so they depend on the history of the iterations,
  not only on the current point as [MM]_'s Theorems 3 and 4 assume. *(TensCalc)*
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
- **Affine step.** ``skip_affine=False`` works as in the solver loop above, with Mehrotra's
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
  ``python-sparse`` moves from QDLDL to that fixed ordering once QDLDL meets a zero pivot. [TC]_
  does nothing of the kind: its SYMAMD ordering avoided these pivots on the paper's soft-margin SVM
  at N = 10, where SuperLU's minimum degree did not. *(pyTensCalc)* The factorization reads only
  the lower triangle. *(pyTensCalc)* The inertia is taken from the signs of ``ldl_d``, which [TC]_
  leaves out. *(TensCalc)*
- **LU.** The ordering is chosen with threshold pivoting 0.01 on random values in [1, 1.5]
  *(TensCalc)*, computed with SuperLU *(pyTensCalc)*; [TC]_ uses COLAMD on values in [0, 1].
- **LU in the C code of the equilibrium solver: perturbed pivots.** As in [TC]_, the pivots of the
  LU factorization are fixed when the code is generated, chosen from random values of the Newton
  matrix. Near a solution, one of them can cancel to 0 at run time, and [TC]_ then stops with a
  singular Newton matrix (the matrix game of ``test_scaling_is_transparent``, solved to
  :math:`10^{-9}`). pyTensCalc replaces each pivot smaller than :math:`\tau = 10^{-8}` times the
  largest entry of its column by that value, with its sign (option ``lu_pivot_threshold``; the
  stage LU of ``c-blocks`` has its own, ``stage_lu_pivot_threshold``, off by default, since no
  problem tried needs it there). This is
  the static pivoting with perturbation of SuperLU_DIST; generated solvers with fixed pivots, such
  as CVXGEN and ECOS, use LDL with regularization instead. The LDL paths keep
  ``add_eye_to_hessian`` with the inertia check, since ECOS's sign-forcing regularization would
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
- A matrix that is not factored, given to ``mldivide`` or ``mrdivide``, is factored with LU on the
  fly. *(pyTensCalc)*

Interface
---------

- :func:`~pytenscalc.solvers.optimize.optimize`,
  :func:`~pytenscalc.solvers.equilibrium.equilibrium` and :func:`~pytenscalc.solvers.minmax.minmax`
  return classes whose instances have ``set_*``, ``solve`` and ``get_outputs``; the C code exports
  functions ``<prefix>_create``, ``<prefix>_init``, ``<prefix>_solve`` and ``<prefix>_free``.
  *(pyTensCalc)*
