Changes from TensCalc, by impact
================================

This page lists every change pyTensCalc makes to TensCalc that affects the speed of the solves, the
size of the generated code, the time of the build or the robustness of the solvers, ranked by how
much each one matters, with the measurements behind it. Each change appears once, under its largest
effect, with its other effects beside it. The details of each algorithm are in :doc:`differences`,
and the changes a user sees (names, conventions, fixed errors) in :doc:`tenscalc-users`.

The numbers come from the benchmarks of the repository (``benchmarks/README.md``), on a MacBook Pro
with an Intel Core i7-8850H, in December
2026. ``c`` and ``c-blocks`` are the two C backends: scalar instructions, and loop nests over the
blocks of the computation. Times of one change are measured with and without it, on the same
problem, unless the comparison says otherwise.

Overall, on TensCalc's examples (``sls_box_400_32``, ``l2_200``, ``l1l2_200``, ``l1l2_1000``),
pyTensCalc's ``c`` solvers solve 1.4 to 3.5 times faster than TensCalc's C solvers
(``cmex2optimizeCS``), the least on the dense ``sls_box_400_32``, and build 3.8 to 39 times
faster (202 s against 5.1 s on ``sls_box_400_32``). Both were compiled with ``-O1`` for that
comparison; TensCalc's default is ``-O0``.

Solve speed
-----------

1. **Loops over runs of instructions of any type.** Runs of at least 8 similar instructions, whose
   operands advance by constant steps, are written as ``for`` loops, whatever their type. TensCalc
   loops only ``sum``, ``sumprod`` and ``div``, in runs of at least 50 (``minInstructions4loop``).
   Compared with no loops, on ``l1l2_1000``, the machine code goes from 10.5 to 4.5 MB, below the
   9 MB of the processor's L3 cache, and the solve from 30.9 to 14.0 ms (2.2 times faster); how
   much of this TensCalc's own loops already get was not measured. The short runs matter on
   ``sls_box_400_32``, whose runs of 32 instructions miss a threshold of 100: there, runs of 8
   instead of 100 make the machine code 4.8 to 0.76 MB, the build 86 to 11 s and the solve 1.20 to
   0.95 ms. The values are the same bit for bit. On by default (option
   ``c_min_instructions_for_loop``, 0 for none).
2. **Stage LDL on** ``c-blocks``. The LDL factorization of the Newton matrix is ordered and written
   on the stages of the matrix (the rows that repeat along a horizon), from both ends of the
   horizon toward the middle, as loops over the repeated stages, instead of SuperLU's minimum
   degree on its entries. On the 13 benchmark problems, compared with minimum degree on
   ``c-blocks``: 4.5 times faster on ``mpcmhe_unicycle_80_30`` (7.4 against 33.3 ms, the same 40
   Newton steps), 10% faster on ``mpc_quadcopter_100`` and 24% per Newton step on
   ``mpc_quadcopter_500`` (where the two take other paths), and from 3% faster to 7% slower on the
   other minimizations. The build and the C source no longer grow with the horizon (below). The
   default of ``c-blocks`` (option ``c_ldl_ordering="stages"``); it applies to an ``ldl`` used only
   by ``ldl_d`` and the solve of one vector, and the other factorizations use minimum degree. The
   equilibrium solver's LU is written on stages too, after a permutation of its rows (computed on
   the blocks) that puts a nonzero on every diagonal entry: on ``mpcmhe_dcmotor_300_200`` the build
   takes 3.7 instead of 17.3 s and the C source is 0.62 instead of 3.11 MB (the same at every
   horizon), with the same Newton steps; the solves take 1.04 to 1.16 times as long. On ``c``, the
   option means minimum degree.
3. **Compiled with** ``-O1``. The generated C code is compiled with ``-O1``, or ``-O0`` above 3
   million operands. TensCalc's default is ``-O0`` (option ``compilerOptimization``). Up to 2.8
   million operands, ``-O1`` solves 1.6 to 3.8 times faster than ``-O0``, and builds take 1.2 to 2.6
   times longer (129 s at most). Option ``c_max_operands_for_o1``.
4. **Loops inside long instructions, and** ``memcpy`` **for copies.** The terms of a long sum and
   the entries of the sets, gets and copies are written as loops, or ``memcpy`` when contiguous.
   TensCalc writes one line per term, cut every 100 terms, and one line per entry. On
   ``l1l2_1000``: solve 17.3 to 14.0 ms (20%), with a 5 times faster build and a machine code 2.6
   times smaller (below). On by default.
5. **Reductions with independent accumulators.** The loops of ``min``, ``max``, ``norminf`` and
   ``largest_step`` keep four partial results, so that the processor can run them in parallel; TensCalc's
   loops have one. Reductions take 2 to 3 times less time, whole solves 11 to 17% less
   (``l1l2_200`` on ``c``: 1.33 to 1.17 ms), with the same results bit for bit and 1-5% more C
   source. On both C backends, always.
6. ``c-blocks`` **on the largest problems.** Loop nests over the blocks of the computation, instead
   of one instruction per nonzero, make the machine code 1.1 to 4.9 times smaller than ``c``'s.
   Where ``c``'s code overflows the caches, each Newton step is faster: 0.38 times ``c``'s time per
   step on ``mpc_quadcopter_500``, 0.15 on ``mpcmhe_unicycle_160_60`` and 0.20 on
   ``mpcmhe_unicycle_80_30`` (estimated cause, not measured; with the stage LDL, item 2).
   Elsewhere, solves take 0.84 to 1.3 times ``c``'s. A separate backend (``backend="c-blocks"``),
   compiled with ``-O1 -funroll-loops``.
7. ``python-sparse``. Nonzero vectors with a pattern fixed when the code is generated, and QDLDL
   for the LDL: 2.7 times faster than TensCalc's MATLAB code (``class2optimizeCS``) on
   ``l1l2_1000`` (158 against 421 ms) and 1.5 times on ``l1l2_200``. Slower on the small problems
   (see Losses).
8. **Convex problems recognized.** When rules prove that a minimization is convex, the solver leaves
   out the inertia of the Newton matrix (option ``convexity``), which makes each Newton step 1.1 to 1.3
   times faster on the benchmarks tried.
9. **The affine step by default on convex problems** (option ``affine_step``). The barrier parameter
   follows the gap that an affine step would reach (Mehrotra's predictor-corrector method). TensCalc has
   had it off by default since 2022. On problems with scalar inequalities it usually takes 1.5 to 3 times
   fewer Newton steps, each 1.1 to 2.1 times as long (:ref:`the measurements <measurements-affine>`). Two
   changes make it robust: the correction is multiplied by the length of the affine step
   (``weight_correction``), and :math:`\mu` grows after a short one. It solves the 62 small convex
   quadratic programs of a standard collection, against 58 without it.

Size of the generated code
--------------------------

1. **Loops over runs of instructions** (Solve speed, item 1). Compared with no loops, machine code
   10.5 to 4.5 MB on ``l1l2_1000``, and 5.1 to 0.76 MB on ``sls_box_400_32`` (4.8 MB with runs of
   at least 100).
2. **Loops inside long instructions and copies** (Solve speed, item 4). On ``l1l2_1000``, machine
   code 4.5 to 1.7 MB and C source 5.5 to 2.5 MB.
3. **The** ``c-blocks`` **backend** (Solve speed, item 6). C source 1.0 to 2.3 times smaller than
   ``c``'s and machine code 1.1 to 4.9 times smaller: 15.8 to 8.7 MB on ``mpc_quadcopter_500``, 28.0
   to 16.0 MB on ``mpcmhe_unicycle_160_60``.
4. **Loops over the stages of the factorizations** (``c-blocks``). The factorization's instructions
   that repeat stage by stage are written as loops, so the C source has the same size at every
   horizon: 182 kB on ``mpc_unicycle_50`` and 188 kB on ``mpc_unicycle_200`` with minimum degree.
   With the stage LDL (Solve speed, item 2), the C source of ``mpcmhe_unicycle`` is 2.0 MB at both
   sizes, against 8.6 and 16.0 MB with minimum degree. On small problems the stage LDL's source is
   1.4 to 3 times larger (0.04 to 0.43 MB), since it writes the irregular first and last stages of
   both ends.
5. **Functions of at most 300 operands** (Build time, item 1). Machine code 6.4 to 5.1 MB on
   ``sls_box_400_32``.

Build time
----------

1. ``noinline`` **functions of at most 300 operands.** The instructions are split into functions
   that read at most 300 operands, marked ``noinline`` so that the compiler optimizes each one
   alone. TensCalc writes functions of about 100 instructions, which the compiler may inline into
   one large function. ``-O1`` builds take 107 s instead of 1832 s on ``sls_box_400_32`` (17
   times faster), 201 instead of 598 s on ``l1l2_1000``. Solves are unchanged at ``-O1``. Without
   this, ``-O1`` (Solve speed, item 3) would not be usable. Option ``c_max_operands_per_function``.
2. **Loops over runs of instructions** (Solve speed, item 1). ``sls_box_400_32`` builds in 11 s,
   against 92 s with no loops and 86 s with runs of at least 100.
3. **Loops inside long instructions and copies** (Solve speed, item 4). ``l1l2_1000`` builds in
   26.9 s instead of 137.8 s.
4. **Cache of generated solvers.** A solver is cached under a key of its declarations and options
   (:doc:`the package pedigrees <pedigrees/guide>`), and a second build of the same solver loads it:
   under 0.01 s instead of 3.5 to 4.3 s for a C solver, 0.02 instead of 0.46 s for
   ``python-sparse``. TensCalc regenerates the code unless asked otherwise. On by default.
5. **Stage LDL** (Solve speed, item 2). The ordering and the factorization are computed from the
   blocks of the Newton matrix, in a time that does not depend on the horizon: ``l1l2_1000`` builds
   in 1.7 s instead of 6.4 s, ``mpcmhe_unicycle_80_30`` in 14.2 s instead of 48.1 s, and
   ``mpc_quadcopter_500`` in 6.9 s instead of 12.8 s. On the smallest problems it costs up to 0.9 s
   more. Stages that are all coupled with each other, as in a quadratic program with a dense cost,
   are left to the scalar LDL.
6. ``c-blocks`` (Solve speed, item 6). Builds 1.5 to 3.6 times faster than ``c`` on TensCalc's
   examples, and on the MPC problems from 1.4 times slower (``mpc_dcmotor_30``) to 2.7 times faster
   (``mpcmhe_unicycle_80_30``) at the sizes of the examples, 1.6 to 4.9 times faster at the larger
   sizes.
7. **Patterns only in** ``python-sparse``. Nodes whose values are not needed entry by entry are
   traced for their patterns only: ``examples/slseq.py`` builds in 4.5 to 7.7 s, where scalarizing
   every node would take about 10 hours.
8. ``python-scipy``. SciPy's sparse matrices, with no scalarization: builds in 0.08 to 1.7 s on the
   benchmarks, against 2 to 14 s for TensCalc's MATLAB code.
9. **Sparse constants on** ``c-blocks``. The zeros of a constant are part of its pattern when its
   nonzeros are at most 30% of its entries, in at most 5000 blocks, so that the factorizations skip
   them. On the quadratic programs of Maros and Meszaros, compared with limits of 10% and 700
   blocks, 89 of the 138 are solved instead of 69. ``GOULDQP3`` (699 variables) is solved in 1.0
   instead of 1165 ms and built in 22 instead of 170 s, and ``QFORPLAN`` in 13.5 instead of 737 ms
   and 61 instead of 121 s. The build no longer compares every pair of blocks, only those that can
   share entries; the code of the MPC examples is the same.

Robustness
----------

1. **Perturbed static pivots and conditional refinement in the equilibrium solver's LU** (C
   backends). The pivots of the LU are fixed when the code is generated. Near a solution one of them
   can cancel, and TensCalc then divides by zero and stops (status 4 on the matrix game
   of ``test_scaling_is_transparent``, solved to :math:`10^{-9}`). pyTensCalc replaces each pivot
   smaller than :math:`10^{-8}` times the largest entry of its column, and refines the Newton
   direction at most twice while its relative residual is above :math:`10^{-8}`, a test made at run
   time so that the refinement costs nothing when no pivot was perturbed. On the closed loop of
   ``mpcmhe_dcmotor``: the same Newton steps as TensCalc in all 460 solves, median 0.155 ms against
   TensCalc's 0.35 ms (the whole solver, not this change alone). The default of the equilibrium
   solver (options ``lu_pivot_threshold``, ``lu_refinement_steps``, ``lu_refinement_tolerance``); on
   ``c-blocks``, the guard of the stage LU (``stage_lu_pivot_threshold``) is off by default.
2. **Inertia from the LDL's diagonal.** The min-max solver counts the signs of the LDL's pivots to
   check the inertia of the Newton matrix. TensCalc's MATLAB backend takes the diagonal of MATLAB's
   ``ldl``, ignoring its 2 by 2 blocks, so the counts are wrong: on case 5.5 of ``minmaxTest`` it
   raises the regularization to about 10 and ends at the iteration limit, where pyTensCalc's LDL
   with 1 by 1 pivots stops with success at iteration 9 (verified by test).
3. **C solver loops that compile and link.** The C solver loop is generated from pyTensCalc's
   Python loop, with the same iterates bit for bit, and compiles alone with
   ``cc -std=c99 -Wall -Werror``. TensCalc's template ``ipmPD_CSsolver.c`` does not compile below
   ``solverVerboseLevel`` 2 with clang 13 or later (verified by test), and its min-max template
   calls functions that are never generated, so ``cmex2minmaxCS`` cannot link (verified in the
   code); pyTensCalc's min-max solver runs in C.
4. **Fixes in the min-max solver.** The regularization update compares the multiple, not its flag,
   with its maximum; the multiple of the maximizer's equalities has the sign of their pivots; the equality constraints of the two players are stacked, not put side by side;
   and an error message names the right constraints. Iterates can differ from TensCalc's.
5. **A start on or outside the boundary is reported.** The solvers stop at once with
   ``VIOLATED_INEQUALITIES``, where TensCalc divides by :math:`F = 0` and returns NaN. During the
   solve, a trial step that reaches a point where an inequality is NaN is shortened, where TensCalc
   stops with status 4.
6. **Outputs that do not depend on the scaling.** The multipliers are returned for the problem as
   written; TensCalc returns them for the scaled problem (0.4667 instead of 1.4 in the projection
   example).
7. **Errors in TensCalc's symbolic layer, fixed.** Wrong values: a product of two ``ones`` (1
   instead of 3), ``permute`` (the inverse permutation), ``rdivide`` of a scalar 0 (the wrong
   size), ``ldl`` (which read the upper triangle). Failures: ``mpower(X,3)`` (an undefined
   variable), third derivatives of ``atan``, ``softplus`` and ``sigmoid`` (chains that end early),
   ``largest_step`` with a structurally zero operand. ``lu_d`` changes sign consistently across backends.
   The differences they make in results are listed in :doc:`tenscalc-users`.
8. **Sums of products without the whole product.** A sum over an index of a product is merged into
   one ``tprod``, where TensCalc first builds the product's whole tensor: in ``python-scipy`` that
   tensor took 17 to 18 GB on the quadratic game of ``TCgames`` at size 2000.
9. **Substitutions made at once.** ``substitute_all`` replaces several variables simultaneously.
   TensCalc's ``substitute`` replaces them one after another, which is wrong when a replacement
   contains a later variable; its line searches are correct only because of an alias.
10. **Sizes checked on the binary** ``min`` **and** ``max``. TensCalc checks none, which hides
    errors such as the clipping with a tensor of the wrong size in ``mpcmhe_dcmotor.m``.
11. **Another default rule for the regularization.** The multiples of the identity added to the
    Newton matrix follow ``regularization="inertia_refinement"``: the Hessian's from the inertia
    alone, the equalities' from the barrier parameter, with iterative refinement of the direction.
    TensCalc's default is ``"curvature"``, up to 1.4 times faster per Newton step, but it ended at a
    local minimum on 57 of 200 small nonconvex programs, against all 200.
12. **A barrier parameter that decreases sooner.** ``tc.optimize`` (and ``tc.minmax``, with its default
    ``regularization``) decreases :math:`\mu` fast once the gradient and the equalities are below :math:`10\mu`, instead of fixed thresholds, and the
    equalities' multiple is :math:`10^{-9}\mu`, instead of :math:`10^{-6}\mu`. On the 355 small
    nonconvex programs of MINLPLib, it solved 294 instead of 261 when it was introduced (296 now, on ``c-blocks``, with
    the later changes), in 18 % fewer steps on those that
    both rules solve.
13. **The second-order condition checked at the exit** (option ``check_inertia``, on by default
    for the optimization and min-max solvers, at the cost of counting the signs of the last
    factorization's pivots). They return ``WRONG_INERTIA`` instead of success at a
    stationary point whose Newton matrix does not have the inertia of a local solution (or saddle).
    ``pytenscalc.debugging.second_order_directions`` then gives each player's wrong curvatures and
    their directions in its variables.
14. **NaN before the first value.** Variables that are set or copied start as NaN, so that a read
    before the first set shows; in TensCalc they start as zeros, garbage or empty, depending on the
    backend.
15. **Solves with matrices that are not factored.** ``solve`` and ``mrdivide`` of a matrix that
    is not factored factor it with LU; TensCalc raises an error.
16. **A line search that also looks at the cost and the equalities** (option
    ``line_search="filter"``, the default on the problems that are not recognized as convex). It is
    Ipopt's, with its restoration phase
    (:ref:`how it works <optimization-filter>`). On the same 355 programs, it solves 333 on ``c-blocks`` instead of the 296 of
    TensCalc's rule (``line_search="distance"``), in about half the steps, each up to 1.3 times as long.
17. **Starts outside the inequalities** (option ``slack_inequalities``, off by default). Each
    inequality gets a slack variable, so a solve can start where the inequalities do not hold
    (:ref:`optimization-slack-start`); TensCalc needs a start strictly inside.
18. **A duality gap that rounding keeps above its tolerance** no longer stops a solve at the iteration
    limit: with a cost above ``1e7``, a gap of ``1e-12`` times the cost is accepted. Two quadratic
    programs of Maros and Meszaros with costs of ``5e10`` and ``1.6e12`` now end at their solutions,
    from an initial barrier parameter that suits them.
19. **Derivatives of a division by a large value.** The derivative of ``a / b`` divides twice by ``b``
    instead of by its square, which overflows: the second derivative of ``2 / (exp(2 * x) + 1)`` was
    NaN from about ``x = 177``. The time of a Newton step does not change.

The stage LDL also converges on ``mpcmhe_unicycle_160_60`` (177 Newton steps, to the cost of
``c``), where ``c-blocks`` with minimum degree fails (500 steps). This problem's Newton path changes
with rounding alone (``c-blocks`` with minimum degree converged in 144 steps in an earlier version),
so this is not listed as a robustness property.

Losses
------

Where pyTensCalc is slower or larger than TensCalc:

- **Python backends on small problems.** Dense ``python`` solves 92 times slower than TensCalc's
  MATLAB code on ``l1l2_200``, since TensCalc's MATLAB code uses sparse matrices. ``python-scipy``
  is 2.4 and 2.7 times slower than TensCalc's MATLAB code on ``sls_box_400_32`` and ``l2_200``, and
  ``python-sparse`` 1.5 and 1.8 times slower. On ``examples/slseq.py``, ``python-sparse`` takes
  121 to 127 ms per Newton step and ``python-scipy`` 150 to 185 ms, against about 100 ms for
  TensCalc's MATLAB code.
- ``c-blocks``. Its state is 1.3 to 2.1 times larger than ``c``'s.
