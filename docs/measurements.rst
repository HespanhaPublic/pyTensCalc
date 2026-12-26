.. _measurements:

Measurements behind the guide's advice
======================================

The guide gives one sentence of advice for each option or choice below; this page holds the
measurements it rests on, made on the examples and benchmarks of the repository, and, at the end, how the
solve times grow with the size of a problem and how they compare with Ipopt's. They show what to
expect, not a guarantee: another problem can behave differently, so check a change of option on
the problems at hand, from several starts. The counts of ``tc.optimize`` were made with
``regularization="curvature"``, the default at the time, unless noted, and can differ with today's
default; those of the affine step and of the weighted correction were made with today's defaults, but without
the affine step where they say "the default": it was then off for every problem.

.. _measurements-affine:

The affine step
---------------

The option ``affine_step=True`` (Mehrotra's predictor-corrector method), with its default options, on
the examples and benchmarks of the repository, solved with and without it from the same starts
(``tc.equilibrium`` takes the whole correction, the other solvers the weighted one; see
:ref:`measurements-weight`):

- **Newton steps.** Fewer on every problem but the unicycle's MPC-MHE as an equilibrium: by 1.5 to 3
  times on most problems with scalar inequalities (medians: 14 to 9 on a lasso, 29 to 9 on an SVM, 31
  to 12 on the unicycle's :term:`MPC`), by less on most with matrix inequalities (10 to 8 on a nearest
  correlation matrix, 13 to 11 on a largest eigenvalue).
- **Time.** Each Newton step costs 1.1 to 2.1 times as much (one more solve with the same
  factorization, and a second line search), the most on small problems. With scalar inequalities, the
  solves take 0.4 to 0.9 times as long on most problems, but 1.1 to 1.7 times on five of them (the
  MPC of the DC motor and of the quadcopter among them); with matrix inequalities, from 0.5 to 1.7
  times.
- **Failures.** It fails on some solves of one problem that the default always solves, the
  unicycle's MPC-MHE, a nonconvex game: 24 of 370 closed-loop solves as an equilibrium, 12 as a
  min-max. Conversely, on the minimum-volume ellipsoids (a log-det cost), it takes about 17 steps
  where the default needs about 105.

.. _measurements-coupled:

Separate steps for the primal and dual variables
------------------------------------------------

With ``same_step=False``, on 26 test problems, the separate steps saved up to 19% of the
Newton steps on some (MPC, the largest eigenvalue) but failed on 5 that the same step solves (max
cut, the H-infinity norm, an l1 regression, a nonconvex game).

.. _measurements-weight:

Weighting Mehrotra's correction
-------------------------------

``weight_correction=True``, the default of ``tc.optimize`` and ``tc.minmax`` with
``affine_step=True``, against the whole correction (``False``), from the same starts:

- **Failures.** The weighted correction solves every problem on which the whole one fails, but for
  one ellipsoid and the unicycle's MPC-MHE: a robust L1 regression (the whole correction fails all 3
  solves), 2 of 10 instances of an :math:`H_\infty` norm, 1 of 100 of the Hougen-Watson estimation, and
  3 of 100 solves of the unicycle's MPC. Of 10 minimum-volume ellipsoids, within 100 steps, it fails 1
  and the whole one 3.
- **The unicycle's MPC-MHE.** As a min-max, 12 of 370 solves fail with the weighted correction and 15
  with the whole one. As an equilibrium, 48 against 24, which is why ``tc.equilibrium`` keeps the whole
  one by default.
- **Newton steps.** Between 13% fewer and 30% more on most problems, and 4 times fewer on the
  :math:`H_\infty` norm.

.. _measurements-semidefinite:

Semidefinite constraints
------------------------

On 10 instances of each semidefinite example, ``same_step=False`` saves Newton steps on the
largest eigenvalue (19%), costs on the others (twice as many on max cut), and fails on 2 instances
of max cut and 1 of the H-infinity norm that the same step solves.

The affine step, with its default options, saves Newton steps on all (medians over the 10 instances:
Lyapunov 8 to 5, H-infinity norm 26.5 to 10, state feedback 22 to 20, max cut 15 to 11, nearest
correlation 10 to 8, largest eigenvalue 13 to 11), but time only on the first two, since each step
costs more. On the minimum-volume ellipsoid (a log-determinant cost), the default needs about 105
Newton steps (8 of 10 instances exceed a limit of 100, none one of 200); the affine step takes about 17,
but fails on 1 of 10 within 100.

.. _measurements-discretization:

The discretization of MPC and MHE
---------------------------------

On the closed loops of the unicycle, the trapezoidal rule (with the controls held) works as well
as forward Euler for the MPC (1000 steps, no failure with either) and for the MPC-MHE solved as an
equilibrium (370 solves, no failure), but solved with the min-max solver, 28 of its 370 solves fail
against none with forward Euler in that run (rounding alone makes it 0 to 20, see
:ref:`example-mpcmhe-unicycle`). The closed loops follow different paths, though: from 10 random
starts, the first min-max solve fails 8 times with forward Euler and 6 times with the trapezoidal
rule. The equilibrium version, which weighs the disturbance less (:math:`\lambda_d = 1` against
50), converges from all of them; at the same weight it fails from 6, and the min-max solver
converges from all 10 with ``mu0=10``.

.. _measurements-lu-order:

The order of the LU's pivots
----------------------------

The argument ``typical_instance`` of ``tc.equilibrium``, on the backend ``"c"``, on the min-max
MPC-MHE of the TensCalc paper (``examples/tenscalc_paper/mpcmhe_arx.py``): the random order of the
pivots fails 18 solves of 100 at a horizon of 158 and every solve at 1000; the order from one
typical instance fails none of 100, 200 and 30 at horizons 158, 398 and 1000, in about 5 Newton
steps.

.. _measurements-minmax:

Min-max against equilibrium
---------------------------

The same zero-sum game, the min-max MPC-MHE of the TensCalc paper, on ``"c"``: ``tc.minmax`` takes
87, 270 and 992 microseconds per Newton step at horizons of 158, 398 and 1000, against 140, 607 and
2,041 for ``tc.equilibrium`` with its LU and a typical instance; its option ``factorization="normal_equations"`` took 1,664
at 158.

.. _measurements-scaling:

How the solve times grow, and a comparison with Ipopt
-----------------------------------------------------

The timing studies of the TensCalc paper, on its examples (:ref:`examples-paper`), which measure how the solve times change with the size of the problem, its
sparsity and the options of the generated code, and compare them with Ipopt's, have scripts of their
own, which write their results (JSON files and plots) to the folder given as their first argument.
Some read the paper's measurements with ``--paper`` (optional: without it, only pyTensCalc's results
are reported): these are the ``.mat`` files of the paper's MATLAB scripts, which are not distributed
with pyTensCalc or TensCalc.

Scaling with the size
~~~~~~~~~~~~~~~~~~~~~

The script ``scaling.py`` measures, for each example and each size of the paper (:math:`N = 10,
25, 63, 158, 398, 1000`), the build time, the size of the library, the data memory, the nonzeros of
the Newton matrix and of its factor, and the solves, and fits the exponent :math:`b` of :math:`a
N^b` on the last 3 sizes, as the paper's ``complexityFit.m``:

.. code-block:: sh

   uv run --group examples python examples/tenscalc_paper/scaling.py OUTPUT_FOLDER \
       --problems lasso svm --paper FOLDER_OF_THE_PAPERS_MAT_FILES

The data memory (the doubles that the generated code stores) and the nonzeros of the Newton matrix
grow as :math:`N` on every example but the lasso, whose Newton matrix depends only on its 20
features, as in the paper (:math:`N^2`
for the dense LQR). pyTensCalc builds in seconds where TensCalc took minutes (lasso: 7 against 2,023
seconds at :math:`N = 1000`; SVM: 18 against 3,991).

.. figure:: examples/figures/scaling_mpcmhe_arx.png
   :width: 100%
   :alt: Scaling of the min-max MPC-MHE of an ARX model

   The output of scaling.py for the min-max MPC-MHE of the paper (equilibrium version), against the
   paper's measurements: build time, library size, data memory, nonzeros of the Newton matrix and
   of its factor, median solve time and mean Newton steps, against N. The exponents of the fits
   are in the legends.

.. figure:: examples/figures/scaling_lasso.png
   :width: 100%
   :alt: Scaling of the lasso

   The same for the lasso, whose Newton matrix depends only on its 20 features: its nonzeros do not
   grow with N.

.. _measurements-lqr:

Sparse against dense LQR
~~~~~~~~~~~~~~~~~~~~~~~~

The script ``lqr_full_vs_sparse.py`` measures the two formulations of the constrained LQR at the
paper's sizes, :math:`N = 10, 17, 30, 53, 92, 160`, and plots them with the paper's measurements
(``lqr_full_vs_sparse.png``):

.. code-block:: sh

   uv run --group examples python examples/tenscalc_paper/lqr_full_vs_sparse.py OUTPUT_FOLDER \
       --seconds 20

As in the paper, the dense formulation is faster only at the smallest sizes, and the sparse one
scales linearly (median solve times in microseconds, 20 seconds of solves per size, the paper's in
parentheses):

.. list-table::
   :header-rows: 1

   * - :math:`N`
     - dense
     - sparse
     - nonzeros, dense / sparse
   * - 10
     - 18 (15)
     - 20 (24)
     - 142 / 146
   * - 30
     - 98 (66)
     - 73 (71)
     - 1,022 / 446
   * - 92
     - 1,314 (960)
     - 182 (232)
     - 8,834 / 1,376
   * - 160
     - 11,119 (19,370)
     - 320 (419)
     - 26,242 / 2,396

Time of each Newton step
~~~~~~~~~~~~~~~~~~~~~~~~

The script ``iteration_times.py`` times each Newton step of 4 consecutive solves of the sparse LQR
at :math:`N = 100`, each from a new random instance, as the paper's figure of the computation time
of each iteration. It builds the solver with ``c_flags=("-O1", "-D<CLASSNAME>_ITERATION_TIMES")``,
which makes the C loop record the time at the start of each iteration
(:func:`~pytenscalc.solvers.ipm_solver_c.iteration_times`), and reports the median of 20
repetitions, each from a fresh instance of the class:

.. code-block:: sh

   uv run python examples/tenscalc_paper/iteration_times.py OUTPUT_FOLDER

In the paper, the first iteration of the first solve took about 150 microseconds, the first
iteration of the next solves about 35 and the others about 25: the generated code keeps the values
it computed, so later solves reuse what depends only on what did not change. In pyTensCalc, every
step takes 12 to 16 microseconds, and the first step of a solve at most 1.7 microseconds more than
the median of the others, also from a fresh instance, which computes everything: here, the work that
later solves could reuse is small. Only the very first solve of the process is slower, 56
microseconds for its first step, when its code and data are not yet in the processor's caches.

Options of the code generation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The script ``codegen_options.py`` is the counterpart of the paper's studies of the compiler's
optimization flags, of ``maxInstructionsPerFunction`` and of ``minInstructions4loop``. They map to
the options ``c_flags`` (default ``None``: ``-O1`` on ``c``, ``-O0`` above 3 million operands),
``c_max_operands_per_function`` (default 300; it counts the operands a C function reads, not its
instructions) and ``c_min_instructions_for_loop`` (default 8; 0 writes no loops). It builds each
example at :math:`N = 63` and 398 with each setting, the MPC-MHE twice (as an equilibrium,
``mpcmhe_arx``, and with ``tc.minmax``, ``mpcmhe_arx_minmax``), and measures the build, the library
and the solves:

.. code-block:: sh

   uv run --group examples python examples/tenscalc_paper/codegen_options.py OUTPUT_FOLDER \
       --paper FOLDER_OF_THE_PAPERS_MAT_FILES

The times below are per Newton step, so that settings compare even when rounding changes a solve's
path; two runs of the same setting differed by up to 30%, so smaller differences are noise.

- **Compiler flags.** Against ``-O1``, ``-O0`` (TensCalc's default) is 1.5 to 2.7 times slower,
  ``-O2``, ``-O3`` and ``-Os`` take 0.64 to 1.02 times as long, and ``-Ofast`` 0.44 to 0.78 times,
  but it gives up IEEE arithmetic (it assumes no NaN or infinity and reorders sums) and its builds
  can take much longer (456 against 17 seconds for Hougen-Watson at :math:`N = 398`).
- **Size of the functions.** From 50 to 1000 operands, the times stay within the noise, except
  localization at :math:`N = 398`, 20% faster at 1000 than at the default 300, and Hougen-Watson at
  :math:`N = 398`, about 30% slower at 50.
- **Loops.** Thresholds from 8 to 100 instructions give the same times. Without loops, the libraries
  are 2 to 15 times larger, the builds 1.6 to 10 times longer, and at :math:`N = 398` the solves up to
  2.5 times slower per step (localization; the MPC-MHE: 1148 against 568 microseconds, with a 14.4 MB
  library).

Per solve, at :math:`N = 63` and 398 and the same flags (other than ``-O0``), pyTensCalc's solves
take 0.43 to 0.92 times the paper's on the SVM, Hougen-Watson, localization and :term:`MPC`
examples, and 0.52 to 1.09 times on the lasso. The MPC-MHE takes 0.30 to 0.92 times the paper's as
an equilibrium (an LU of the Newton matrix, which is not symmetric), and 0.14 to 0.57 times with
``tc.minmax`` (an LDL of a symmetric matrix), the faster choice for this zero-sum game: 0.28 to 0.57
times at :math:`N = 63` and 0.14 to 0.26 times at 398.

Ipopt through CasADi
~~~~~~~~~~~~~~~~~~~~

The script ``ipopt_casadi.py`` solves the examples (all but the min-max MPC-MHE) with Ipopt through
CasADi, as the paper's comparison, and solves every instance with pyTensCalc too, to compare the
costs:

.. code-block:: sh

   uv run --group examples --group bench python examples/tenscalc_paper/ipopt_casadi.py OUTPUT_FOLDER

Ipopt's median times (its ``t_wall_total``) are 11 to 35 times pyTensCalc's at :math:`N = 1000` and
150 to 800 times at :math:`N = 10`, where Ipopt takes at least 5.8 ms (2,200 times on the SVM).
The costs agree, with two exceptions: on the SVM at :math:`N = 10`, which has fewer samples than
features, Ipopt reports success on most instances at higher costs than pyTensCalc's; and on the
nonconvex Hougen-Watson problem, Ipopt found a lower cost once (in 803 instances at :math:`N =
25`).
