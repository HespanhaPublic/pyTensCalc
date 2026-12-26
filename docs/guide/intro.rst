Introduction
============

pyTensCalc generates optimized code for computations on *tensors*, that is, multi-dimensional
arrays. It was designed to solve nonlinear constrained optimizations very efficiently, but its code
generation engine can produce code for much more general computations. It is a Python port of
`TensCalc <https://github.com/hespanha/tenscalc>`_, a MATLAB toolbox; the page
:doc:`../tenscalc-users` lists what changes for readers who know TensCalc.

pyTensCalc is aimed at problems where many computations (for example, optimizations) must run
fast, with parameters that change from one instance to the next while the structure of the
computation stays the same. This is common when the computation depends on measured data and the
optimum must be found for large or evolving datasets: robust estimation and classification, maximum
likelihood estimation, model predictive control (:term:`MPC`: choosing the next control inputs by
optimizing the predicted behavior of a system over a :term:`horizon`, again at every sampling time), moving
horizon estimation (:term:`MHE`: estimating the current state of a system by fitting a model to its last
measurements), and combined MPC-MHE, which requires a saddle-point equilibrium (a point that is a
minimum for one player, the controller, and a maximum for the other, the disturbance).

Reading this guide
------------------

To solve a first optimization, read :doc:`install` (with its check example); :doc:`basics`, through
"Symbolic variables"; in :doc:`operations`, "Indexing, reshaping and concatenation", "Arithmetic
operations" and "Comparisons and constraints"; and in :doc:`optimization`, "A first example", "How
the solver works, in short", "The solver class", "When a solve fails", "Repeated solves", "Common options", "Convex
problems" (its first paragraph) and "Writing problems for the solver"; for control and
estimation, also its section "Model predictive control and moving horizon estimation".
:doc:`debugging` helps when a solve fails. The rest can wait until it is needed:
:doc:`computation` (code generation for computations other than the solvers), the tensor product
and the linear algebra of :doc:`operations`, "The method" and the options of :doc:`optimization`,
and its sections on :term:`Nash equilibria <Nash equilibrium>`, :term:`min-max problems <min-max problem>` and semidefinite constraints (constraints
that a symmetric matrix have only positive eigenvalues).

To evaluate formulas and their derivatives many times, without a solver, read :doc:`install`,
:doc:`basics` and :doc:`operations`, then the lessons of :doc:`/examples/code-generator`, and
:doc:`computation` for the details. In either case, :doc:`/examples/index` helps to find an example
close to your problem.

The terms of optimization the guide uses (barrier parameter, Newton matrix, dual variable and
others) are explained in plain words in the :doc:`glossary`, which is always in the menu; a
term links to its entry where it first appears on a page.

How does the syntax compare with numpy?
---------------------------------------

Computations are written with operations on symbolic variables that resemble numpy's operators and
functions: ``+ - * / **`` act entry by entry, ``@`` is the matrix product, ``.T`` the transpose and
``[]`` indexing, with 0-based indices and numpy's rules (an integer index drops a dimension, a
slice keeps it). Functions have numpy's names where numpy has the operation (``sum``,
``maximum``, ``concatenate``, ``reshape``...) and TensCalc's names for its own concepts
(``tprod``, ``vec2tensor``, ``ldl``...). Readers who know the optimization packages CVXPY or CasADi will find some of their names too
(:doc:`../porting`). The
example below builds a matrix-vector product and evaluates it numerically with
:func:`pytenscalc.symbolic.evaluate.evaluate`:

.. code-block:: python

   import numpy as np
   import pytenscalc as tc

   A = tc.variable("A", 2, 3)
   x = tc.variable("x", 3)
   y = A @ x + 1  # shape (2,)
   print(tc.evaluate(y, {"A": np.ones((2, 3)), "x": np.arange(3.0)}))  # [4. 4.]

A few differences from numpy must be kept in mind:

* pyTensCalc is strict about shapes: only scalars are expanded to the shape of the other operand,
  so a vector of shape ``(2,)`` and a matrix of shape ``(2, 1)`` cannot be added without an explicit
  reshape (:ref:`no broadcasting <basics-no-broadcasting>`). This is likely the cause of most errors
  of numpy users who start with pyTensCalc.
* A few functions behave differently from numpy's function of the same name; for example, the
  inverse ``inv`` and the determinant ``det`` apply only to a matrix factored by ``ldl`` or ``lu``
  (``tc.det(tc.lu(M))``; see :doc:`operations`).
* Some functions do not exist in numpy but lead to more efficient code; most notably ``tprod``, a
  general product of tensors (:ref:`operations-tprod`), which ``tc.einsum`` also writes with
  numpy's notation.
* ``tc.sum_squares(x)`` is the *squared* Euclidean norm, the sum of the squares of the entries.

Why is the generated code fast?
-------------------------------

The speed comes from a combination of features, all automated in the code generation:

* intermediate results are reused within and across the iterations of the solver: the generated
  code recomputes a value only when an input it depends on has changed (see
  :ref:`computation-dependency-groups`);
* the *sparsity* of the matrices is found when the code is generated and exploited: the entries
  known to be zero whatever the data (:term:`structural zeros <structural zero>`, such as the off-diagonal entries of a
  diagonal matrix) are never computed or stored;
* the generated C code allocates no memory at run time: its state has sizes fixed when the code
  is generated;
* the C code is flat, which helps the pipelining and caching of the processor.

The price of this speed is that the structure of the computation is fixed when the code is
generated. This has two consequences:

* the sizes of all variables must be given when the code is generated, and
* the sparsity of every computation is found when the code is generated, assuming that the values
  of the parameters are, in general, nonzero.

What code does pyTensCalc generate?
-----------------------------------

The same computation, or the same solver, can be generated by five :term:`backends <backend>`, chosen with the
argument ``backend`` of the solver generators (such as
:func:`~pytenscalc.solvers.optimize_solver.optimize`); :doc:`optimization` describes them in detail. If
unsure, start with ``"python"``, and switch to ``"c-blocks"`` once the problem works and speed
matters (on small problems, try ``"c"`` too).

``"python"``
   Python code on dense numpy arrays: the quickest to build and the reference for the other
   backends, but slow on large sparse problems.

``"python-sparse"``
   Python code on numpy arrays that hold only the nonzero entries: the choice for sparse problems
   without a C compiler.

``"python-scipy"``
   Python code on SciPy sparse matrices, as TensCalc's MATLAB code: quick builds, and problems too
   large for the other sparse backends.

``"c"``
   C code with one instruction per nonzero entry, and the whole solver loop in C, compiled into a
   library: the fastest solves of small and mid-size problems, in milliseconds.

``"c-blocks"``
   C code written as loops over blocks of entries, whose size does not grow with the size of the
   problem: the most scalable backend, for large structured problems such as :term:`MPC` and :term:`MHE` over long
   horizons.

The generated classes look the same from Python whatever the backend: they differ in the speed of
their build and of their solves, compared in `How fast is it?`_. The changes from TensCalc behind
these speeds are in :doc:`../changes`.

Which optimizations is pyTensCalc best at?
------------------------------------------

pyTensCalc is aimed at optimizations that must be solved many times, fast. With the backend ``"c"``, these are
problems with up to a few thousand variables and constraints, solved in a few milliseconds, or
up to half a second for the largest :term:`MPC` problems timed. With ``"c-blocks"``, whose code does not grow
with the size of the problem, they can be larger when their structure repeats, as in MPC and :term:`MHE`
over long horizons: problems with about 1700 to 5000 variables are solved in 6 to
76 milliseconds, and no limit was reached up to the largest timed, MPC and MHE problems with 36000
to 85000 unknowns (about 1 second per solve for the largest that converge) and a smoothing problem
with 500000 unknowns and 400000 inequalities (0.74 seconds), built in at most about 2 minutes;
``"c"`` took 19 minutes and 18 GB of memory to build a problem with 50000 unknowns. The variables
to optimize can be tensors of any number of dimensions, and the cost function and constraints are
written as formulas with Python operators on symbolic tensors.

You do not need to know the method to use pyTensCalc. For readers who do, the solvers use primal-dual
:term:`interior-point <interior-point method>` methods: algorithms that stay strictly inside the
inequality constraints and approach their boundary only as they converge, updating the variables
(the primal variables) and the multipliers of the constraints (the :term:`dual variables <dual variable>`) together. A
multiplier measures how much the optimal cost would improve if its constraint were loosened
slightly; it is zero for a constraint that does not limit the solution. The
derivatives they need are computed symbolically, so no derivative has to be written by hand. Besides
minimization (:func:`~pytenscalc.solvers.optimize_solver.optimize`), pyTensCalc generates solvers for Nash
equilibria (:func:`~pytenscalc.solvers.equilibrium_solver.equilibrium`) and :term:`min-max problems <min-max problem>`
(:func:`~pytenscalc.solvers.minmax_solver.minmax`).

How fast is it?
---------------

The table gives the time of one solve, in milliseconds, on four problems from TensCalc's examples,
each solved to the same optimum by every tool (to 6 digits or better). The other
tools are TensCalc; CasADi, a package for writing formulas and their derivatives, with the
general-purpose solver IPOPT; and CVXPY, a package for writing convex problems, with the solver
Clarabel:

* ``sls_box_400_32``: least squares with box constraints, dense, 32 variables;
* ``l1l2_1000``: smoothing of 1000 measurements with L1 penalties written as inequality
  constraints, sparse, about 5000 variables and 4000 inequalities;
* ``mpc_dcmotor_30``: model predictive control of a DC motor, linear-quadratic, :term:`horizon` 30;
* ``mpc_unicycle_200``: model predictive control of a unicycle, nonlinear, horizon 200, about 1200
  variables and 1000 equalities.

.. Sources (update after every retiming, with the ratios and build times in the text below):
   pyTensCalc and TensCalc columns from the main tables of benchmarks/README.md
   (results/timings_pytenscalc.json, results/timings_tenscalc.json); CasADi and CVXPY from their
   interleaved runs (results/timings_casadi.json, results/timings_cvxpy.json), which also give the
   ratios quoted below the table.

.. list-table:: Solve time (ms)
   :header-rows: 1
   :stub-columns: 1
   :class: compact-table

   * - Problem
     - pyTensCalc ``"c"``
     - pyTensCalc ``"c-blocks"`` (scalable)
     - pyTensCalc ``"python-sparse"``
     - TensCalc C
     - TensCalc MATLAB
     - CasADi (IPOPT)
     - CVXPY (Clarabel)
   * - ``sls_box_400_32``
     - 0.45
     - 0.49
     - 19.6
     - 0.62
     - 13.3
     - 30.2
     - 9.6
   * - ``l1l2_1000``
     - 4.6
     - 4.8
     - 145
     - 16.2
     - 421
     - 205
     - 32.5
   * - ``mpc_dcmotor_30``
     - 0.15
     - 0.14
     - 20.2
     - —
     - —
     - 10.3
     - 2.1
   * - ``mpc_unicycle_200``
     - 2.0
     - 2.0
     - 93
     - —
     - —
     - 42.9
     - —

These times use a setting (``regularization="curvature"``, or ``"inertia"`` for ``mpc_unicycle_200``) that is
not the default. The default is more reliable on :term:`nonconvex <convex>` problems and takes up to 1.4
times longer per :term:`Newton step` (one iteration of the solver); on problems recognized as convex, it
takes about as long. You need not choose: :doc:`optimization` has the details.

On a MacBook Pro (Intel Core i7-8850H, 2018), December 2026; medians of repeated solves, from the
same starting point. TensCalc was timed on the first two problems only; CVXPY solves only :term:`convex`
problems (problems with a single bowl-shaped valley, where any :term:`local minimum` is the global one). Times vary from run to run, so the speeds are best
compared in separate runs that alternate pyTensCalc's ``"c"`` solvers with the other tools. There,
with an earlier version of pyTensCalc that took up to 2.4 times as many Newton steps, each of them shorter,
CasADi is 21 to 71 times slower than ``"c"`` on these problems and CVXPY 5 to 21 times (these ratios
differ somewhat from those of the table's columns). Most of CasADi's time is
IPOPT's own work, not the evaluation of the functions, so compiling them does not help (the table
gives CasADi's virtual machine).

The code and the build time of ``"c"`` grow with the size of the problem, those of ``"c-blocks"`` only
with the number of blocks. On these problems, the solves of ``"c-blocks"`` take 0.97
to 1.1 times as long as those of ``"c"``, and it builds the largest of them in 5 seconds
against 17. On
the largest :term:`MPC` problems of the benchmarks, it is much faster: on a quadcopter over 500 samples
(about 3500 variables), its Newton steps take 0.38 times as long as
those of ``"c"`` (its solves: 23 against 43 ms), and on a combined MPC and :term:`MHE` of a unicycle, 0.15 times (77 against 488
ms per solve).

The price of this speed is the build: the solvers above take 1.9 to 17 seconds to generate and
compile, while CasADi and CVXPY build in a fraction of a second. A build is done once per problem
structure and cached, so it is paid back after about 80 to 260 solves compared with
CasADi, and 560 to 940 compared with CVXPY, as in MPC and MHE, where the
same problem is solved at every sampling time with new data. The full tables, with more problems,
all the backends and CVXPYgen, are in the repository's
`benchmarks/README.md <https://github.com/HespanhaPublic/pyTensCalc/blob/main/benchmarks/README.md>`_.

How does it compare with other solvers?
---------------------------------------

pyTensCalc combines the generality of a nonlinear solver with the speed of code generated for one
problem:

- **As robust as Ipopt, and 71 times faster** in the median. On the collections that Ipopt can take,
  pyTensCalc solves 1842 of 2062 problems and Ipopt 1850. pyTensCalc also takes
  :ref:`matrix inequalities <optimization-semidefinite>`, which Ipopt does not.
- **Faster than Clarabel, and not restricted to** :term:`convex` **problems.** On the convex problems,
  all that Clarabel solves, pyTensCalc is 2.3 times faster in the median, and 5.3 times on control
  problems.
- **As fast as CVXPYgen, for a much wider class of problems.** CVXPYgen also generates a solver in C
  for each problem, but only for convex ones. On those, pyTensCalc is 1.1 times faster in the median,
  and 1.7 times on control problems.

None of the three solves the :term:`min-max problems <min-max problem>` and Nash equilibria that
pyTensCalc also solves.

The two figures give the evidence. They compare pyTensCalc's backend ``"c-blocks"`` with the three
solvers on about 2000 minimizations: public collections of test problems (the MINLPLib problems
without integer variables, CUTEst, BARON, COPS, Maros-Meszaros, SDPLIB and a set of :term:`MPC`
problems) and pyTensCalc's own examples.

- **Ipopt** takes general nonlinear minimizations, as pyTensCalc does, but no matrix inequalities
  (SDPLIB).
- **Clarabel** takes only convex problems: here, the convex examples of pyTensCalc, the last
  three collections, and the 230 problems of CUTEst and BARON with a convex quadratic cost and linear or
  convex quadratic constraints.
- **CVXPYgen**, with its solver QOCO, takes the same convex problems but no matrix inequalities. As
  pyTensCalc, it first generates a solver in C for the problem; the other two need no code generation.

.. Sources (update after a new run): benchmarks/plot_comparison.py, from
   results/comparison_*.json; the numbers in the text are those that it prints, and medians of the
   ratios of solve_median, python_median and setup_median in the same files.

.. figure:: figures/solver_times.png
   :width: 100%
   :alt: Solve times of pyTensCalc against those of Ipopt, Clarabel and CVXPYgen, one point per problem

   Time of one solve. Each point is a problem that both solvers solve to the same cost, with similar
   tolerances; pyTensCalc is faster below the thick dashed line.

Against Ipopt, pyTensCalc is faster on all but 4 of 1578 problems, most of which are small: 71 times
faster in the median, 17 times on the control problems, and 11 times on the quadratic programs of
Maros-Meszaros.

Against Clarabel, pyTensCalc is faster on 327 of 408 problems:

- on the control problems, pyTensCalc is faster on all of them, 5.3 times in the median;
- on the smallest problems, those that Clarabel solves in less than 0.02 ms, the two are about as fast;
- on the others, pyTensCalc is faster on 196 of 238, 2.4 times in the median. Clarabel does better on
  badly scaled problems, where it takes fewer iterations, and on some irregular sparse ones.

Against CVXPYgen, with both codes compiled with the same options, pyTensCalc is faster on 175 of 316
problems:

- on the control problems, pyTensCalc is faster on 71 of 72, 1.7 times in the median;
- on the smallest problems, those that CVXPYgen solves in less than 0.02 ms, CVXPYgen is 1.2 times
  faster in the median;
- on the others, pyTensCalc is faster on 60 of 100, 1.2 times in the median.

What these times include matters:

- **The build is left out**, for pyTensCalc and CVXPYgen. It takes from seconds to several minutes for
  each problem (`How fast is it?`_ says when it pays back).
- **The setup of the solver:** Ipopt's times include it. Clarabel's do not, since a program that solves
  the same problem with new data can keep the solver; one that creates it for each solve takes 4.8
  times as long as pyTensCalc in the median, instead of 2.3.
- **The call from Python is left out.** It adds about 0.02 ms to a solve of pyTensCalc and more to the
  others, 0.07 to 0.14 ms. Counting it, pyTensCalc is 37 times faster than Ipopt in the median, 2.2
  times faster than Clarabel and 2.3 times faster than CVXPYgen.

.. figure:: figures/solver_robustness.png
   :width: 100%
   :alt: Share of the problems of each collection that pyTensCalc, Ipopt, Clarabel and CVXPYgen solve

   Problems solved, each solver with its default options. The light bars are the problems that
   were not built within the limits: 8 GB of memory and 5 to 15 minutes, depending on the
   collection.

pyTensCalc is essentially as robust as Ipopt: outside Maros-Meszaros, it solves 77 problems that Ipopt
does not, and Ipopt 49 that pyTensCalc does not. On SDPLIB, it solves 24 of the 32 semidefinite
programs, and Clarabel 21.

The exception is large sparse problems with no repeated structure, as many of Maros-Meszaros, whose C
code takes too much time or memory to generate. pyTensCalc solves 89 of those 138, more than twice as
many as CVXPYgen (39), but Ipopt solves 125 and Clarabel 126, and either is then the better choice.
With CVXPYgen's compiler options, which take the compiler longer, pyTensCalc solves 69. The backend
``"python-scipy"`` can build some of the others, but its solves are slower than Clarabel's.

The times are medians of repeated solves on a desktop computer (Intel Core i9-10900X, Linux), with
eight problems running at a time, in December 2026.

Future work
-----------

An experimental JAX backend (``backend="jax"``) exists, but its solve times are not yet competitive.
