.. _examples-least-squares:

Least squares and estimation
============================

These examples fit data by minimizing a :term:`convex` cost with
:func:`tc.optimize <pytenscalc.solvers.optimize_solver.optimize>`: a linear model whose coefficients
must stay within bounds or satisfy equations, or form a matrix; a smooth curve through data with a
few very wrong measurements; a linear model in which only a few variables matter; and the weighted
average of given points that is nearest to a target. Most solve one problem several ways, to show how
each is written and what it costs, and check the solutions against numpy, SciPy or a closed form. The solve
times are together at the end, in `Timings`_. More problems of fitting are on another page:
:ref:`example-lasso`, :ref:`example-svm`, :ref:`example-hougen-watson` and
:ref:`example-localization`.

.. _example-sls:

Least squares, with and without bounds
--------------------------------------

Least squares finds the coefficients of a linear model that best fit the data; bounds keep the
coefficients in a range that makes sense. The script solves one problem in four ways: with numpy,
with a solver, with a slack variable and with bounds on the variable.

.. math::

   \min_{x} \frac{1}{N}\|A x - b\|^2,
   \qquad
   \min_{x,\,v} v \ \ \text{subject to}\ v \ge \frac{1}{N}\|A x - b\|^2,
   \qquad
   \min_{x} \frac{1}{N}\|A x - b\|^2 \ \ \text{subject to}\ 0 \le x \le 0.05

The matrix :math:`A` is :math:`N = 400` by 32 and :math:`b` has 400 entries, both random; :math:`x`
has 32 entries. The bounds hold entry by entry. In the second problem, the slack variable :math:`v`
is a scalar that must be at least the cost: minimizing :math:`v` pushes it down to the cost, so the
solution is the same. The excerpt is the third problem.

.. code-block:: python
   :class: no-test

   def build_solver(N, n, folder):
       A = tc.variable("A", N, n)
       b = tc.variable("b", N)
       x = tc.variable("x", n)
       J = tc.sum_squares(A @ x - b) / N

       return tc.optimize(
           objective=J,
           variables=[x],
           constraints=[x >= 0, x <= 0.05],
           parameters=[A, b],
           outputs={"J": J, "x": x},
           backend="c",
           classname="tmp_minslsc2",
           folder=folder,
       )

   Solver = build_solver(N, n, folder)
   solver = Solver()
   solver.set(A=A, b=b, x=x0)  # numpy arrays: the data and a first guess
   result = solver.solve(mu0=1.0, max_iter=30)
   assert result.success
   x_star = solver.get_outputs()["x"]

**Options.** The script also passes two options that the solution does not need:
``c_max_operands_for_o1=0`` compiles the C code without optimization (``-O0``), as the original example
does, which is faster to build and slower to run, and ``verbose_level=3`` prints a line per iteration.

**Run it.** The script is ``examples/sls.py``:

.. code-block:: sh

   uv run python examples/sls.py [--plot [FOLDER]] [--show]

With ``--plot``, it also saves the figure below, and ``--show`` displays it.

**Results.** The script prints the exit reason, the :term:`Newton steps <Newton step>` and the cost
of each solve. It checks the unconstrained solution against ``numpy.linalg.lstsq``, the cost with
the slack variable against the least-squares cost, and the solution with bounds against SciPy's
``lsq_linear``. The problem with bounds takes 11 Newton steps (see `Timings`_).

.. figure:: figures/sls_solutions.png
   :width: 80%
   :alt: Entries of the two solutions

   The entries of the unconstrained solution and of the solution with bounds: the bounds clip the
   entries that leave the box, and the others move as well.

**Notes.** This is a port of TensCalc's ``examples/sls.m``, with the same data: numpy's
``RandomState(5489)`` is MATLAB's ``mt19937ar`` stream with seed 0, read column by column. As in
MATLAB, each solver uses the C :term:`backend` and is called twice; ``lsq_linear`` takes the place
of MATLAB's ``quadprog``. The problem with bounds is the benchmark ``sls_box_400_32``.

.. _example-slseq:

Least squares with equality and inequality constraints
------------------------------------------------------

A fit must sometimes satisfy some linear equations exactly, and keep its coefficients within bounds.
The script solves a large least-squares problem without constraints, with linear equalities, with
bounds, and with both.

.. math::

   \min_{x} \|A x - b\|^2
   \quad \text{subject to} \quad
   C x = d, \quad -0.02 \le x \le 0.02

The matrix :math:`A` is 10000 by 800 and :math:`C` is 40 by 800, so :math:`x` has 800 entries and
there are 40 equalities. The data are random; :math:`A` and :math:`b` are divided by
:math:`\|b\|`, and :math:`C` and :math:`d` by :math:`\|d\|`. The excerpt is the problem with both
kinds of constraints.

.. code-block:: python
   :class: no-test

   x = tc.variable("x", n)
   J = tc.sum_squares(A @ x - b)
   eq = C @ x - d

   Solver = tc.optimize(
       objective=J,
       variables=[x],
       constraints=[eq == 0, x >= -0.02, x <= 0.02],
       parameters=[A, b, C, d],
       outputs={"J": J, "x": x},
       options=tc.OptimizeOptions(verbose_level=3),
       backend="python-sparse",
       classname="tmp_minslsceqin",
   )

**Options.** All those of the method are the defaults. The :term:`backend` ``"python-sparse"`` needs
no C compiler, and is 3 times faster per :term:`Newton step` than the dense ``"python"`` here.

**Run it.** The script is ``examples/slseq.py``:

.. code-block:: sh

   uv run python examples/slseq.py [--plot [FOLDER]] [--show]

With ``--plot``, it saves a figure of the solution with equalities against the solution with bounds,
and against the solution with both; ``--show`` displays it.

**Results.** The script prints the exit reason, the Newton steps, the solve time (see `Timings`_)
and the cost of each solve; with bounds, also the range of :math:`x` and :math:`\|Cx - d\|`. Each
solution is checked against an independent one:

* without constraints, ``numpy.linalg.lstsq``;
* with equalities, the solution of the KKT system: the linear equations that the solution and its
  multipliers satisfy (the optimality conditions);
* with bounds, SciPy's ``lsq_linear``;
* with both, SciPy's ``minimize`` (trust-constr).

**Notes.** This is a port of TensCalc's ``examples/slseq.m``, with the same data and the same
figure. The MATLAB example generates MATLAB code (``class2optimizeCS``), so the port uses a Python
backend; as there, each solver is called twice.

.. _example-mls:

Least squares over a matrix
---------------------------

The unknown of a fit can be a matrix, such as one column of coefficients for each measured output.
The script solves such a problem, without and with bounds on the entries, and the matrix is written
as one variable.

.. math::

   \min_{X} \frac{1}{N}\|A X - B\|_F^2
   \quad \text{subject to} \quad
   0 \le X \le 0.05

The matrix :math:`A` is :math:`N = 100` by 30 and :math:`B` is 100 by 20, both random, so :math:`X`
is 30 by 20; :math:`\|\cdot\|_F^2` is the sum of the squares of the entries (:math:`\|\cdot\|_F` is
the Frobenius norm), and the bounds hold entry by entry.

.. code-block:: python
   :class: no-test

   X = tc.variable("X", n, k)
   J = tc.sum_squares(A @ X - B) / N

   Solver = tc.optimize(
       objective=J,
       variables=[X],
       constraints=[X >= 0, X <= 0.05],
       parameters=[A, B],
       outputs={"J": J, "X": X},
       options=tc.OptimizeOptions(verbose_level=3),
       backend="python-sparse",
       classname="tmp_minmlsc",
   )

**Options.** All those of the method are the defaults. The :term:`backend` is ``"python-sparse"``
because the dense ``"python"`` is about 50 times slower on the problem with bounds.

**Run it.** The script is ``examples/mls.py``:

.. code-block:: sh

   uv run python examples/mls.py [--plot [FOLDER]] [--show]

With ``--plot``, it saves a figure of the entries of the solutions with and without bounds, and
``--show`` displays it.

**Results.** The script prints the exit reason, the :term:`Newton steps <Newton step>`, the solve
time and the cost of each solve, and the first column of both solutions. It checks the unconstrained
solution against ``numpy.linalg.lstsq``, and the one with bounds against SciPy's ``lsq_linear``,
column by column, since the problem separates by columns.

**Notes.** This is a port of TensCalc's ``examples/mls.m``, with the same data and the same figure;
as there, each solver is called twice.

.. _example-smoothing:

Smoothing of measurements with outliers
---------------------------------------

Smoothing recovers a trajectory from noisy measurements by penalizing large accelerations, but a few
very wrong measurements (outliers) pull a least-squares estimate toward them, because the square of
a large error is very large. An absolute value grows more slowly, so it lets a few errors be large.
The script smooths 200 position measurements, some of them outliers, first with squares only (the L2
estimate), and then with sums of absolute values added (L1 penalties; the L1-L2 estimate).

.. math::

   \min_{p} \|y - p\|^2 + w_2 \|a\|^2

   \min_{p,\,n_1,\,a_1} \|y - p - n_1\|^2 + w_2 \|a - a_1\|^2
       + w_{1n} \sum_i |n_{1,i}| + w_{1a} \sum_i |a_{1,i}|

Here :math:`y` holds the measurements taken at the times :math:`t_i`, :math:`p` the positions,
and :math:`a` the accelerations, with :math:`v_i = (p_{i+1} - p_i)/(t_{i+1} - t_i)` and
:math:`a_i = (v_{i+1} - v_i)/(t_{i+1} - t_i)`. In the second problem, the vectors :math:`n_1` and
:math:`a_1` (the 1 stands for L1, not for the first entry) are the parts of the noise and of the
acceleration that pay their absolute value instead of their square, so outliers and jumps cost less. The weights are :math:`w_2 = 10` and :math:`w_{1n} = w_{1a} = 1`.

An absolute value has a corner at 0, which the solver cannot differentiate, so it is written with
slack variables: :math:`-\bar n_1 \le n_1 \le \bar n_1` and
:math:`-\bar a_1 \le a_1 \le \bar a_1`, with :math:`\sum_i \bar n_{1,i}` and
:math:`\sum_i \bar a_{1,i}` in the cost. Minimizing the cost pushes each slack variable down to the
absolute value. In the excerpt, which is the second problem, the slack variables are ``noise1abs``
and ``acceleration1abs``, and ``dt1`` holds the values :math:`1/(t_{i+1} - t_i)`.

.. code-block:: python
   :class: no-test

   velocity = (position[1:] - position[:-1]) * dt1
   acceleration = (velocity[1:] - velocity[:-1]) * dt1[:-1]
   J = (
       tc.sum_squares(measurement - position - noise1)
       + weight2acceleration * tc.sum_squares(acceleration - acceleration1)
       + weight1noise * tc.sum(noise1abs)
       + weight1acceleration * tc.sum(acceleration1abs)
   )
   MinL1L2 = tc.optimize(
       objective=J,
       variables=[position, noise1, acceleration1, noise1abs, acceleration1abs],
       constraints=[
           noise1 <= noise1abs,
           noise1 >= -noise1abs,
           acceleration1 <= acceleration1abs,
           acceleration1 >= -acceleration1abs,
       ],
       parameters=[measurement, dt1, weight1acceleration, weight2acceleration, weight1noise],
       outputs={"J": J, "position": position, "noise1": noise1, ...},
       options=tc.OptimizeOptions(
           scale_cost=1,
           gap_tolerance=1e-3,
           affine_step=False,
           regularization="inertia_refinement",
           verbose_level=2,
       ),
       backend="c",
       classname="tmpC_minl1l2",
       folder=folder,
   )

**Options.** The original example sets two options that differ from the defaults, without giving a
reason: ``scale_cost=1`` multiplies the cost by a constant so that it starts at 1, and
``gap_tolerance=1e-3`` accepts a less accurate solution than the default ``1e-5``. It also
turns off the :term:`affine step` (``affine_step=False``), an extra computation in each iteration that
often saves iterations and is on by default in a convex problem, since it does not seem to speed up
this solver. The script also writes out a default,
``regularization="inertia_refinement"``, which a convex problem may not need but is more robust.

**Run it.** The script is ``examples/l1l2estimationCS.py``:

.. code-block:: sh

   uv run python examples/l1l2estimationCS.py [--plot [FOLDER]] [--show]

With ``--plot``, it saves the figure below, and ``--show`` displays it.

**Results.** The first problem takes 1 :term:`Newton step`, since it is a least-squares problem
without constraints, and the second takes 19 (see `Timings`_). The script prints the Newton steps
and the solve times of each problem, the optimal costs and the sizes of the noises and errors. It
checks the L2 estimate against the solution of its normal equations (the linear equations that say that the
gradient of the cost is zero). For the L1-L2 estimate, it
prints a second value of the cost, which equals the optimal cost at the optimum: minimizing by hand
over the L1 variables leaves Huber functions of the position, quadratic for small errors and linear
for large ones.

.. figure:: figures/l1l2estimationCS_estimates.png
   :width: 100%
   :alt: L2 and L1-L2 estimates with outliers

   The L2 estimate (top three panels) and the L1-L2 estimate (bottom three): the measurements with
   outliers, the estimates against the true position, the estimated noises and the errors. The L1
   penalty puts the outliers in the noise, so the L1-L2 estimate does not follow them, where the
   L2 estimate does (around t = 30, 45 and 125).

**Notes.** This is a port of TensCalc's ``examples/l1l2estimationCS.m``, with the same figure. As
there, both solvers are generated in C and each is called 4 times to time it. The uniform random
numbers are MATLAB's, but not the normal ones, so the measurements and the costs differ from
MATLAB's. The repository's tests check the Huber cost against SciPy's ``minimize`` on a smaller
problem. The two problems are the benchmarks ``l2_200`` and ``l1l2_200``.

.. _example-square-root-lasso:

Square-root lasso regression
----------------------------

When only a few of the independent variables matter, an L1 penalty on the coefficients of a linear
regression sets most of the others to about zero. The script fits such a sparse model with the norm
of the residual, not its square, in the cost (the square-root lasso). The norm is written directly, with
``tc.sqrt``: it has a corner only where the residual is exactly zero, which does not happen with noisy data
(where it could, see :ref:`optimization-smoothness`). :ref:`example-lasso` bounds the L1 norm instead.

.. math::

   \min_{\theta_0,\,\theta} \|y - \theta_0 \mathbf{1} - H \theta\|_2 + \lambda \|\theta\|_1

The vector :math:`y` holds :math:`m = 1000` measurements and :math:`H` the :math:`n = 15`
independent variables of each; :math:`\theta_0` is the offset, :math:`\theta` the coefficients,
:math:`\mathbf{1}` a vector of ones and :math:`\lambda = 10` the weight of the penalty.

The L1 norm, a sum of absolute values, is written as :math:`\sum_i \bar\theta_i`, with slack
variables :math:`\bar\theta \ge \theta` and :math:`\bar\theta \ge -\theta` (``abs_theta`` in the
code). Minimizing the cost pushes each :math:`\bar\theta_i` down to :math:`|\theta_i|`.

.. code-block:: python
   :class: no-test

   v2 = tc.sum_squares(y - theta0 * tc.ones(m) - H @ theta)
   J = tc.sqrt(v2) + weight * tc.sum(abs_theta)

   Solver = tc.optimize(
       objective=J,
       variables=[theta0, theta, abs_theta],
       constraints=[abs_theta > theta, abs_theta > -theta],
       parameters=[weight, y, H],
       outputs={"theta": theta, "theta0": theta0, "J": J},
       options=tc.OptimizeOptions(scale_cost=1),
       backend="c",
       classname="tmp_lasso",
       folder=tempfile.mkdtemp(prefix="pytenscalc_robustRegressL1_"),
   )

**Options.** With ``scale_cost=1``, the solver multiplies the cost by a constant so that it starts
at 1; the original example does it.

**Run it.** The script is ``examples/robustRegressL1.py``:

.. code-block:: sh

   uv run python examples/robustRegressL1.py

**Results.** The solver is generated once, in C, and used on three sets of synthetic data with a
sparse :math:`\theta`. For each set, the script prints the cost and the estimated :math:`\theta_0`
and :math:`\theta` next to the true ones, and checks the cost and :math:`\theta` against SciPy's
``minimize`` (SLSQP) on the same problem.

**Notes.** This is a port of TensCalc's ``examples/robustRegressL1.m``. MATLAB's ``randn`` cannot be
reproduced in numpy, so the data and the results differ from MATLAB's.

.. _example-convex-hull:

Distance to a convex hull
-------------------------

The convex hull of a set of points holds all their weighted averages. The script finds how far a
point is from the convex hull of 100 others, as a problem with a quadratic cost whose unknowns are
the weights: nonnegative numbers that add up to 1.

.. math::

   \min_{x} x^\top (A^\top A) x - (2 A^\top b)^\top x
   \quad \text{subject to} \quad
   \sum_i x_i = 1, \quad x \ge 0

The columns of the 9 by 100 matrix :math:`A` are the points, :math:`b` is the point whose distance
is sought, and :math:`x` holds the 100 weights of the average :math:`Ax`. The cost is
:math:`\|Ax - b\|^2 - \|b\|^2`, with the norm expanded, so the distance is
:math:`\sqrt{J + \|b\|^2}`, with :math:`J` the optimal cost. The products :math:`A^\top A` and
:math:`2 A^\top b` are parameters (``AA`` and ``bA2``), computed once before the solve.

.. code-block:: python
   :class: no-test

   x = tc.variable("x", N)
   AA = tc.variable("AA", N, N)
   bA2 = tc.variable("bA2", N)
   J = x @ AA @ x - bA2 @ x

   Solver = tc.optimize(
       objective=J,
       variables=[x],
       constraints=[tc.sum(x) == 1, x >= 0],
       parameters=[AA, bA2],
       outputs={"J": J, "x": x},
       options=tc.OptimizeOptions(regularization="fixed", verbose_level=1),
       backend="c",
       classname="tmp_mind2cvx",
       folder=tempfile.mkdtemp(prefix="pytenscalc_dist2convex_"),
   )

**Options.** With ``regularization="fixed"``, the small :term:`multiples of the identity` that the
solver adds to its equations keep their initial values instead of being adjusted at each step; the
original example does it. With ``verbose_level=1``, the solver does not print a summary of each of
the 1000 solves.

**Run it.** The script is ``examples/dist2convex.py``:

.. code-block:: sh

   uv run python examples/dist2convex.py

**Results.** The solver, generated in C, is called 1000 times from the same starting point to time
it. The script prints the mean, minimum and maximum :term:`Newton steps <Newton step>` and the
median, minimum and maximum solve times, then the cost, the distance, the sum of :math:`x` and its
smallest entry. It checks the cost against SciPy's ``minimize`` (SLSQP).

**Notes.** This is a port of TensCalc's ``examples/dist2convex.m``, which also expands the norm by
default. The data come from numpy's normal generator, so they differ from MATLAB's.

Timings
-------

The table gives the time of one solve, in ms, and that of one :term:`Newton step` of the backend
``"c"``. The last two columns are TensCalc's generated C and MATLAB code. All were
measured in December 2026 on a MacBook Pro with an Intel Core i7-8850H.

.. list-table::
   :header-rows: 1
   :widths: 7 2 2 3 2 3 2 3

   * - Problem and size
     - Newton steps
     - ``"c"``
     - ``"c"``, per Newton step
     - ``"c-blocks"``
     - ``"python-sparse"``
     - TensCalc C
     - TensCalc MATLAB
   * - :ref:`example-sls`: 400 by 32, with bounds
     - 11
     - 0.48
     - 0.043
     - 0.47
     - 19.4
     - 0.62
     - 13.3
   * - :ref:`example-smoothing`: L2, 200 measurements
     - 1
     - 0.023
     - 0.023
     - 0.025
     - 1.11
     - 0.05
     - 0.63
   * - :ref:`example-smoothing`: L1-L2, 200 measurements
     - 12
     - 1.07
     - 0.089
     - 1.14
     - 69.4
     - 2.33
     - 101
   * - :ref:`example-smoothing`: L1-L2, 1000 measurements
     - 14
     - 4.3
     - 0.31
     - 4.9
     - 158
     - 16.2
     - 421
   * - :ref:`example-mls`: 100 by 30, 20 right-hand sides
     - 1
     - 0.20
     - 0.20
     - 0.30
     - 2.11
     - —
     - —
   * - :ref:`example-mls`: the same, with bounds
     - 11
     - 2.56
     - 0.23
     - 2.62
     - 43.7
     - —
     - —
   * - :ref:`example-square-root-lasso`: 1000 by 15
     - 10
     - 0.44
     - 0.044
     - 0.45
     - 40.0
     - —
     - —
   * - :ref:`example-convex-hull`: 100 points in 9 dimensions
     - 17
     - 2.36
     - 0.14
     - 1.89
     - 28.9
     - —
     - —

The other rows were timed with the options of the scripts, and not on TensCalc. The rows of
:ref:`example-sls` and :ref:`example-smoothing` are the benchmarks ``sls_box_400_32``,
``l2_200``, ``l1l2_200`` and ``l1l2_1000`` of the repository's ``benchmarks/README.md``: medians of
repeated solves, with both C solvers compiled with ``-O1`` and with TensCalc's rule for the
regularization (``regularization="curvature"``), to compare the same method; the L1-L2 ones also with
the affine step, which the script turns off. The large dense
problem of :ref:`example-slseq`, 10000 by 800, was timed per Newton step only: 121 to 127 ms on
``"python-sparse"`` and 150 to 185 ms on ``"python-scipy"``, against about 100 ms for TensCalc's MATLAB
code (:doc:`/changes`).
