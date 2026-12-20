Examples
========

The folder ``examples`` of the repository holds complete scripts that build a solver, solve
instances of a problem and check the solutions against independent ones (numpy, SciPy, closed
forms). They come in three groups:

- TensCalc's examples, ported to Python: least squares, estimation, games, model predictive
  control (MPC) and moving-horizon estimation (MHE), with an example of disturbance attenuation
  from another paper and the tutorials of TensCalc's code generator;
- `The examples of the TensCalc paper`_, with the paper's data and its studies of speed and code
  size;
- `Semidefinite constraints`_: problems with matrix inequalities.

Each entry gives the problem in mathematics, the essential lines of the script, how to run it, and
its results. The scripts run from the repository's root folder, in its environment (``uv run``,
see :doc:`install`), and print what they check. The figures that some save (``--plot``) or display
(``--show``) need matplotlib, from the dependency group ``examples``: run those with
``uv run --group examples python ...``. Two modules are helpers of the scripts, not examples:
``examples/plotting.py`` saves and shows the figures. The MPC examples use the module
:mod:`pytenscalc.timeseries`, imported as ``ts`` (``from pytenscalc import timeseries as ts``), for
integrals and derivatives of time series (see :ref:`optimization-mpc`). The repository's tests run the ported examples at smaller
sizes (``tests/solvers/test_examples.py``, and ``tests/solvers/test_equilibrium.py`` and
``tests/solvers/test_minmax.py`` for the games). Timings were measured on a MacBook Pro with an
Intel Core i7-8850H, in December 2026; the backends (``--backend``, ``"c"``, ``"c-blocks"``,
``"python-sparse"``, ...) are described in :ref:`optimization-types-of-code`.

Least squares and estimation
----------------------------

Least squares, with and without bounds
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The script solves one least-squares problem in four ways: with numpy, with a solver, with a slack
variable and with bounds on the variable. It is a port of TensCalc's ``examples/sls.m``.

.. math::

   \min_{x} \frac{1}{N}\|A x - b\|^2,
   \qquad
   \min_{x,\,v} v \ \ \text{subject to}\ v \ge \frac{1}{N}\|A x - b\|^2,
   \qquad
   \min_{x} \frac{1}{N}\|A x - b\|^2 \ \ \text{subject to}\ 0 \le x \le 0.05

The matrix :math:`A` is 400 by 32 and :math:`b` has 400 entries, both random; :math:`x` has 32
entries and :math:`v` is a scalar slack variable. The bounds hold entry by entry.

.. code-block:: python
   :class: no-test

   A = tc.variable("A", N, n)
   b = tc.variable("b", N)
   x = tc.variable("x", n)
   J = tc.norm2(A @ x - b) / N

   Solver = tc.optimize(
       objective=J,
       variables=[x],
       constraints=[x >= 0, x <= 0.05],
       parameters=[A, b],
       outputs={"J": J, "x": x},
       options=tc.OptimizeOptions(verbose_level=3, c_max_operands_for_o1=0),
       backend="c",
       classname="tmp_minslsc2",
       folder=folder,
   )
   solver = Solver()
   solver.set(A=this_A, b=this_b, x=x0)
   result = solver.solve(mu0=1.0, max_iter=30)

Full script: ``examples/sls.py``.

.. code-block:: sh

   uv run python examples/sls.py [--plot [FOLDER]] [--show]

With ``--plot``, the script also saves the figure of TensCalc's example (the entries of the
unconstrained and the constrained solutions), and ``--show`` displays it.

The data are those of the MATLAB example: numpy's ``RandomState(5489)`` is MATLAB's
``mt19937ar`` stream with seed 0, read column by column. As in MATLAB, each solver is called twice
and uses the C backend, compiled with ``-O0`` (``c_max_operands_for_o1=0``). The script prints the status, the Newton steps and
the cost of each solve, and checks the unconstrained solution against
``numpy.linalg.lstsq``, the cost with the slack variable against the least-squares cost, and the
constrained solution against SciPy's ``lsq_linear`` (in place of MATLAB's ``quadprog``). The
constrained problem is the benchmark ``sls_box_400_32`` of the repository's
``benchmarks/README.md``: 16 Newton steps, 0.59 ms per solve on ``"c"`` against 0.62 ms for
TensCalc's C solver, and 15.8 ms on ``"python-sparse"`` against 13.3 ms for TensCalc's MATLAB code
(the benchmark compiles both C solvers with ``-O1``).

.. figure:: figures/sls_solutions.png
   :width: 80%
   :alt: Entries of the two solutions

   The entries of the unconstrained solution and of the solution with bounds: the bounds clip the
   entries that leave the box, and the others move as well.

Least squares with equality and inequality constraints
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The script solves a large least-squares problem without constraints, with linear equalities, with
bounds, and with both. It is a port of TensCalc's ``examples/slseq.m``.

.. math::

   \min_{x} \|A x - b\|^2
   \quad \text{subject to} \quad
   C x = d, \quad -0.02 \le x \le 0.02

The matrix :math:`A` is 10000 by 800 and :math:`C` is 40 by 800, so :math:`x` has 800 entries and
there are 40 equalities; :math:`A` and :math:`b` are divided by :math:`\|b\|`, and :math:`C` and
:math:`d` by :math:`\|d\|`. The four problems use no constraint, the equalities only, the bounds
only, and both.

.. code-block:: python
   :class: no-test

   x = tc.variable("x", n)
   J = tc.norm2(A @ x - b)
   eq = C @ x - d

   Solver = tc.optimize(
       objective=J,
       variables=[x],
       constraints=[eq == 0, x >= -0.02, x <= 0.02],
       parameters=[A, b, C, d],
       outputs={"J": J, "x": x},
       options=tc.OptimizeOptions(verbose_level=3),
       backend="python",
       classname="tmp_minslsceqin",
   )

Full script: ``examples/slseq.py``.

.. code-block:: sh

   uv run python examples/slseq.py [--plot [FOLDER]] [--show]

With ``--plot``, the script saves the figure of TensCalc's example: the solution with equalities
against the solution with bounds, and against the solution with both.

As in the MATLAB example, which uses ``class2optimizeCS``, the solvers use the dense Python
backend, and each is called twice; the data are those of the MATLAB example. The script prints the
status, the Newton steps and the solve time of each solve, with the cost, the range of :math:`x`
and :math:`\|Cx - d\|`. It checks the unconstrained solution against ``numpy.linalg.lstsq``, the
solution with equalities against the solution of its KKT system, the solution with bounds against
SciPy's ``lsq_linear``, and the solution with both against SciPy's ``minimize`` (trust-constr). On
this problem, ``"python-sparse"`` takes 121 to 127 ms per Newton step and ``"python-scipy"`` 150
to 185 ms, against about 100 ms for TensCalc's MATLAB code (:doc:`/changes`).

Least squares over a matrix
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The script solves a least-squares problem whose variable is a matrix, without and with bounds on
its entries. It is a port of TensCalc's ``examples/mls.m``.

.. math::

   \min_{X} \frac{1}{N}\|A X - B\|_F^2
   \quad \text{subject to} \quad
   0 \le X \le 0.05

The matrix :math:`A` is 100 by 30 and :math:`B` is 100 by 20, so :math:`X` is 30 by 20;
:math:`\|\cdot\|_F` is the Frobenius norm, and the bounds hold entry by entry.

.. code-block:: python
   :class: no-test

   X = tc.variable("X", n, k)
   J = tc.norm2(A @ X - B) / N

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

Full script: ``examples/mls.py``.

.. code-block:: sh

   uv run python examples/mls.py [--plot [FOLDER]] [--show]

With ``--plot``, the script saves the figure of TensCalc's example: the entries of the
unconstrained and the constrained solutions.

The solvers use the ``"python-sparse"`` backend (the dense ``"python"`` backend is about 50 times
slower on the constrained problem, says a comment in the script), and each is called twice, with
the data of the MATLAB example. The script prints the status, Newton steps, solve time and cost of
each solve, and the first column of both solutions. It checks the unconstrained solution against
``numpy.linalg.lstsq``, and the constrained one against SciPy's ``lsq_linear``, column by column,
since the problem separates by columns.

Smoothing of measurements with outliers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The script smooths 200 noisy position measurements, some of them outliers, with a quadratic
penalty and then with added L1 penalties. It is a port of TensCalc's
``examples/l1l2estimationCS.m``.

.. math::

   \min_{p} \|y - p\|^2 + w_2 \|a\|^2

   \min_{p,\,n_1,\,a_1} \|y - p - n_1\|^2 + w_2 \|a - a_1\|^2
       + w_{1n} \sum_i |n_{1,i}| + w_{1a} \sum_i |a_{1,i}|

Here :math:`y` holds the measurements taken at the times :math:`t_i`, :math:`p` the positions,
and :math:`a` the accelerations, with :math:`v_i = (p_{i+1} - p_i)/(t_{i+1} - t_i)` and
:math:`a_i = (v_{i+1} - v_i)/(t_{i+1} - t_i)`. In the second problem, :math:`n_1` and :math:`a_1`
are the parts of the noise and of the acceleration that pay an L1 cost, so outliers and jumps cost
less. The weights are :math:`w_2 = 10` and :math:`w_{1n} = w_{1a} = 1`. The absolute values are
written with slack variables: :math:`-\bar n_1 \le n_1 \le \bar n_1` and
:math:`-\bar a_1 \le a_1 \le \bar a_1`, with :math:`\sum_i \bar n_{1,i}` and
:math:`\sum_i \bar a_{1,i}` in the cost.

.. code-block:: python
   :class: no-test

   velocity = (position[1:] - position[:-1]) * dt1
   acceleration = (velocity[1:] - velocity[:-1]) * dt1[:-1]
   J = (
       tc.norm2(measurement - position - noise1)
       + weight2acceleration * tc.norm2(acceleration - acceleration1)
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
           skip_affine=True,
           adjust_add_eye_to_hessian=True,
           scale_cost=1,
           desired_duality_gap=1e-3,
           verbose_level=2,
       ),
       backend="c",
       classname="tmpC_minl1l2",
       folder=folder,
   )

Full script: ``examples/l1l2estimationCS.py``.

.. code-block:: sh

   uv run python examples/l1l2estimationCS.py [--plot [FOLDER]] [--show]

With ``--plot``, the script saves the figure of TensCalc's example: the true positions, the
measurements, the two estimates, the noises and the errors.

Both solvers are generated in C and, as in the MATLAB example, each is called 4 times to time it.
The uniform random numbers are MATLAB's, but not the normal ones, so the measurements and the
costs differ from MATLAB's. The script prints the Newton steps and the 4 solve times of each
problem, the optimal costs and the sizes of the noises and errors. It compares the L2 estimate
with the solution of its normal equations, and, for the L1-L2 estimate, prints the cost of the
Huber functions of the position left by minimizing over the L1 variables, which equals the
optimal cost at the optimum; the tests check that cost against SciPy's ``minimize`` on a smaller
problem. The two problems are the benchmarks ``l2_200`` and ``l1l2_200`` of
``benchmarks/README.md``: 1 Newton step and 0.017 ms on ``"c"`` against 0.05 ms for TensCalc's C
solver, and 28 Newton steps and 1.57 ms against 2.33 ms. The benchmark ``l1l2_1000``, the same
problem with 1000 measurements, takes 8.7 ms on ``"c"`` and 6.8 ms on ``"c-blocks"``, against
16.2 ms for TensCalc's C solver.

.. figure:: figures/l1l2estimationCS_estimates.png
   :width: 100%
   :alt: L2 and L1-L2 estimates with outliers

   The L2 estimate (top three panels) and the L1-L2 estimate (bottom three): the measurements with
   outliers, the estimates against the true position, the estimated noises and the errors. The L1
   penalty puts the outliers in the noise, so the L1-L2 estimate does not follow them, where the
   L2 estimate does (around t = 30, 45 and 125).

Square-root lasso regression
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The script fits a sparse linear model by L1-regularized regression with the unsquared residual
norm (the square-root lasso). It is a port of TensCalc's ``examples/robustRegressL1.m``.

.. math::

   \min_{\theta_0,\,\theta} \|y - \theta_0 \mathbf{1} - H \theta\|_2 + \lambda \|\theta\|_1

The vector :math:`y` holds :math:`m = 1000` measurements and :math:`H` the :math:`n = 15`
independent variables of each; :math:`\theta_0` is the offset, :math:`\theta` the coefficients
and :math:`\lambda = 10`. The L1 norm is written as :math:`\sum_i \bar\theta_i`, with slack
variables :math:`\bar\theta \ge \theta` and :math:`\bar\theta \ge -\theta`.

.. code-block:: python
   :class: no-test

   v2 = tc.norm2(y - theta0 * tc.ones(m) - H @ theta)
   J = tc.sqrt(v2) + lambda_ * tc.sum(abs_theta)

   Solver = tc.optimize(
       objective=J,
       variables=[theta0, theta, abs_theta],
       constraints=[abs_theta > theta, abs_theta > -theta],
       parameters=[lambda_, y, H],
       outputs={"theta": theta, "theta0": theta0, "J": J},
       options=tc.OptimizeOptions(scale_cost=1, verbose_level=2),
       backend="c",
       classname="tmp_lasso",
       folder=tempfile.mkdtemp(prefix="pytenscalc_robustRegressL1_"),
   )

Full script: ``examples/robustRegressL1.py``.

.. code-block:: sh

   uv run python examples/robustRegressL1.py

The script has no options.

The solver is generated once, in C, and used on three sets of synthetic data with a sparse
:math:`\theta`. MATLAB's ``randn`` cannot be reproduced in numpy, so the data and the results
differ from MATLAB's. For each set, the script prints the cost and the estimated
:math:`\theta_0` and :math:`\theta` next to the true ones, and checks the cost and :math:`\theta`
against SciPy's ``minimize`` (SLSQP) on the same problem.

Distance to a convex hull
~~~~~~~~~~~~~~~~~~~~~~~~~

The script finds the distance from a point to the convex hull of 100 others, as a quadratic
program on the probability simplex. It is a port of TensCalc's ``examples/dist2convex.m``.

.. math::

   \min_{x} x^\top (A^\top A) x - (2 A^\top b)^\top x
   \quad \text{subject to} \quad
   \sum_i x_i = 1, \quad x \ge 0

The columns of the 9 by 100 matrix :math:`A` are the points, :math:`b` is the point whose distance
is sought, and :math:`x` holds the weights of the convex combination :math:`Ax`. The cost is
:math:`\|Ax - b\|^2 - \|b\|^2`, with the norm expanded, as the MATLAB example does by default; the
products :math:`A^\top A` and :math:`2 A^\top b` are parameters.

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
       options=tc.OptimizeOptions(
           add_eye_to_hessian=True, adjust_add_eye_to_hessian=False, verbose_level=1
       ),
       backend="c",
       classname="tmp_mind2cvx",
       folder=tempfile.mkdtemp(prefix="pytenscalc_dist2convex_"),
   )

Full script: ``examples/dist2convex.py``.

.. code-block:: sh

   uv run python examples/dist2convex.py

The script has no options.

The solver, generated in C with the options of the MATLAB example, is called 1000 times from the
same starting point to time it. The script prints the mean, minimum and maximum Newton steps and
the median, minimum and maximum solve times, then the cost, the distance
:math:`\sqrt{J + \|b\|^2}`, the sum and the smallest entry of :math:`x`. It checks the cost against
SciPy's ``minimize`` (SLSQP). The data come from numpy's normal generator, so they differ from
MATLAB's.

Games
-----

Saddle points of zero-sum games
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The script computes the saddle points of three zero-sum games with the equilibrium solver. It is a
port of TensCalc's ``examples/TCgames.m``.

.. math::

   \min_{u} \max_{d} u^\top A_1 d
   \quad \text{subject to} \quad
   \sum_i u_i = 1, \ u \ge 0, \quad \sum_j d_j = 1, \ d \ge 0

   \min_{u} \max_{d} \|u + d - 2\|^2 - 10 \|d\|^2
   \quad \text{subject to} \quad
   -1 \le u \le 1, \quad -1 \le d \le 1

In the matrix game, :math:`u` (50 entries) and :math:`d` (20 entries) are the players' mixed
policies and :math:`A_1` is a random 50 by 20 matrix. The quadratic game has 200 variables per
player, and the subtraction of 2 holds entry by entry. The third game is the quadratic one with a
latent variable :math:`x = u + d` in the cost :math:`\|x - 2\|^2 - 10\|d\|^2`. Each game is solved
as a Nash equilibrium in which player 1 minimizes the cost and player 2 minimizes its negative:

.. code-block:: python
   :class: no-test

   J1 = u @ A1 @ d

   MatrixSaddle = tc.equilibrium(
       objective1=J1,
       objective2=-J1,
       variables1=[u],
       variables2=[d],
       constraints1=[tc.sum(u) == 1, u >= 0],
       constraints2=[tc.sum(d) == 1, d >= 0],
       parameters=[A1],
       outputs={"u": u, "d": d, "J1": J1},
       options=tc.EquilibriumOptions(verbose_level=2),
       backend="c",
       classname="tmp_matrixsaddle",
       folder=folder,
   )

The game with the latent variable adds ``latent_variables=[x]`` and
``latent_constraints=[x == u + d]``. Full script: ``examples/TCgames.py``.

.. code-block:: sh

   uv run python examples/TCgames.py

The script has no options.

The random matrix is the one of the MATLAB example. For each game, the script prints the value,
the status, the Newton steps and the solve time. For the matrix game, it prints the value computed
by SciPy's ``linprog`` with :math:`\max_j (A_1^\top u)_j` and :math:`\min_i (A_1 d)_i` at the
solution, which bracket the value. For the quadratic games, it prints the distance to the closed
form :math:`u = 1`, :math:`d = -1/9`, of value :math:`200 \cdot 10/9`, and, with the latent
variable, :math:`\max |x - u - d|`. The solver tests check these games, at smaller sizes, against
the same references.

Small min-max problems
~~~~~~~~~~~~~~~~~~~~~~

The script solves one of eight small min-max problems on scalar variables with the min-max
solver. It is a port of TensCalc's ``examples/minmaxTest.m``. The default case, 5.5 as in the
MATLAB example, is

.. math::

   \min_{u} \max_{d,\, x} x^2 - 2 (d + 2)^2
   \quad \text{subject to} \quad
   -2 < u < 2, \quad -1 < d < 1, \quad x = u + d

whose saddle point is :math:`u = 1`, :math:`d = -1`, with value :math:`-2`. The other cases differ
in the objective and the constraints, from no constraint and a diagonal Hessian (case 1) to bounds
on both players; in cases 2.5, 3.5 and 5.5, the maximizer also has the variable :math:`x`, tied to
:math:`u + d` by an equality constraint.

.. code-block:: python
   :class: no-test

   Minmax = tc.minmax(
       objective,
       min_variables,
       max_variables,
       min_constraints,
       max_constraints,
       parameters=[a],
       outputs=outputs,
       options=tc.MinmaxOptions(
           scale_cost=0,
           add_eye_to_hessian=True,
           adjust_add_eye_to_hessian=True,
           scale_inequalities=False,
           verbose_level=3,
       ),
       backend="python",
       classname="tmp_minmax",
   )
   solver = Minmax()
   solver.set(a=3.0, u=0.1, d=0.1)
   result = solver.solve(mu0=1.0, max_iter=30, add_eye_to_hessian=(1e-9, 1e-9, 1e-9))

Besides :math:`u`, :math:`d` and the cost, the outputs include the solver's internal Newton matrix
(``Hess_``), its maximizer's block (``HessD_``) and the multiples of the identity added to the
Hessians, as in the MATLAB example. Full script: ``examples/minmaxTest.py``.

.. code-block:: sh

   uv run python examples/minmaxTest.py [case]

The argument ``case`` is one of ``1``, ``2``, ``2.5``, ``3``, ``3.5``, ``4``, ``5`` and ``5.5``
(the default).

The script uses the dense Python backend (TensCalc's ``class2minmaxCS`` generates MATLAB code). It
prints the status and Newton steps, the values of :math:`u`, :math:`d`, the added multiples of the
identity and the cost, the Newton matrix, its maximizer's block and the eigenvalues of the Newton
matrix. In case 5.5, it checks the saddle point and its value. In that case, TensCalc's MATLAB
backend reads the inertia from the diagonal of MATLAB's ``ldl``, ignoring its 2 by 2 blocks: it
raises the regularization to about 10 and ends at the iteration limit, where pyTensCalc stops with
success at iteration 9 (:doc:`/changes`).

Model predictive control and estimation
---------------------------------------

The MPC and MPC-MHE scripts in this section run closed loops: at each sampling time, a solver
generated once computes the control (and, for MPC-MHE, the state estimate) from new data,
warm-started from the shifted solution of the previous step, and the applied control drives the
continuous-time model for one sampling time (``scipy.integrate.solve_ivp`` with ``RK23``, MATLAB's
``ode23``). The costs are integrals over the horizon computed by the trapezoidal rule. Each MPC and
MPC-MHE script prints a summary of the closed loop: the cost and Newton steps of the first solve,
the range of Newton steps of the later ones, the median and maximum solve times, and quantities of
the trajectory. With ``--plot``, they save the figures of TensCalc's examples (the last solution,
the closed loop, the solver's statistics), and ``--show`` displays them. Each takes as an optional
argument the ``.mat`` file that a MATLAB script in ``benchmarks/`` writes from TensCalc's run (it
needs MATLAB with TensCalc), and then compares its results with TensCalc's; without it, the script
runs alone.

The timings below are from ``benchmarks/README.md``: the first solve of each example, at its
horizon and from its starting point. TensCalc's solvers were not timed on these benchmarks (the
closed loop of the MPC-MHE of a DC motor is compared with TensCalc's below).

MPC of a DC motor
~~~~~~~~~~~~~~~~~

The script controls a DC motor so that its angle tracks a square wave, by model predictive control
with bounds on the states and the input. It is a port of TensCalc's
``examples/mpcmhe/mpc_dcmotor.m``.

.. math::

   \min_{u,\,x} \int_0^{(T-1)T_s} (x_1 - r)^2 \, dt + \lambda_u \int u^2 \, dt

   \text{subject to} \quad
   x_{i+1} = x_i + T_s \begin{bmatrix} x_{2,i} \\ p\, x_{2,i} + k\, u_i \end{bmatrix},
   \quad x_1 = x_\text{init},
   \quad x_\text{min} \le x_i \le x_\text{max}\ (i \ge 2),
   \quad u_\text{min} \le u_i \le u_\text{max}

The state :math:`x = (x_1, x_2)` holds the shaft's angle and angular velocity at the :math:`T = 30`
samples of the horizon, :math:`u` the input voltages at the first :math:`T - 1`, and :math:`r` the
reference angle :math:`-0.35\,\mathrm{sign}(\sin(0.5 t))`. The motor has the pole :math:`p = -2`
and the gain :math:`k = 1`; the dynamics are discretized by forward Euler with
:math:`T_s = 0.1`, and :math:`\lambda_u = 1/50`. The problem is linear-quadratic, and its Newton
matrix is block banded, the structure of MPC problems.

.. code-block:: python
   :class: no-test

   dynamics = [
       x[:, 1:] == x[:, :-1] + Ts * tc.vstack([x[1, :-1], p * x[1, :-1] + k * u[0, :]]),
       x[:, 0] == xinit,
   ]
   constraints = [
       x[:, 1:] >= tc.repmat(min_x, [1, T - 1]),
       x[:, 1:] <= tc.repmat(max_x, [1, T - 1]),
       u >= tc.repmat(min_u, [1, T - 1]),
       u <= tc.repmat(max_u, [1, T - 1]),
   ]
   J = ts.integral((x[0, :] - ref) ** 2, Ts) + lambda_u * ts.integral(tc.sum(u**2, axis=0), Ts)

   tc.optimize(
       objective=J,
       variables=[u, x],
       constraints=dynamics + constraints,
       parameters=[Ts, p, k, xinit, ref, min_x, max_x, min_u, max_u, lambda_u],
       outputs={"J": J, "u": u, "x": x, "xWarm": x_warm, "uWarm": u_warm, ...},
       options=tc.OptimizeOptions(
           add_eye_to_hessian=True,
           adjust_add_eye_to_hessian=True,
           scale_inequalities=True,
           verbose_level=verbose_level,
       ),
       backend="c",
       classname=classname,
       folder=folder,
   )

The outputs ``xWarm`` and ``uWarm`` are the solution shifted by one sample and moved away from the
bounds: the starting point of the next solve, computed by the generated code. Full script:
``examples/mpc_dcmotor.py``.

.. code-block:: sh

   uv run python examples/mpc_dcmotor.py [mpc_dcmotor_tenscalc.mat] [--plot [FOLDER]] [--show]

The file ``mpc_dcmotor_tenscalc.mat`` is written by ``benchmarks/mpc_dcmotor_tenscalc.m``.

The closed loop runs 150 steps, as the MATLAB example, and stops with an error if a solve fails.
The cold start uses MATLAB's random numbers. Besides the summary, the script prints the cost at
the last step and the range of the angle; with TensCalc's results, it compares the first solve's
cost, Newton steps and solution, and along the loop the costs, the first controls, the states and
the Newton steps. The tests check the first solve, at horizon 8, against SciPy's SLSQP on the
controls alone. As the benchmark ``mpc_dcmotor_30``, the first solve takes 14 Newton steps and
0.16 ms on ``"c"`` (0.15 ms on ``"c-blocks"``, 20.0 ms on ``"python-sparse"``).

.. figure:: figures/mpc_dcmotor_closed_loop.png
   :width: 80%
   :alt: Closed loop of the MPC of the DC motor

   The closed loop of the MPC of the DC motor: the angle follows the square wave of the reference,
   while the velocity and the voltage stay within their bounds.

MPC of a quadcopter
~~~~~~~~~~~~~~~~~~~

The script takes a quadcopter to a desired position by model predictive control, with bounds on
the thrust and a minimum altitude. It is a port of TensCalc's
``examples/mpcmhe/mpc_quadcopter.m``.

.. math::

   \min_{p,\,u,\,s} \int \|p - p_d\|^2 \, dt + \lambda_v \int \|v - v_d\|^2 \, dt
       + \lambda_\text{thrust} \int \|u\| \, dt

   \text{subject to} \quad
   a_i = -b_\text{drag}\, v_i + g + u_i,
   \quad p_1 = p_\text{init}, \quad v_1 = v_\text{init},
   \quad \|u_i\| \ge m_\text{min},
   \quad m_\text{max} - \|u_i\| = s_i, \quad s_i > 0,
   \quad p_{3,i} < -h_\text{min}

The positions :math:`p_i \in \mathbb{R}^3`, in North-East-Down coordinates (:math:`p_3 < 0` is
above the ground), and the thrusts :math:`u_i` in the inertial frame are the variables at the
:math:`T = 100` samples of the horizon (:math:`T_s = 0.02`). The velocities :math:`v_i` and the
accelerations :math:`a_i` are the derivatives of the piecewise-quadratic interpolation of
:math:`p` (TensCalc's ``tsDerivative`` and ``tsDerivative2``). The thrust's magnitude
:math:`\|u_i\|` lies between :math:`m_\text{min} = 5` and :math:`m_\text{max} = 20`, the upper
bound through the slack variable :math:`s`; :math:`g = (0, 0, 9.8)`, :math:`b_\text{drag} = 0.1`,
:math:`h_\text{min} = -0.1`, :math:`p_d = (0, 5, -2.5)`, :math:`v_d = 0` and
:math:`\lambda_v = \lambda_\text{thrust} = 0.05`. The magnitude :math:`\|u_i\|` makes the problem
nonlinear.

.. code-block:: python
   :class: no-test

   v = ts.derivative(p, Ts)  # velocity, shape: (3, T)
   a = ts.derivative2(p, Ts)  # acceleration, shape: (3, T)
   dynamics = [a == -b_drag * v + g + u, p[:, 0] == pinit, v[:, 0] == vinit]
   m_thrust = tc.sqrt(tc.sum(u**2, axis=0))  # |u|, shape: (T,)
   constraints = [
       m_thrust >= min_thrust,
       max_thrust - m_thrust == positive2,
       positive2 > 0,
       p[2, :] < -min_altitude,
   ]
   J = Jp2 + lambda_v * Jv2 + lambda_thrust * ts.integral(m_thrust, Ts)

   tc.optimize(
       objective=J,
       variables=[p, u, positive2],
       constraints=dynamics + constraints,
       parameters=[Ts, pinit, vinit, pdesired, vdesired, b_drag, min_thrust, max_thrust,
                   min_altitude, lambda_v, lambda_thrust],
       outputs={"J": J, "u": u, "m_thrust": m_thrust, "p": p, ...},
       options=tc.OptimizeOptions(
           add_eye_to_hessian=True,
           adjust_add_eye_to_hessian=True,
           scale_inequalities=True,
           verbose_level=verbose_level,
       ),
       backend="c",
       classname=classname,
       folder=folder,
   )

Full script: ``examples/mpc_quadcopter.py``.

.. code-block:: sh

   uv run python examples/mpc_quadcopter.py [mpc_quadcopter_tenscalc.mat] [--plot [FOLDER]] \
       [--show]

The file ``mpc_quadcopter_tenscalc.mat`` is written by ``benchmarks/mpc_quadcopter_tenscalc.m``.

The closed loop runs 150 steps, as the MATLAB example. Each solve starts from a cubic through the
initial position, its continuation at the initial velocity and a point a tenth of the way to the
desired position, with the thrusts that the dynamics need along it. A failed solve is reported
and the loop goes on; the summary gives the number of failures, the cost at the last step and the
final position. The tests check the first solve, at horizon 12, against SciPy's SLSQP on the
positions alone. As the benchmark ``mpc_quadcopter_100``, the first solve takes 29 Newton steps
and 2.40 ms on ``"c"`` (2.29 ms on ``"c-blocks"``, 168 ms on ``"python-sparse"``).

.. figure:: figures/mpc_quadcopter_closed_loop.png
   :width: 100%
   :alt: Closed loop of the MPC of the quadcopter

   The closed loop of the MPC of the quadcopter, from rest to the desired position: the trajectory,
   the thrusts, the positions, the velocities and the third column of the rotation matrix,
   against time.

MPC of a unicycle pursuing a target
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The script steers a unicycle with constant speed toward a target that moves at a known constant
velocity, by model predictive control. It is a port of TensCalc's
``examples/mpcmhe/mpc_unicycle.m``.

.. math::

   \min_{u,\,x} \int \big\|(x_1, x_2) - (x_4, x_5)\big\|^2 \, dt

   \text{subject to} \quad
   x_{i+1} = x_i + T_s \begin{bmatrix}
       v\, (\cos x_{3,i} + \cos x_{3,i+1})/2 \\
       v\, (\sin x_{3,i} + \sin x_{3,i+1})/2 \\
       u_i \\ d
   \end{bmatrix},
   \quad x_1 = x_\text{init},
   \quad -u_\text{max} \le u_i \le u_\text{max}

The state holds the pursuer's position :math:`(x_1, x_2)` and heading :math:`x_3`, and the
target's position :math:`(x_4, x_5)`, at the :math:`T = 200` samples of the horizon; :math:`u` is
the pursuer's turning rate, :math:`v = 2` its speed, :math:`u_\text{max} = 2`, and :math:`d = (1,
0)` the target's velocity. The dynamics are discretized by the trapezoidal rule with
:math:`T_s = 0.01`. The cosine and sine make the problem nonlinear.

.. code-block:: python
   :class: no-test

   dynamics = [
       x[:, 1:]
       == x[:, :-1]
       + Ts
       * tc.vstack(
           [
               v * (tc.cos(x[2, :-1]) + tc.cos(x[2, 1:])) / 2,
               v * (tc.sin(x[2, :-1]) + tc.sin(x[2, 1:])) / 2,
               u,
               tc.repmat(d, [1, T - 1]),
           ]
       ),
       x[:, 0] == xinit,
   ]
   J = ts.integral(tc.sum((x[0:2, :] - x[3:5, :]) ** 2, axis=0), Ts)

   tc.optimize(
       objective=J,
       variables=[u, x],
       constraints=dynamics + [u >= -max_u, u <= max_u],
       parameters=[Ts, v, d, xinit, max_u],
       outputs={"J": J, "u": u, "x": x, "xWarm": x_warm, "uWarm": u_warm},
       options=tc.OptimizeOptions(
           add_eye_to_hessian=True,
           adjust_add_eye_to_hessian=True,
           scale_inequalities=True,
           use_inertia=True,
           verbose_level=verbose_level,
       ),
       backend="c",
       classname=classname,
       folder=folder,
   )

Full script: ``examples/mpc_unicycle.py``.

.. code-block:: sh

   uv run python examples/mpc_unicycle.py [mpc_unicycle_tenscalc.mat] [--plot [FOLDER]] [--show]

The file ``mpc_unicycle_tenscalc.mat`` is written by ``benchmarks/mpc_unicycle_tenscalc.m``.

The closed loop runs 100 steps (the MATLAB example runs 1000), from a cold start with MATLAB's
random numbers, and stops with an error if a solve fails. The summary ends with the cost at the
last step and the final distance to the target. As the benchmark ``mpc_unicycle_200``, the first
solve takes 26 Newton steps and 2.33 ms on ``"c"`` (2.37 ms on ``"c-blocks"``, 143 ms on
``"python-sparse"``).

.. figure:: figures/mpc_unicycle_closed_loop.png
   :width: 70%
   :alt: Paths of the unicycle and the target

   The paths of the unicycle (black) and of the target (blue) over the 100 steps that the script
   runs (the MATLAB example runs 1000).

MPC-MHE of a DC motor
~~~~~~~~~~~~~~~~~~~~~

The script controls the DC motor from noisy measurements of its angle alone: it estimates the
state over a past horizon (moving-horizon estimation, MHE) while it plans the control over a
future horizon (MPC), as one saddle-point problem. It is a port of TensCalc's
``examples/mpcmhe/mpcmhe_dcmotor.m``.

.. math::

   \min_{u_0, \dots, u_{T-1}} \ \max_{x_{-L},\, d_{-L}, \dots, d_{T-1}} \
   \int_0^T (x_1 - r)^2 \, dt + \lambda_u \int_0^T u^2 \, dt
   - \lambda_d \int_{-L}^T d^2 \, dt - \lambda_n \int_{-L}^0 n^2 \, dt

   \text{subject to} \quad
   |u_i| \le u_\text{max}, \quad |d_i| \le d_\text{max},
   \quad x_{i+1} = x_i + T_s \begin{bmatrix} x_{2,i} \\ p\, x_{2,i} + k\, (u_i + d_i) \end{bmatrix},
   \quad n_i = x_{1,i} - y_i

The controller chooses the future inputs :math:`u_0, \dots, u_{T-1}`; the adversary chooses the
initial state :math:`x_{-L}` and the input disturbances :math:`d`. The past inputs
:math:`u_{-L}, \dots, u_{-1}` and measurements :math:`y_{-L}, \dots, y_{-1}` are parameters, the
noise :math:`n_i` is defined over the past, and the states :math:`x_{-L+1}, \dots, x_T` follow from
the dynamics (forward Euler, :math:`T_s = 0.05`, :math:`p = -2`, :math:`k = 1`). The horizons are
:math:`T = 60` and :math:`L = 40`; :math:`u_\text{max} = 5`, :math:`d_\text{max} = 10`,
:math:`\lambda_u = 1/50`, :math:`\lambda_d = 50`, :math:`\lambda_n = 5`, and the reference is
:math:`r = \mathrm{sign}(\sin(0.5 t))`.

The game is zero-sum, so :func:`tc.minmax <pytenscalc.solvers.minmax.minmax>` solves it, with the
states among the maximizer's variables and the dynamics among its equality constraints; its Newton
matrix is symmetric and factored by LDL:

.. code-block:: python
   :class: no-test

   J = Jerr2 + lambda_u * Ju2 - lambda_d * Jd2 - lambda_n * Jn2

   tc.minmax(
       objective=J,
       min_variables=[u_future],
       max_variables=[x0, d, x1],  # x1: x(-L+1), ..., x(T)
       min_constraints=constraints1,  # |uFuture| <= max_u
       max_constraints=constraints2 + dynamics,  # |d| <= max_d
       parameters=[Ts, p, k, u_past, y_past, ref, max_u, max_d, lambda_u, lambda_d, lambda_n],
       outputs=outputs,
       options=tc.MinmaxOptions(
           scale_cost=0.0, scale_inequalities=False, verbose_level=verbose_level
       ),
       backend="c",
       classname=classname,
       folder=folder,
   )

The script runs this version with ``--minmax``. By default, it solves the game as the MATLAB
example (``cmex2equilibriumLatentCS``), with :func:`tc.equilibrium
<pytenscalc.solvers.equilibrium.equilibrium>`, the costs :math:`J` and :math:`-J`, and the states
as latent variables (``latent_variables=[x1]``, ``latent_constraints=dynamics``); that solver
warns that the game is zero-sum. Both formulations must reach the same saddle point, a check of
each other. Full script: ``examples/mpcmhe_dcmotor.py``.

.. code-block:: sh

   uv run python examples/mpcmhe_dcmotor.py [--minmax] [mpcmhe_dcmotor_tenscalc.mat] \
       [--plot [FOLDER]] [--show]

The file ``mpcmhe_dcmotor_tenscalc.mat`` is written by ``benchmarks/mpcmhe_dcmotor_tenscalc.m``;
with it, the closed loop uses TensCalc's disturbances and noises.

The closed loop runs 500 steps, as the MATLAB example: the first :math:`L` apply a zero control and
only collect measurements, and a solve that fails stops the script with an error. The applied
control plus a random disturbance drives the motor, and the measurement is the angle plus a random
noise. The summary ends with the cost at the last step, the range of the angle and the largest
error of the state estimate over the last half of the loop. The tests check the first solve, with
horizons 10 and 20, by each player's best response to the other's equilibrium values, with both
formulations. On this closed loop, the C solver takes the same Newton steps as TensCalc in all 460
solves (one per step after the first :math:`L` = 40), with a median of 0.155 ms per solve against TensCalc's 0.35 ms (:doc:`/changes`). As the
benchmark ``mpcmhe_dcmotor_60_40``, the first solve takes 9 Newton steps and 0.33 ms on ``"c"``
(0.42 ms on ``"c-blocks"``, 45.0 ms on ``"python-sparse"``).

.. figure:: figures/mpcmhe_dcmotor_closed_loop.png
   :width: 80%
   :alt: Closed loop of the MPC-MHE of the DC motor

   The closed loop of the MPC-MHE of the DC motor, with tc.minmax: the true angle, its noisy
   measurements and its estimate against the reference (top), the true and estimated velocity,
   and the voltage. During the first L = 40 steps (2 s), the controller only collects
   measurements.

MPC-MHE of a unicycle pursuing an evader
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The script steers a unicycle to catch an evader that controls its own velocity, from noisy
measurements of both positions, by combined MPC and MHE. It is a port of TensCalc's
``examples/mpcmhe/mpcmhe_unicycle.m``.

.. math::

   \min_{u_0, \dots, u_{T-1}} \ \max_{x_{-L},\, d_{-L}, \dots, d_{T-1}} \
   \int_0^T \big\|(x_1, x_2) - (x_4, x_5)\big\|^2 dt + \lambda_u \int_0^T u^2 \, dt
   - \lambda_d \int_{-L}^T \|d\|^2 dt - \lambda_n \int_{-L}^0 \|n\|^2 dt

   \text{subject to} \quad
   u_i^2 \le u_\text{max}^2, \quad \|d_i\|^2 \le d_\text{max}^2,
   \quad x_{i+1} = x_i + T_s \begin{bmatrix}
       v \cos x_{3,i} \\ v \sin x_{3,i} \\ u_i \\ d_i
   \end{bmatrix},
   \quad n_i = (x_{1,i}, x_{2,i}, x_{4,i}, x_{5,i}) - y_i

The state holds the pursuer's position :math:`(x_1, x_2)` and heading :math:`x_3`, and the
evader's position :math:`(x_4, x_5)`. The pursuer chooses its future turning rates :math:`u`; the
evader (the maximizer) chooses its velocities :math:`d` and the initial state :math:`x_{-L}`. The
past turning rates and the measurements :math:`y` of the four positions are parameters, and the
states :math:`x_{-L+1}, \dots, x_T` follow from the dynamics (forward Euler, :math:`T_s = 0.1`).
The horizons are :math:`T = 80` and :math:`L = 30`; :math:`v = 1`, :math:`u_\text{max} = 1.5`,
:math:`d_\text{max} = 0.5`, :math:`\lambda_u = 1`, :math:`\lambda_d = 1` and
:math:`\lambda_n = 1000`. The cosine and sine make the problem nonlinear.

.. code-block:: python
   :class: no-test

   heading = x[2, :-1]
   dynamics = [
       x[:, 1:] == x[:, :-1] + Ts * tc.vstack([v * tc.cos(heading), v * tc.sin(heading), u, d])
   ]
   constraints1 = [u_future**2 <= max_u**2]
   constraints2 = [tc.sum(d**2, axis=0) <= max_d**2]

   tc.minmax(
       objective=J,
       min_variables=[u_future],
       max_variables=[x0, d, x1],
       min_constraints=constraints1,
       max_constraints=constraints2 + dynamics,
       parameters=[Ts, v, u_past, y_past, max_u, max_d, lambda_u, lambda_d, lambda_n],
       outputs=outputs,
       options=tc.MinmaxOptions(
           grad_tolerance=1e-7,
           equal_tolerance=1e-8,
           desired_duality_gap=1e-5,
           scale_cost=0.0,
           mu_factor_conservative=0.99,
           verbose_level=verbose_level,
       ),
       backend="c",
       classname=classname,
       folder=folder,
   )

As for the DC motor, the script runs this version with ``--minmax``, and by default solves the
game with :func:`tc.equilibrium <pytenscalc.solvers.equilibrium.equilibrium>`, as the MATLAB
example, with the states as latent variables and the option ``use_ldl=True``. That option factors
the normal equations of the Newton system by LDL, instead of the Newton matrix by LU: with LU
pivots fixed from random values when the code is generated, the Newton directions are too
inaccurate to converge on this problem. TensCalc's example fails in the same way, and asks to
regenerate its solver with pivots chosen from a saved Newton matrix. Full script:
``examples/mpcmhe_unicycle.py``.

.. code-block:: sh

   uv run python examples/mpcmhe_unicycle.py [--minmax] [mpcmhe_unicycle_tenscalc.mat] \
       [--plot [FOLDER]] [--show]

The file ``mpcmhe_unicycle_tenscalc.mat`` is written by
``benchmarks/mpcmhe_unicycle_tenscalc.m``; with it, the closed loop uses TensCalc's first starting
point and noises.

The closed loop runs 400 steps (40 s), as the MATLAB example. During the first :math:`L` steps the
pursuer does not turn and the evader moves at :math:`(d_\text{max}, 0)`; then the evader moves with
the velocity that the maximizer chose for time 0. When a solve fails, the script applies the last
solution shifted by one sample and goes on. The summary gives the number of failed solves and the
pursuer-evader distance at the first solve and its minimum. With ``--minmax``, the disturbance
weighs :math:`\lambda_d = 50`, not 1: with :math:`\lambda_d = 1` the evader's problem over the 8 s
horizon is not concave in the disturbance (it is for :math:`\lambda_d` above about 26), and its
solutions are stationary points but not local saddles, which the equilibrium solver (with no
second-order condition) finds and the min-max solver rejects. The two versions therefore solve
different games, and their costs differ. On the closed loop, the min-max solver fails 0 to 20 of
the 370 solves (one per step after the first :math:`L` = 30), depending on rounding alone; from
cold starts it is more fragile than the equilibrium solver (:ref:`optimization-mpc`). The tests check the first solve, with
horizons 12 and 8, from two random starts, with both formulations. As the benchmark
``mpcmhe_unicycle_80_30``, the first solve takes 40 Newton steps and 29.2 ms on ``"c"``, and
5.83 ms on ``"c-blocks"`` (272 ms on ``"python-sparse"``).

.. figure:: figures/mpcmhe_unicycle_closed_loop.png
   :width: 70%
   :alt: Paths of the pursuer and the evader

   The closed loop of the MPC-MHE of the unicycle, with tc.minmax: the paths of the pursuer (black)
   and of the evader (blue), and, below, the turning rate u of the pursuer and the speed of the
   evader against time. The pursuer circles the evader, which, with the weight lambda_d = 50 on
   its disturbance, nearly stops.

Disturbance attenuation for linear systems
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The script reproduces the numerical examples of section VII of D. Mannini, J. P. Hespanha and
J. B. Rawlings, "Disturbance Attenuation for Linear Systems: Optimal Solutions and Nonlinear
Control", IEEE Transactions on Automatic Control, 2025 (DOI 10.1109/TAC.2025.3584708), with the
min-max solver. It is not a port of a TensCalc example.

.. math::

   \min_{v} \max_{w,\, x} \frac{1}{\alpha} V_N(x_0; v, w)
   \quad \text{subject to} \quad
   \|w\|^2 = \alpha, \quad
   x_{i+1} = A x_i + B u_i + w_i, \quad u_i = K x_i + v_i

   V_N(x_0; v, w) = \frac{1}{2} \sum_{i=0}^{N-1} \big(Q x_i^2 + R u_i^2\big)
       + \frac{1}{2} P_f x_N^2

The paper's two systems, (13) and (14), are scalar, :math:`K` is the H-infinity gain (fixed), :math:`v = (v_0, \dots,
v_{N-1})` is the controller's correction to :math:`K x`, chosen first, and
:math:`w = (w_0, \dots, w_{N-1})` the disturbance, chosen next, with :math:`\alpha = 1`. The states
:math:`x_1, \dots, x_N` are the maximizer's variables, and the dynamics its equality constraints,
which depend on :math:`v`. The equality :math:`\|w\|^2 = \alpha` replaces the bound
:math:`\|w\|^2 \le \alpha`, which is active at the solution (the paper's Proposition 8), and gives
the same solutions in about a third of the Newton steps.

.. code-block:: python
   :class: no-test

   previous = tc.concatenate([x0.reshape(1), x[:-1]], axis=0)  # x(0), ..., x(N-1)
   u = K * previous + v
   cost = (
       system.Q * (x0 * x0 + tc.norm2(x[:-1])) + system.R * tc.norm2(u) + system.Pf * x[-1] * x[-1]
   ) / 2
   dynamics = x == system.A * previous + system.B * u + w
   bound = tc.norm2(w) == alpha

   tc.minmax(
       cost / alpha,
       [v],
       [w, x],
       max_constraints=[dynamics, bound],
       parameters=[x0, alpha],
       outputs={"v": v, "w": w, "x": x, "cost": cost},
       options=tc.MinmaxOptions(verbose_level=0, check_inertia=True),
       backend=backend,
       classname=name,
   )

Full script: ``examples/disturbance_attenuation.py``.

.. code-block:: sh

   uv run python examples/disturbance_attenuation.py [alpha] [gap] [gain] [closed-loop] \
       [--steps STEPS] [--backend BACKEND] [--plot [FOLDER]] [--show]

The parts ``alpha``, ``gap``, ``gain`` and ``closed-loop`` select the computations (all by
default), ``--steps`` sets the length of the closed loops (2000 by default, 12000 in the paper),
``--backend`` the backend (``c`` by default), and ``--plot`` saves the paper's Figs. 3 to 6, 8 and
9. With the defaults, the script takes about 10 minutes.

The space of initial states has two regions. In one, the optimal :math:`v` is a nonlinear
function of :math:`x_0` and the min-max solution is a saddle point, which the solver finds: its
controls match the paper's Algorithm 1 to about :math:`10^{-6}`. Around 0, the optimal control is
:math:`u = K x_0` (:math:`v = 0`), but the solution is not a stationary point, so no solver of the
first-order conditions can find it. There the solver ends at a stationary point that is not a
local min-max (a minimum in :math:`v` and a maximum in :math:`w`), reported as ``WRONG_INERTIA``
by the inertia check (see :ref:`optimization-second-order`), or at a local saddle whose disturbance
is not the global maximum. The script tells them apart by computing the global maximum against the
solver's controls (a trust-region subproblem), tries several starts, and applies :math:`v = 0`
where none gives a min-max solution.

The script prints the control at :math:`x_0 = 4` as a function of :math:`\alpha` (Fig. 4), the
min-max gap (:math:`\min_v \max_w` minus :math:`\max_w \min_v`) and the cost of :math:`u = K x_0`
minus the optimal cost (Figs. 3 and 6), the gain :math:`u / x_0` for a horizon of 1500 (Fig. 5),
and the decrease of the time-averaged stage cost of the receding-horizon closed loops against
:math:`u = K x` (Figs. 8 and 9). The tests check both regions of system (13).

The computed region around 0 is :math:`|x_0| \le 4/\sqrt{5} = 1.789` for system (13), as the
paper's Fig. 3 shows (its text gives :math:`\sqrt{3}`), and :math:`|x_0| \le 0.8329` for system
(14). The paper's figures show twice the costs computed here (a min-max gap of about 1.15 at
:math:`x_0 = 0` in Fig. 3, 0.59 here), likely costs without the factor 1/2.

.. figure:: figures/disturbance_attenuation_fig5_gain.png
   :width: 70%
   :alt: Min-max control and gain against the initial state

   The paper's Fig. 5: the first control of the min-max solution (top) and its gain -u(0)/x0
   (bottom) against the initial state, for a horizon of 1500, with the linear gains K_inf and
   K_LQR. Near 0, the min-max control follows the linear gain K_inf; farther away, its gain
   decreases.

Tutorials of the code generator
-------------------------------

The scripts in ``examples/csparse/`` port TensCalc's tutorials of its code generator
(``examples/csparse/*.m``): they build a computation with ``CSparse``, declare functions that set
variables, get expressions and copy values, and compile it to C with ``compile_c`` (TensCalc's
``cmex2compute``), in a temporary folder. The data are drawn as MATLAB's ``rand`` after
``RandStream('mt19937ar', 'Seed', 0)``, so the numbers match TensCalc's runs.

- ``tutorialLQ.py``: with :math:`x = A x_0 + B u`, the cost :math:`J = \|x\|^2 + \|u\|^2` is
  quadratic in :math:`u`, so one Newton step from :math:`u = 0`, :math:`u^* = -H^{-1} g` with the
  Hessian :math:`H` factored by LDL, gives its minimum. The script prints the cost at :math:`u = 0`
  and at :math:`u^*`, and checks the cost, the Hessian, :math:`u^*` and the zero gradient against
  numpy.
- ``tutorialLQextended.py``: the same Newton step, computed with :math:`H` factored by LU and by
  LDL; it also prints the methods of the generated class, as TensCalc's ``help``, and checks both
  steps against numpy.
- ``tutorialFIM.py``: the Fisher information matrix of the parameters :math:`\theta` of a point
  that moves with constant velocity, :math:`q = \theta_{1:3} + \theta_{4:6}\, t`, seen by a camera,
  summed over 100,000 images taken at random times and positions. The script prints the matrix and
  the time taken, and checks the matrix against numpy.
- ``tutorialFIMextended.py``: the same sum over 100,000 images taken at one random time from
  random positions; it also prints the methods of the generated class.
- ``tutorialNN1.py``: trains a network with layers of 1, 30, 5, 10 and 1 neurons (ReLU activations,
  linear output) to learn :math:`y = \sin u` on :math:`[-2\pi, 2\pi]`, by stochastic gradient
  descent with batches of 5 samples. The gradient is accumulated and the parameters are updated by
  copies inside the generated code (``declare_copy``). The script prints the filtered mean costs
  during training and the network's output on a test set, and checks that output against a numpy
  evaluation of the network.

The tutorial for the neural network runs as

.. code-block:: sh

   uv run python examples/csparse/tutorialNN1.py [samples] [--plot [FOLDER]] [--show]

where ``samples`` is the number of training samples (1,000,000 by default, as in the tutorial),
and ``--plot`` saves the two figures of the tutorial; the others run with
``uv run python examples/csparse/<name>.py`` and take no options. A version of
``tutorialLQ`` is part of the code-generation tests, on the Python and the C backends.

.. _examples-paper:

The examples of the TensCalc paper
----------------------------------

The folder ``examples/tenscalc_paper`` holds the examples of Section 8 of the TensCalc paper (J. P.
Hespanha, "TensCalc: A toolbox to generate fast code to solve nonlinear constrained minimizations
and compute Nash equilibria", *Mathematical Programming Computation* 14:451-496, 2022), with the
data, starts and options of its MATLAB scripts, and the scripts of its studies. Each example takes
its size :math:`N` as the first argument, and runs as the paper's scripts do: it solves random
instances (``--repeats``, default 1000) and prints the median solve time, the mean number of Newton
steps and the failures, leaving out the first 3 solves:

.. code-block:: sh

   uv run python examples/tenscalc_paper/lasso.py 100 --backend c --repeats 1000

The results below are on the ``c`` backend, on a MacBook Pro with an Intel Core i7-8850H (the
paper's computer was different), up to 10,000 solves or 60 seconds per size, as in the paper. The
paper's times are those of its final figures (code compiled with ``-Ofast``; pyTensCalc compiles
with ``-O1``). Each example's Newton steps match the paper's within 0.2 at every size, once
TensCalc's iteration count is reduced by 1 (it counts the last test of the exit conditions as an
iteration). The tests (``tests/solvers/test_tenscalc_paper.py``) check each example at a small size
on every backend: the convex ones against SciPy, the nonconvex ones against SciPy started from the
solution (no better local point nearby), and the MPC-MHE by each player's best response.

Lasso
~~~~~

Linear regression with an :math:`\ell_1` bound on the coefficients, from :math:`N` training pairs
:math:`(x_i, y_i) \in \mathbb{R}^K \times \mathbb{R}`, with :math:`K = 20` (script
``lasso_ex.m``):

.. math::

   \min_{\beta,\, |\beta|} \; \sum_{i=1}^N (y_i - \beta^\top x_i)^2
   \quad \text{subject to} \quad -|\beta| \le \beta \le |\beta|, \quad
   \textstyle\sum_j |\beta|_j \le \lambda,

where :math:`|\beta|` is a vector of variables that bounds the absolute values, and
:math:`\lambda = 1`.

.. code-block:: python
   :class: no-test

   J = tc.norm2(y - X @ beta)
   constraints = [beta >= -abs_beta, beta <= abs_beta, tc.sum(abs_beta) <= lambda_]
   Solver = tc.optimize(objective=J, variables=[beta, abs_beta], constraints=constraints,
                        parameters=[X, y, lambda_], outputs={"J": J, "beta": beta}, ...)

Script: ``examples/tenscalc_paper/lasso.py``. Median solve: 39 microseconds at :math:`N = 10`,
131 at 158 and 440 at 1000 (paper: 35, 103 and 467), in 8.4 to 5.7 Newton steps.

Soft-margin SVM
~~~~~~~~~~~~~~~

A linear classifier from :math:`N` labelled points :math:`(x_i, y_i) \in \mathbb{R}^K \times \{-1,
1\}`, :math:`K = 20` (script ``smsvm_ex.m``):

.. math::

   \min_{\beta, b, \zeta} \; \frac{1}{N} \sum_{i=1}^N \zeta_i + \lambda \|\beta\|^2
   \quad \text{subject to} \quad y_i (\beta^\top x_i + b) \ge 1 - \zeta_i, \quad \zeta_i \ge 0,

with :math:`\lambda = 1`.

.. code-block:: python
   :class: no-test

   J = tc.sum(zeta) / N + lambda_ * tc.norm2(beta)
   constraints = [y * (X @ beta + b) >= 1 - zeta, zeta >= 0]

Script: ``examples/tenscalc_paper/svm.py``. Median solve: 32 microseconds at :math:`N = 10`, 813
at 158 and 8,561 at 1000 (paper: 21, 786 and 24,617), in 6.5 to 15.3 Newton steps.

Hougen-Watson model identification
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The five parameters of the Hougen-Watson model of a chemical reaction,
:math:`y = (\beta_1 b - \beta_5 c)/(1 + \beta_2 a + \beta_3 b + \beta_4 c)`, from :math:`N` noisy
measurements of its inputs :math:`(a, b, c)` and output, by maximum likelihood (script
``hw_model.m``). The noiseless inputs and outputs are variables, and the model an equality
constraint, so the problem is not convex:

.. math::

   \min_{\beta, abc, y} \; \sum_{i=1}^N (\tilde y_i - y_i)^2
     + \lambda \|\widetilde{abc}_i - abc_i\|^2
   \quad \text{subject to} \quad
   (1 + \beta_2 a_i + \beta_3 b_i + \beta_4 c_i)\, y_i = \beta_1 b_i - \beta_5 c_i, \quad
   \beta_{\min} \le \beta \le \beta_{\max}.

Script: ``examples/tenscalc_paper/hougen_watson.py``. Median solve: 36 microseconds at
:math:`N = 10`, 525 at 158 and 3,324 at 1000 (paper: 34, 636 and 4,714), in about 20 Newton steps.
Some random instances fail, as in the paper: 57 of 10,000 at :math:`N = 10` and 206 at 25 (paper:
56 and 184), none from :math:`N = 158`.

Distance-based localization
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The positions :math:`p(t) \in \mathbb{R}^3` of a moving point, :math:`t = 1, \dots, N`, from
noisy measurements :math:`\tilde d_i(t)` of its distances to 5 beacons :math:`b_i`, with a penalty
on the acceleration :math:`a(t)` (script ``d_local.m``); not convex:

.. math::

   \min_{p} \; \sum_{t=1}^N \sum_{i=1}^5 \big(\|p(t) - b_i\| - \tilde d_i(t)\big)^2
     + \lambda \sum_t \|a(t)\|^2
   \quad \text{subject to} \quad p_{\min} \le p(t) \le p_{\max}.

Script: ``examples/tenscalc_paper/localization.py``. Median solve: 31 microseconds at
:math:`N = 10`, 423 at 158 and 9,118 at 1000 (paper: 28, 614 and 12,199), in 5 to 6.9 Newton
steps.

MPC of an ARX model
~~~~~~~~~~~~~~~~~~~

Model predictive control of a system given by an ARX model of order 5, over a horizon of :math:`T =
N` steps (script ``mpc_T.m``):

.. math::

   \min_{u, y} \; \sum_{l=k}^{k+T-1} y(l+1)^2 + \lambda_u u(l)^2
   \quad \text{subject to} \quad |u(l)| \le u_{\max}, \quad
   y(l+1) = \sum_{i=0}^{4} \alpha_i y(l-i) + \beta_i u(l-i).

The future outputs are variables, tied to the inputs by the model as equality constraints, which
keeps the Newton matrix sparse.

Script: ``examples/tenscalc_paper/mpc_arx.py``. Median solve: 15 microseconds at :math:`N = 10`,
186 at 158 and 3,693 at 1000 (paper: 11, 235 and 4,374), in 5.2 to 6.0 Newton steps.

Min-max MPC-MHE of an ARX model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Model predictive control combined with moving-horizon estimation, as a zero-sum game: the future
inputs :math:`u` minimize, and the initial outputs and the disturbances :math:`d` maximize, over
horizons :math:`T = L = N` (script ``mpc_mhe_TL.m``):

.. math::

   \sum_{l=k}^{k+T-1} \big(y(l+1)^2 + \lambda_u u(l)^2\big)
   - \lambda_n \sum_{l=k-L+1}^{k} \big(y(l) - \tilde y(l)\big)^2
   - \lambda_d \sum_l d(l)^2

subject to :math:`|u| \le u_{\max}`, :math:`|d| \le d_{\max}`, :math:`|y(l) - \tilde y(l)| \le
n_{\max}`, with the ARX model (and the disturbance) as equalities on the other outputs. The game is
zero-sum, and the script ``mpcmhe_arx_minmax.py`` computes its
saddle point with :func:`tc.minmax <pytenscalc.solvers.minmax.minmax>`, with the outputs among the
maximizer's variables:

.. code-block:: python
   :class: no-test

   noise = y[:L] - tilde_y
   J = (tc.norm2(y[L:]) + lambda_u * tc.norm2(u_future)
        - lambda_n * tc.norm2(noise) - lambda_d * tc.norm2(d))
   Solver = tc.minmax(
       objective=J,
       min_variables=[u_future],
       max_variables=[d, y0, y1],
       min_constraints=[-umax <= u_future, u_future <= umax],
       max_constraints=[
           -dmax <= d, d <= dmax, -nmax <= noise, noise <= nmax,
           y1 == d + arx_constraint(y, u, alpha, beta, T + L - n, n),
       ],
       parameters=[...],
       options=tc.MinmaxOptions(...),
       backend="c",
   )

The paper's version, in the script ``mpcmhe_arx.py``, computes it with :func:`tc.equilibrium
<pytenscalc.solvers.equilibrium.equilibrium>`, for the costs :math:`J` and :math:`-J`, with the
outputs other than the first as latent variables:

.. code-block:: python
   :class: no-test

   noise = y[:L] - tilde_y
   J = (tc.norm2(y[L:]) + lambda_u * tc.norm2(u_future)
        - lambda_n * tc.norm2(noise) - lambda_d * tc.norm2(d))
   Solver = tc.equilibrium(
       objective1=J,
       objective2=-J,
       variables1=[u_future],
       variables2=[d, y0],
       constraints1=[-umax <= u_future, u_future <= umax],
       constraints2=[-dmax <= d, d <= dmax, -nmax <= noise, noise <= nmax],
       latent_variables=[y1],
       latent_constraints=[y1 == d + arx_constraint(y, u, alpha, beta, T + L - n, n)],
       parameters=[...],
       options=tc.EquilibriumOptions(skip_affine=False, ...),
       backend="c",
       typical_instance=typical_instance(N),
   )

As the paper's script, it factors the Newton matrix with LU, whose pivot order on ``"c"`` comes
from a typical instance (:ref:`the equilibrium solver <optimization-equilibrium>`); with an order
from random values, the solves fail from :math:`N = 158`. The equilibrium solver warns that
:func:`tc.minmax <pytenscalc.solvers.minmax.minmax>` would solve this zero-sum game faster; the
two versions reach the same saddle point. Per Newton step: 140, 607 and 2,041 microseconds at :math:`N = 158`, 398 and
1000 with the LU, against 87, 270 and 992 for the min-max version.

Scripts: ``examples/tenscalc_paper/mpcmhe_arx.py`` and ``mpcmhe_arx_minmax.py``. Median solve of
the equilibrium version: 40 microseconds at :math:`N = 10`, 808 at 158 and 10,640 at 1000 (paper:
25, 844 and 15,868), in 4.5 to 5.4 Newton steps, with no failures (the paper: 18, 28 and 42 at
:math:`N = 25`, 63 and 398).

Constrained LQR in two formulations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The linear-quadratic regulator with bounded inputs of Section 5.1 of the paper, "Promoting
sparsity" (scripts ``sparsity_full.m`` and ``sparsity_sparse.m``):

.. math::

   \min_{u} \; \sum_{k=1}^N x_k^2 + u_k^2
   \quad \text{subject to} \quad x_1 = 10, \quad x_{k+1} = x_k + u_k, \quad |u_k| \le 1.

The formulation ``"full"`` replaces the states by :math:`x_k = 10 + \sum_{j<k} u_j`: the only
variables are the inputs, and the Newton matrix is dense. The formulation ``"sparse"`` keeps the
states as variables, with the dynamics as equality constraints: the Newton matrix has :math:`5N`
rows instead of :math:`3N` (the states and the multipliers of the dynamics join the inputs and the
multipliers of the bounds), but :math:`O(N)` nonzero entries instead of :math:`O(N^2)`.

.. code-block:: sh

   uv run python examples/tenscalc_paper/lqr_sparsity.py 100 --formulation sparse --backend c

Script: ``examples/tenscalc_paper/lqr_sparsity.py``; the comparison is in `Sparse against dense
LQR`_ below.

Studies
~~~~~~~

The paper's studies have scripts of their own, which write their results (JSON files and plots) to
the folder given as their first argument. Some read the paper's measurements with ``--paper``
(optional: without it, only pyTensCalc's results are reported): these are the ``.mat`` files of the
paper's MATLAB scripts, which are not distributed with pyTensCalc or TensCalc.

Scaling with the size
^^^^^^^^^^^^^^^^^^^^^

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
seconds at :math:`N = 1000`; SVM: 5 against 3,991).

.. figure:: figures/scaling_mpcmhe_arx.png
   :width: 100%
   :alt: Scaling of the min-max MPC-MHE of an ARX model

   The output of scaling.py for the min-max MPC-MHE of the paper (equilibrium version), against the
   paper's measurements: build time, library size, data memory, nonzeros of the Newton matrix and
   of its factor, median solve time and mean Newton steps, against N. The exponents of the fits
   are in the legends.

.. figure:: figures/scaling_lasso.png
   :width: 100%
   :alt: Scaling of the lasso

   The same for the lasso, whose Newton matrix depends only on its 20 features: its nonzeros do not
   grow with N.

Sparse against dense LQR
^^^^^^^^^^^^^^^^^^^^^^^^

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
^^^^^^^^^^^^^^^^^^^^^^^^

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
the median of the others, also from a fresh instance, which computes everything: here, the work that later solves
could reuse is small. Only the very first solve of the process is slower, 56 microseconds for its
first step, when its code and data are not yet in the processor's caches.

Options of the code generation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The script ``codegen_options.py`` is the counterpart of the paper's studies of the compiler's
optimization flags, of ``maxInstructionsPerFunction`` and of ``minInstructions4loop``. They map to
the options ``c_flags`` (default ``None``: ``-O1`` on ``c``, ``-O0`` above 3 million operands), ``c_max_operands_per_function`` (default 300; it counts
the operands a C function reads, not its instructions) and ``c_min_instructions_for_loop`` (default
8; 0 writes no loops). It builds each example at :math:`N = 63` and 398 with each setting and
measures the build, the library and the solves:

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
  3.3 times slower per step (the MPC-MHE: 797 against 243 microseconds, with a 10.6 MB library).

Per solve, at :math:`N = 63` and 398 and the same flags (other than ``-O0``), pyTensCalc's solves
take 0.43 to 0.92 times the paper's on the SVM, Hougen-Watson, localization and MPC examples, 0.14
to 0.44 times on the MPC-MHE (measured when it was solved in a symmetric zero-sum form, since removed) and 0.52 to 1.09 times on the
lasso.

Ipopt through CasADi
^^^^^^^^^^^^^^^^^^^^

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

.. _examples-semidefinite:

Semidefinite constraints
------------------------

The folder ``examples/semidefinite`` has seven problems with matrix inequalities
(:func:`tc.matrix_ge <pytenscalc.symbolic.constraints.matrix_ge>`, ``tc.matrix_le``) or a
log-determinant, solved with :func:`tc.optimize <pytenscalc.solvers.optimize.optimize>`; how to
write such problems is in :ref:`optimization-semidefinite`. Each script takes the problem's size,
``--backend`` (default ``c``) and ``--seed`` of the random data, checks the solution against an
independent one, and prints the Newton steps, the solve time and the errors:

.. code-block:: sh

   uv run python examples/semidefinite/lyapunov.py 10 --backend c --seed 0

The symmetric matrix unknowns are built from their free entries (``tc.symmetric``), so the solver
has only those as unknowns. Against the alternative of full matrix variables
(with the penalty :math:`\|X - X^\top\|^2` in the cost where nothing else sets their
antisymmetric part, see :ref:`optimization-semidefinite`), the time per Newton step is 1.4 to 2.3
times smaller with the penalty (14.7 times on the max-cut relaxation) and 1.2 and 3.6 times smaller
on the ellipsoid and the nearest correlation matrix, with the same solutions. The results below are
on ``c`` at the default sizes, with the default stopping tolerances (a duality gap of ``1e-5``);
the times are medians of 20 solves, timed apart (each script prints the time of its one solve). The
tests
(``tests/solvers/test_semidefinite_examples.py``) run all seven at small sizes on ``python`` and
``c``.

Largest eigenvalue
~~~~~~~~~~~~~~~~~~

The example of :ref:`optimization-semidefinite`, at size :math:`n = 20` by default: the largest
eigenvalue of a symmetric matrix :math:`A`,

.. math::

   \min_t \; t \quad \text{subject to} \quad tI - A \succ 0.

.. code-block:: python
   :class: no-test

   Lambda1 = tc.variable("Lambda1_", n, n)  # the dual matrix of the constraint
   Solver = tc.optimize(objective=t, variables=[t],
                        constraints=[tc.matrix_ge(t * tc.eye(n, n), A)],
                        parameters=[A], outputs={"t": t, "Lambda": Lambda1}, ...)

Script: ``examples/semidefinite/largest_eigenvalue.py``. Checked against ``numpy.linalg.eigvalsh``,
and the dual matrix against :math:`vv^\top` for the unit eigenvector :math:`v`: 14 Newton steps,
0.52 ms, both errors :math:`2.5 \times 10^{-7}`.

Lyapunov certificate
~~~~~~~~~~~~~~~~~~~~

For a Hurwitz matrix :math:`A` (all its eigenvalues have negative real parts; size :math:`n`,
default 10), the matrix :math:`P` of smallest trace
with :math:`A^\top P + PA + I \preceq 0`, which is the solution of the Lyapunov equation
:math:`A^\top P + PA + I = 0`:

.. math::

   \min_{P = P^\top} \; \mathrm{trace}(P)
   \quad \text{subject to} \quad A^\top P + PA + I \prec 0.

.. code-block:: python
   :class: no-test

   p, P = tc.symmetric("P", n)
   Solver = tc.optimize(objective=tc.trace(P), variables=[p],
                        constraints=[tc.matrix_le(A.T @ P + P @ A + tc.eye(n, n), tc.zeros(n, n))],
                        parameters=[A], outputs={"P": P}, ...)

Script: ``examples/semidefinite/lyapunov.py``. Checked against
``scipy.linalg.solve_continuous_lyapunov``: 8 Newton steps, 1.5 ms, error :math:`5.6 \times
10^{-7}`.

H-infinity norm
~~~~~~~~~~~~~~~

The :math:`H_\infty` norm :math:`\gamma` of a stable system :math:`\dot x = Ax + Bw`, :math:`z =
Cx` (:math:`n` states, default 8; 2 inputs, 2 outputs), by the bounded-real lemma, which turns the
norm bound into the matrix inequality below: the smallest :math:`g = \gamma^2` for which some
symmetric :math:`P` gives

.. math::

   \min_{P = P^\top, g} \; g
   \quad \text{subject to} \quad
   \begin{bmatrix} A^\top P + PA + C^\top C & PB \\ B^\top P & -g I \end{bmatrix} \prec 0.

.. code-block:: python
   :class: no-test

   p, P = tc.symmetric("P", n)
   matrix = tc.vstack([tc.hstack([A.T @ P + P @ A + C.T @ C, P @ B]),
                       tc.hstack([B.T @ P, -g * tc.eye(m, m)])])
   constraints = [tc.matrix_le(matrix, tc.zeros(n + m, n + m))]

The start is strictly feasible: :math:`P` from a Lyapunov equation and :math:`g` above
:math:`\|PB\|^2`. Script: ``examples/semidefinite/hinf_norm.py``. Checked against the peak over
frequency of the largest singular value of :math:`C(j\omega I - A)^{-1}B` (a sweep refined with
SciPy): 40 Newton steps, 2.6 ms, relative error :math:`1.5 \times 10^{-8}`.

Stabilizing state feedback
~~~~~~~~~~~~~~~~~~~~~~~~~~

A gain :math:`K` that makes :math:`A + BK` stable, for an unstable :math:`A` (:math:`n` states,
default 6; 2 inputs), from a linear matrix inequality in a symmetric :math:`Q \succ 0` and
:math:`Y = KQ` (:math:`Q^{-1}` gives the Lyapunov function :math:`x^\top Q^{-1} x` of the closed
loop):

.. math::

   \min_{Q = Q^\top, Y, t} \; t + \rho \|Y\|^2
   \quad \text{subject to} \quad AQ + QA^\top + BY + Y^\top B^\top \preceq tI, \quad
   I \preceq Q \preceq 100\, I,

with :math:`\rho = 10^{-4}`; the bounds on :math:`Q` keep :math:`t` finite. A negative :math:`t`
proves that :math:`K = YQ^{-1}` stabilizes the system.

Script: ``examples/semidefinite/state_feedback.py``. Checked by the eigenvalues of :math:`A + BK`:
22 Newton steps, 0.58 ms, :math:`t = -5.7`, the largest real part of the eigenvalues 1.58 for
:math:`A` and -0.53 for :math:`A + BK`. With :math:`Q \preceq 10\, I`, the optimal :math:`t` is
positive and the gain does not stabilize: the bound limits the condition number of :math:`Q`.

Max-cut relaxation
~~~~~~~~~~~~~~~~~~

The semidefinite relaxation of max-cut (Goemans and Williamson), for a random weighted graph with
:math:`n` nodes (default 12), weights :math:`W` and Laplacian :math:`L = \mathrm{diag}(W\mathbf{1}) -
W`, which bounds the weight of the largest cut
from above:

.. math::

   \max_X \; \tfrac{1}{4}\,\mathrm{trace}(LX) \quad \text{subject to} \quad
   \mathrm{diag}(X) = 1, \quad X \succeq 0,

written as the minimization of :math:`-\mathrm{trace}(LX)/4` over a symmetric :math:`X` with a
constant unit diagonal (``tc.symmetric_from``), whose unknowns are the entries below the diagonal,
from :math:`X = I`.

.. code-block:: python
   :class: no-test

   x = tc.variable("x", n * (n - 1) // 2)  # the entries below the diagonal
   X = tc.symmetric_from(tc.ones(n), x)  # the matrix, with unit diagonal
   Lambda1 = tc.variable("Lambda1_", n, n)  # the dual matrix of the constraint
   Solver = tc.optimize(objective=-tc.trace(L @ X) / 4, variables=[x],
                        constraints=[tc.matrix_ge(X, tc.zeros(n, n))],
                        parameters=[L], outputs={"X": X, "Lambda": Lambda1}, ...)

Script: ``examples/semidefinite/max_cut.py``. Two checks: the dual matrix :math:`\Lambda` gives the
dual certificate :math:`y = \mathrm{diag}(\Lambda + L/4)`, whose value matches the bound within a
relative :math:`3.7 \times 10^{-7}`, with :math:`\Lambda \succeq 0`; and brute force over the
:math:`2^{n-1}` cuts finds a largest cut of 0.988 times the bound, above the 0.878 that Goemans and
Williamson guarantee. 12
Newton steps, 0.7 ms (the Newton matrix is dense in the 66 entries below the diagonal). The unit
diagonal as a constant, rather than 12 more unknowns and the constraint
:math:`\mathrm{diag}(X) = 1`, makes each Newton step 1.7 times faster on ``c`` (1.5 times on
``c-blocks``), with the same steps and solution.

Nearest correlation matrix
~~~~~~~~~~~~~~~~~~~~~~~~~~

The correlation matrix nearest to a symmetric matrix :math:`G` with a unit diagonal that is not
positive semidefinite (size :math:`n`, default 10):

.. math::

   \min_X \; \|X - G\|^2 \quad \text{subject to} \quad \mathrm{diag}(X) = 1, \quad X \succeq 0.

Script: ``examples/semidefinite/nearest_correlation.py``. :math:`X` has a constant unit diagonal
(``tc.symmetric_from(tc.ones(n), x)``), so its unknowns are the entries below the diagonal and
:math:`\mathrm{diag}(X) = 1` needs no constraint; each Newton step is 2.1 times faster than with
the diagonal as unknowns and the constraint (1.9 times on ``c-blocks``), with the same steps and
solution. Checked against Higham's alternating projections: 9 Newton steps, 0.2 ms, error
:math:`7 \times 10^{-5}`. The solution is singular (several zero eigenvalues), so the stopping tolerance of the
duality gap, ``1e-5``, leaves an error of that order; a smaller ``desired_duality_gap`` gives more
digits.

Minimum-volume ellipsoid
~~~~~~~~~~~~~~~~~~~~~~~~

The ellipsoid :math:`\{x : \|Ax + b\| \le 1\}` of least volume that contains :math:`m` points
:math:`x_k` in 3 dimensions (default :math:`m = 50`):

.. math::

   \min_{A = A^\top, b} \; -\log\det A
   \quad \text{subject to} \quad \|Ax_k + b\|^2 \le 1, \quad k = 1, \dots, m.

Any :math:`QA` with a rotation :math:`Q` describes the same ellipsoid; the symmetric :math:`A` is
the positive definite one, which the problem then determines. The log-determinant is a barrier of
its own, so no matrix inequality is needed:

.. code-block:: python
   :class: no-test

   a, A = tc.symmetric("A", 3)
   image = A @ points + b @ tc.ones(1, m)
   Solver = tc.optimize(objective=-tc.logdet(tc.ldl(A)),
                        variables=[a, b], constraints=[tc.sum(image * image, axis=0) <= tc.ones(m)],
                        parameters=[points], outputs={"A": A, "b": b},
                        options=tc.OptimizeOptions(skip_affine=False, ...), ...)

The solver takes the affine step (``skip_affine=False``, see the options in
:ref:`optimization-options`), which matrix inequalities forbid: without it, 100 Newton steps were
not enough. Script: ``examples/semidefinite/min_volume_ellipsoid.py``. Checked against Khachiyan's algorithm: 17
Newton steps, 0.22 ms, errors :math:`1.5 \times 10^{-5}` (shape) and :math:`2.4 \times 10^{-5}`
(center).
