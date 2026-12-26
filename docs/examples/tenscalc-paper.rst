.. _examples-paper:

Regression, classification, localization and control
====================================================

These are common problems of data fitting, estimation and control, each at any size :math:`N`. They are
the examples of Section 8 of the paper on TensCalc, the MATLAB toolbox that pyTensCalc is a port of
(J. P. Hespanha, "TensCalc: A toolbox to generate fast code to solve nonlinear constrained minimizations and compute Nash equilibria", *Mathematical
Programming Computation* 14:451-496, 2022), with the data, starts and options of its MATLAB scripts.
The scripts are in the folder ``examples/tenscalc_paper``. After them come the `Timings`_; how the times grow
with the size, and a comparison with Ipopt, are in :ref:`measurements-scaling`.

All the examples share their command line. Each solves random instances of its problem, as the
paper's scripts do, and prints the median solve time, the mean number of
:term:`Newton steps <Newton step>` and the failures, leaving out the first 3 solves:

.. code-block:: sh

   uv run python examples/tenscalc_paper/lasso.py 100 --backend c --repeats 1000

The arguments are the size :math:`N` (default 100), ``--backend`` (default ``c``), ``--repeats``, the
number of instances (default 1000), ``--seconds``, the time limit of the solves (default 60), and
``--seed``, the seed of the random instances (default 0).

The options of the solvers are those of the paper's scripts, so that the Newton steps can be
compared, but for one option of the :ref:`SVM <example-svm>`. Three of them matter in most examples (see :ref:`optimization-options`):

- With ``affine_step=True``, the solver takes the :term:`affine step`, which usually saves Newton
  steps (:ref:`its effect <optimization-affine-step>`). It is the default only where the problem is known
  to be convex.
- With ``weight_correction=False``, the correction that follows that step is not made smaller after a
  short one, since TensCalc does not do it.
- With ``regularization="none"``, the solver adds no
  :term:`multiples of the identity` to the :term:`Newton matrix`.

They are here only to compare with the paper. In your own problem, start without ``options``: the defaults
are chosen to fail less often. Once the solver works, try ``affine_step=True`` if speed matters and
the problem is not convex, where it is not the default.

The results below are on the :term:`backend` ``c``, up to 10,000 solves or 60 seconds per size, as in
the paper.

.. _example-lasso:

Lasso
-----

Linear regression that uses few of the features: a bound on the sum of the absolute values of the
coefficients (an :math:`\ell_1` bound) makes many of them zero. From :math:`N` training pairs
:math:`(x_i, y_i) \in \mathbb{R}^K \times \mathbb{R}`, with :math:`K = 20` features, the problem is

.. math::

   \min_{\beta,\, |\beta|} \; \sum_{i=1}^N (y_i - \beta^\top x_i)^2
   \quad \text{subject to} \quad -|\beta| \le \beta \le |\beta|, \quad
   \textstyle\sum_j |\beta|_j \le \lambda,

with :math:`\beta \in \mathbb{R}^K` the coefficients and :math:`\lambda = 1`. The absolute value is
not :term:`smooth`, so it does not appear in the code: :math:`|\beta|` is a vector of
:term:`slack variables <slack variable>`, ``abs_beta``, that bounds the absolute values from above.

.. code-block:: python
   :class: no-test

   J = tc.sum_squares(y - X @ beta)
   constraints = [beta >= -abs_beta, beta <= abs_beta, tc.sum(abs_beta) <= bound]
   Solver = tc.optimize(
       objective=J,
       variables=[beta, abs_beta],
       constraints=constraints,
       parameters=[X, y, bound],
       outputs={"J": J, "beta": beta, "abs_beta": abs_beta},
       ...
   )

**Options.** As in the paper's script: ``affine_step=True``, ``weight_correction=False`` and
``regularization="none"``.

**Run it.** ``uv run python examples/tenscalc_paper/lasso.py 100``, where the size is the number of
training pairs.

**Results.** The solver takes 8.4 :term:`Newton steps <Newton step>` on average at :math:`N = 10` and
5.7 at 1000. The solve time grows slowly with :math:`N` (see `Timings`_), since the
:term:`Newton matrix` depends only on the 20 features.

**Notes.** Port of ``lasso_ex.m``.

.. _example-svm:

Soft-margin SVM
---------------

A support vector machine (SVM) separates two classes of points with a plane. When no plane separates
them all, the soft margin lets some points be on the wrong side, at a cost. From :math:`N` labelled
points :math:`(x_i, y_i) \in \mathbb{R}^K \times \{-1, 1\}`, with :math:`K = 20`, the problem is

.. math::

   \min_{\beta, b, \zeta} \; \frac{1}{N} \sum_{i=1}^N \zeta_i + \lambda \|\beta\|^2
   \quad \text{subject to} \quad y_i (\beta^\top x_i + b) \ge 1 - \zeta_i, \quad \zeta_i \ge 0,

with :math:`\lambda = 1`. The vector :math:`\beta` and the number :math:`b` define the plane, and
:math:`\zeta_i` measures how far the point :math:`i` is on the wrong side of its margin.

.. code-block:: python
   :class: no-test

   J = tc.sum(zeta) / N + weight * tc.sum_squares(beta)
   constraints = [y * (X @ beta + b) >= 1 - zeta, zeta >= 0]
   Solver = tc.optimize(
       objective=J,
       variables=[beta, b, zeta],
       constraints=constraints,
       parameters=[y, X, weight],
       outputs={"J": J, "beta": beta, "b": b, "zeta": zeta},
       ...
   )

**Options.** As in the paper's script, ``affine_step=True`` and ``regularization="none"``, but with the
default ``weight_correction=True``: with TensCalc's ``False``, 14 of 300 solves failed at
:math:`N = 398`, and none with the default, whose solves take 16% longer there.

**Run it.** ``uv run python examples/tenscalc_paper/svm.py 100``, where the size is the number of
points.

**Results.** The solver takes 6.4 :term:`Newton steps <Newton step>` on average at :math:`N = 10` and
17.8 at 1000 (see `Timings`_).

**Notes.** Port of ``smsvm_ex.m``.

.. _example-hougen-watson:

Hougen-Watson model identification
----------------------------------

This example fits a nonlinear model to data in which the inputs are noisy too, not only the output.
The model, of a chemical reaction, is :math:`y = (\beta_1 b - \beta_5 c)/(1 + \beta_2 a + \beta_3 b +
\beta_4 c)`. Its five parameters :math:`\beta` are estimated by maximum likelihood from :math:`N` noisy
measurements :math:`\widetilde{abc}_i` of the inputs :math:`(a, b, c)` and :math:`\tilde y_i` of the
output:

.. math::

   \min_{\beta, abc, y} \; \sum_{i=1}^N (\tilde y_i - y_i)^2
     + \lambda \|\widetilde{abc}_i - abc_i\|^2
   \quad \text{subject to} \quad
   (1 + \beta_2 a_i + \beta_3 b_i + \beta_4 c_i)\, y_i = \beta_1 b_i - \beta_5 c_i, \quad
   \beta_{\min} \le \beta \le \beta_{\max},

with :math:`\lambda = 10` and each parameter between 1 and 10. The noiseless inputs and outputs are
variables, tied by the model as an equality constraint, multiplied by its denominator. The unknowns
multiply each other there, so the problem is not :term:`convex`.

.. code-block:: python
   :class: no-test

   J = tc.sum_squares(tilde_y - y) + weight * tc.sum_squares(tilde_abc - abc)
   a, b, c = abc[:, 0], abc[:, 1], abc[:, 2]
   constraints = [
       (1 + a * beta[1] + b * beta[2] + c * beta[3]) * y == b * beta[0] - c * beta[4],
       beta >= beta_bounds[:, 0],
       beta <= beta_bounds[:, 1],
   ]
   Solver = tc.optimize(
       objective=J,
       variables=[abc, y, beta],
       constraints=constraints,
       parameters=[tilde_abc, tilde_y, weight, beta_bounds],
       outputs={"J": J, "beta": beta, "abc": abc, "y": y},
       ...
   )

**Options.** Only ``regularization="none"``, as in the paper's script, which does not take the affine
step here.

**Run it.** ``uv run python examples/tenscalc_paper/hougen_watson.py 100``, where the size is the
number of measurements.

**Results.** The solver takes about 20 :term:`Newton steps <Newton step>` on average (see
`Timings`_). Some random instances fail, as in the paper: 57 of 10,000 at :math:`N = 10` and 206 at 25
(paper: 56 and 184), none from :math:`N = 158`.

**Notes.** Port of ``hw_model.m``.

.. _example-localization:

Distance-based localization
---------------------------

The script finds the path of a moving point from noisy measurements of its distances to beacons at
known positions. The unknowns are the positions :math:`p(t) \in \mathbb{R}^3` at the times
:math:`t = 1, \dots, N`:

.. math::

   \min_{p} \; \sum_{t=1}^N \sum_{i=1}^5 \big(\|p(t) - b_i\| - \tilde d_i(t)\big)^2
     + \lambda \sum_t \|a(t)\|^2
   \quad \text{subject to} \quad p_{\min} \le p(t) \le p_{\max},

where :math:`\tilde d_i(t)` is the measured distance to the beacon :math:`i`, at the position
:math:`b_i` (5 corners of the cube :math:`[-2, 2]^3`). The penalty on the acceleration :math:`a(t)`,
the second difference of the positions, with :math:`\lambda = 1`, keeps the path smooth, and each
coordinate stays between -1 and 1. The problem is not :term:`convex`.

.. code-block:: python
   :class: no-test

   p = tc.variable("p", 3, N)
   pB = tc.tile(tc.reshape(p, (3, N, 1)), (1, 1, M)) - tc.tile(
       tc.reshape(B, (3, 1, M)), (1, N, 1)
   )  # vectors from the beacons to the point; shape: (3, N, M)
   d = tc.sqrt(tc.tprod(pB, [-1, 1, 2], pB, [-1, 1, 2]))  # distances; shape: (N, M)
   v = p[:, 1:] - p[:, :-1]  # velocity
   a = v[:, 1:] - v[:, :-1]  # acceleration
   J = tc.sum_squares(tilde_d - d) + weight * tc.sum_squares(a)  # errors of the distances, plus the penalty on the acceleration
   constraints = [
       p >= tc.tile(pbox[:, 0:1], (1, N)),
       p <= tc.tile(pbox[:, 1:2], (1, N)),
   ]

**Options.** As in the paper's script: ``affine_step=True``, ``weight_correction=False`` and
``regularization="none"``.

**Run it.** ``uv run python examples/tenscalc_paper/localization.py 100``, where the size is the
number of times.

**Results.** The solver takes 5 :term:`Newton steps <Newton step>` on average at :math:`N = 10` and
6.9 at 1000 (see `Timings`_).

**Notes.** Port of ``d_local.m``.

.. _example-mpc-arx:

MPC of an ARX model
-------------------

Model predictive control (:term:`MPC`) chooses the next inputs of a system from a prediction of its
outputs. Here the prediction comes from an ARX model, which gives the next output from the last 5
outputs and inputs; such models are often identified from data. Over a :term:`horizon` of
:math:`T = N` steps from the present time :math:`k`, the problem is

.. math::

   \min_{u, y} \; \sum_{l=k}^{k+T-1} y(l+1)^2 + \lambda_u u(l)^2
   \quad \text{subject to} \quad |u(l)| \le u_{\max}, \quad
   y(l+1) = \sum_{i=0}^{4} \alpha_i y(l-i) + \beta_i u(l-i),

with :math:`u` the inputs, :math:`y` the outputs, :math:`\lambda_u = 0.1`, :math:`u_{\max} = 1`, and a
random stable model :math:`\alpha, \beta` for each instance. The future outputs are variables, tied to
the inputs by the model as equality constraints, which keeps the :term:`Newton matrix` sparse.

.. code-block:: python
   :class: no-test

   u_future = tc.variable("u_future", T)  # u(k) ... u(k+T-1)
   y1 = tc.variable("y1", T)  # y(k+1) ... y(k+T)
   y = tc.concatenate([y0, y1])  # y(k-n+1) ... y(k+T)
   u = tc.concatenate([u_past, u_future])  # u(k-n+1) ... u(k+T-1)
   J = tc.sum_squares(y1) + lambda_u * tc.sum_squares(u_future)
   constraints = [
       -umax <= u_future,
       u_future <= umax,
       y1 == arx_constraint(y, u, alpha, beta, T, n),
   ]

The function ``arx_constraint`` of the script writes the sum of the model for all the steps at once.

**Options.** As in the paper's script: ``affine_step=True``, ``weight_correction=False`` and
``regularization="fixed"``, which adds a constant multiple of the identity (``1e-7``, given to
``solve``) to the Hessian and to the equalities.

**Run it.** ``uv run python examples/tenscalc_paper/mpc_arx.py 100``, where the size is the horizon.

**Results.** The solver takes 5.2 :term:`Newton steps <Newton step>` on average at :math:`N = 10` and
6.0 at 1000 (see `Timings`_).

**Notes.** Port of ``mpc_T.m``. The weight :math:`\lambda_u` is in that script but not in the paper's
formula.

.. _example-mpcmhe-arx:

Min-max MPC-MHE of an ARX model
-------------------------------

The controller of :ref:`example-mpc-arx` assumes that the outputs are known and that nothing disturbs
the system. This one drops both assumptions: it combines model predictive control with moving-horizon
estimation (:term:`MHE`), and prepares for the worst disturbances and measurement errors that are
consistent with the data. The problem is a :term:`zero-sum game`: the future inputs :math:`u` minimize,
and the initial outputs and the disturbances :math:`d` maximize, over :math:`T` future and :math:`L`
past steps, :math:`T = L = N`,

.. math::

   \sum_{l=k}^{k+T-1} \big(y(l+1)^2 + \lambda_u u(l)^2\big)
   - \lambda_n \sum_{l=k-L+1}^{k} \big(y(l) - \tilde y(l)\big)^2
   - \lambda_d \sum_l d(l)^2

subject to :math:`|u| \le u_{\max}`, :math:`|d| \le d_{\max}`, :math:`|y(l) - \tilde y(l)| \le
n_{\max}`, with the ARX model (and the disturbance) as equalities on the other outputs. The past
measurements are :math:`\tilde y`; the weights are :math:`\lambda_u = 0.001` and
:math:`\lambda_n = \lambda_d = 1000`, and the three bounds are 1.

Two scripts solve this game, with the two solvers for games, and reach the same
:term:`saddle point`. The script ``mpcmhe_arx_minmax.py`` uses
:func:`tc.minmax <pytenscalc.solvers.minmax_solver.minmax>`, with the outputs among the maximizer's
variables:

.. code-block:: python
   :class: no-test

   noise = y[:L] - tilde_y
   J = (
       tc.sum_squares(y[L:])
       + lambda_u * tc.sum_squares(u_future)
       - lambda_n * tc.sum_squares(noise)
       - lambda_d * tc.sum_squares(d)
   )
   Solver = tc.minmax(
       objective=J,
       min_variables=[u_future],
       max_variables=[d, y0, y1],
       min_constraints=[-umax <= u_future, u_future <= umax],
       max_constraints=[
           -dmax <= d,
           d <= dmax,
           -nmax <= noise,
           noise <= nmax,
           y1 == d + arx_constraint(y, u, alpha, beta, T + L - n, n),
       ],
       ...
   )

The script ``mpcmhe_arx.py`` is the paper's version: it uses :func:`tc.equilibrium
<pytenscalc.solvers.equilibrium_solver.equilibrium>`, for the costs :math:`J` and :math:`-J`, with the
outputs other than the first as :term:`latent variables <latent variable>`:

.. code-block:: python
   :class: no-test

   Solver = tc.equilibrium(
       objective1=J,
       objective2=-J,
       variables1=[u_future],
       variables2=[d, y0],
       constraints1=[-umax <= u_future, u_future <= umax],
       constraints2=[-dmax <= d, d <= dmax, -nmax <= noise, noise <= nmax],
       latent_variables=[y1],
       latent_constraints=[y1 == d + arx_constraint(y, u, alpha, beta, T + L - n, n)],
       typical_instance=typical_instance(N),
       ...
   )

**Options.** Both scripts use ``affine_step=True``, as in the paper's script. The min-max version also
sets ``weight_correction=False`` and ``regularization="none"``, which are the defaults of
``tc.equilibrium``. The argument ``typical_instance`` is needed on ``c``. The equilibrium solver
factors the :term:`Newton matrix` with LU, as the paper's script, and fixes its :term:`pivot` order when
the code is generated; that order comes here from a :term:`typical instance`
(:ref:`the equilibrium solver <optimization-equilibrium>`). With an order from random values, solves
fail from :math:`N = 158`.

**Run it.** ``uv run python examples/tenscalc_paper/mpcmhe_arx_minmax.py 100``, or ``mpcmhe_arx.py``
for the equilibrium version; the size is both horizons. The equilibrium version prints a warning that
``tc.minmax`` would solve this zero-sum game faster.

**Results.** Prefer the min-max version: each of its :term:`Newton steps <Newton step>` takes about
half to two thirds of the time (see `Timings`_). The equilibrium version takes 4.5 Newton steps on
average at :math:`N = 10` and 5.4 at 1000, with no failures (the paper: 18, 28 and 42 at
:math:`N = 25`, 63 and 398).

**Notes.** Port of ``mpc_mhe_TL.m``. The weight :math:`\lambda_u` is in that script but not in the
paper's formula.

.. _example-lqr:

Constrained LQR in two formulations
-----------------------------------

In a control problem, the states can be variables of the optimization, or can be replaced by their
expressions in the inputs. This example shows when to keep them: almost always, although it gives a
larger problem. It is a linear-quadratic regulator (LQR) with bounded inputs :math:`u_k`, for a system
with one state :math:`x_k`, over :math:`N` steps:

.. math::

   \min_{u} \; \sum_{k=1}^N x_k^2 + u_k^2
   \quad \text{subject to} \quad x_1 = 10, \quad x_{k+1} = x_k + u_k, \quad |u_k| \le 1.

The formulation ``"full"`` replaces the states by :math:`x_k = 10 + \sum_{j<k} u_j`: the only
variables are the inputs, and the :term:`Newton matrix` is dense. The formulation ``"sparse"`` keeps
the states as variables, with the dynamics as equality constraints: the Newton matrix has :math:`5N`
rows instead of :math:`3N` (the states and the multipliers of the dynamics join the inputs and the
multipliers of the bounds), but :math:`O(N)` nonzero entries instead of :math:`O(N^2)`.

.. code-block:: python
   :class: no-test

   u = tc.variable("u", N)
   constraints = [tc.concatenate([u, -u]) < 1]
   if formulation == "full":
       # x_1 = 10, x_k = 10 + sum(u_1 ... u_{k-1})
       x = tc.concatenate(
           [tc.constant(X1, (1,))] + [X1 + tc.sum(u[:k]) for k in range(1, N)]
       )  # shape: (N,)
       variables = [u]
   elif formulation == "sparse":
       x = tc.variable("x", N)
       constraints += [x[0] == X1, x[1:] == x[:-1] + u[:-1]]
       variables = [u, x]
   J = tc.sum_squares(x) + tc.sum_squares(u)

**Options.** As in the paper's scripts: ``affine_step=True``, ``weight_correction=False`` and
``regularization="fixed"``, which adds a constant multiple of the identity to the Hessian and to the
equalities (``1e-7`` for the dense formulation, the solver's default for the sparse one).

**Run it.** ``uv run python examples/tenscalc_paper/lqr_sparsity.py 100 --formulation sparse``, where
the size is the horizon and ``--formulation`` is ``sparse`` (the default) or ``full``.

**Results.** The dense formulation is faster only at the smallest sizes, and the time of the sparse
one grows linearly with :math:`N`. The comparison is in
:ref:`measurements-lqr`.

**Notes.** From Section 5.1 of the paper, "Promoting sparsity"; port of ``sparsity_full.m`` and
``sparsity_sparse.m``.

Timings
-------

The table gives the median solve times of the examples in ms, with the paper's in
parentheses, and the mean number of :term:`Newton steps <Newton step>` at the smallest and the largest
size. They were measured by ``scaling.py`` (:ref:`measurements-scaling`) on the :term:`backend` ``c``, up to
10,000 solves or 60 seconds per size, on a MacBook Pro with an Intel Core i7-8850H. The paper's times
are those of its final figures, on a different computer, with the code compiled with ``-Ofast``;
pyTensCalc compiles with ``-O1``.

.. list-table::
   :header-rows: 1
   :widths: 6 4 4 4 3 3

   * - Problem
     - :math:`N = 10`
     - :math:`N = 158`
     - :math:`N = 1000`
     - Newton steps
     - ``"c"``, per Newton step, :math:`N = 1000`
   * - :ref:`example-lasso`
     - 0.039 (0.035)
     - 0.131 (0.103)
     - 0.440 (0.467)
     - 8.4 to 5.7
     - 0.077
   * - :ref:`example-svm`
     - 0.034 (0.021)
     - 1.01 (0.786)
     - 10.7 (24.6)
     - 6.4 to 17.8
     - 0.60
   * - :ref:`example-hougen-watson`
     - 0.036 (0.034)
     - 0.525 (0.636)
     - 3.3 (4.7)
     - about 20
     - 0.17
   * - :ref:`example-localization`
     - 0.031 (0.028)
     - 0.423 (0.614)
     - 9.1 (12.2)
     - 5 to 6.9
     - 1.3
   * - :ref:`example-mpc-arx`
     - 0.015 (0.011)
     - 0.186 (0.235)
     - 3.7 (4.4)
     - 5.2 to 6.0
     - 0.62
   * - :ref:`example-mpcmhe-arx`, ``tc.equilibrium``
     - 0.040 (0.025)
     - 0.808 (0.844)
     - 10.6 (15.9)
     - 4.5 to 5.4
     - 2.0

The two versions of the min-max MPC-MHE are compared per Newton step: at :math:`N = 158`, 398 and
1000, ``tc.equilibrium`` (with the LU) takes 0.140, 0.607 and 2.04 ms, and ``tc.minmax`` 0.087,
0.270 and 0.992. The times of the constrained LQR are in :ref:`measurements-lqr`.

Notes on the paper and the tests
--------------------------------

The Newton steps match the paper's within 0.2 at every size, once TensCalc's iteration
count is reduced by 1 (it counts the last test of the exit conditions as an iteration).

The repository's tests (``tests/solvers/test_tenscalc_paper.py``) check each example at a small size
on every backend: the :term:`convex` ones against SciPy, the nonconvex ones against SciPy started from
the solution (no better local point nearby), and the MPC-MHE by each player's best response.
