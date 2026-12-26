Constrained optimization
========================

pyTensCalc generates code to solve constrained optimizations, :term:`Nash equilibria <Nash equilibrium>` and min-max
problems. All three solvers use a primal-dual :term:`interior-point <interior-point method>` method and share most of their
options and methods: a function builds a class from a symbolic description of the problem, and an
instance of that class takes the values of the parameters, solves, and returns the values of
chosen expressions at the solution.

The page starts with minimization, which introduces what the three solvers share, and with advice on
writing problems; then come control and estimation over time, games (Nash equilibria and min-max
problems) and semidefinite constraints. The last two sections apply to all of them: the types of code to
choose from (Python or C), and the folder where the generated solvers are kept for later calls.

Minimization
------------

pyTensCalc generates code to solve constrained optimizations of the form

.. math::

   x^* \in \arg\min_x \Big\{ f(x) : F(x) \ge 0,\ G(x) = 0 \Big\}

that is, find the :math:`x` that makes :math:`f(x)` smallest among those that satisfy every
inequality :math:`F(x) \ge 0` and every equality :math:`G(x) = 0`. The variable :math:`x` can
include several tensors, and the inequality and equality
constraints can be written with inequalities and equalities between tensors.

A first example
~~~~~~~~~~~~~~~

The function :func:`tc.optimize <pytenscalc.solvers.optimize_solver.optimize>` takes the problem and
returns a class. The example below projects a vector :math:`c` onto the probability simplex, that
is, finds the closest :math:`x` with :math:`\sum_i x_i = 1` and :math:`x \ge 0`:

.. code-block:: python

   import numpy as np

   import pytenscalc as tc

   c = tc.variable("c", 3)
   x = tc.variable("x", 3)
   J = tc.sum_squares(x - c)  # the squared Euclidean norm ||x - c||^2

   Projection = tc.optimize(
       objective=J,
       variables=[x],
       constraints=[tc.sum(x) == 1, x >= 0],
       parameters=[c],
       outputs={"x": x, "J": J},
       options=tc.OptimizeOptions(verbose_level=0),
       backend="python",
       classname="Projection",
   )

   solver = Projection()
   solver.set(c=np.array([0.8, 0.6, -0.5]))
   solver.set(x=np.full(3, 1 / 3))  # initial value, strictly inside x > 0
   # mu0: how cautiously the solver starts (1.0 is the default); max_iter: the most iterations
   result = solver.solve(mu0=1.0, max_iter=50)
   print(result.success, result.iterations)  # True 8
   outputs = solver.get_outputs()
   print(np.round(outputs["x"], 4))  # [0.6 0.4 0. ]
   print(round(float(outputs["J"]), 4))  # 0.33

The generated class is saved in a folder, so the same call later loads it instead of generating it
again. The argument ``cache`` chooses the folder, and the generator prints which one it used, except
with ``verbose_level=0``, as here. (`The cache of generated solvers`_ says more.)

The arguments of :func:`~pytenscalc.solvers.optimize_solver.optimize` are:

``objective``
   The scalar expression to minimize. To maximize ``f``, minimize ``-f``.

``variables``
   A list of the variables to optimize, created with ``tc.variable``.

``constraints``
   A list of constraints, built with ``==``, ``>=`` and ``<=`` between expressions of the same
   shape (or an expression and a scalar); each holds entry by entry. The strict operators ``>`` and
   ``<`` give the same constraints as ``>=`` and ``<=``. :term:`Matrix inequalities <matrix inequality>`
   (:func:`tc.matrix_ge <pytenscalc.symbolic.constraints.matrix_ge>` and ``tc.matrix_le``) require
   a square matrix to be positive definite (its symmetric part, if it is not symmetric); the start
   must satisfy them strictly. The equilibrium and min-max solvers accept
   them too. More in :ref:`optimization-semidefinite`.

``parameters``
   A list of variables whose values are given to the solver before solving, and not optimized.

``outputs``
   A dictionary of the expressions whose values the solver returns, by name. They may use the
   variables, the parameters and the special variables of `Special variables in the outputs`_.

``options``
   An :class:`~pytenscalc.solvers.options.OptimizeOptions` (see `Options`_).

``backend``
   The type of code to generate: ``"python"`` (the default), ``"python-sparse"``,
   ``"python-scipy"``, ``"c"`` or ``"c-blocks"`` (see `Types of code`_). Start with
   ``"python"`` while the problem changes, and switch to ``"c-blocks"`` once it works and speed
   matters (on small problems, try ``"c"`` too).

``classname``
   The name of the class, and of the generated files (default ``"Optimizer"``).

``compiler``
   The C compiler of the :term:`backends <backend>` ``"c"`` and ``"c-blocks"``: by default the environment variable
   ``CC``, else ``cc``.

``folder`` and ``cache``
   Where the generated code goes (see `The cache of generated solvers`_).

Variables and parameters must be created with ``tc.variable``, with distinct names that do not end
in ``_``, since the solver reserves those names.

The initial value of every optimization variable must strictly satisfy the inequality constraints
(here :math:`x > 0`); the equalities need not hold at the start (slack variables remove the first requirement: see :ref:`optimization-slack-start`). Every parameter and every initial
value must be set: there is no default, and ``solve`` raises a ``ValueError`` that names the values
never set.
The solver does not change the values given with
``set``, so a second call to ``solve`` starts again from them.

.. warning::

   The solver stops at once, without a step, from an initial value that violates an inequality or
   lies on its boundary, such as :math:`x = 0` above: the reason is ``VIOLATED_INEQUALITIES``, and
   the number of iterations 0.

How the solver works, in short
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These ideas are enough to read the solver's messages and to choose its main settings.

The solver starts from your initial value and improves it step by step, always strictly inside the
inequalities. At first it keeps well away from their boundaries, and it comes closer as it goes; the
argument ``mu0`` sets how strongly it keeps away at the start. It also computes a number for each
constraint (a *multiplier*, or :term:`dual variable`), which says how much the cost would improve if
that constraint were loosened a little. That is enough to use the solver; the next paragraph says the
same with formulas, and can be skipped.

The solver replaces each inequality :math:`F_i(x) \ge 0` by a penalty
:math:`-\mu \log F_i(x)` added to the cost. The penalty is small far from the boundary and grows
without bound as :math:`F_i(x)` approaches 0, so the *iterates* (the successive points the solver tries) never leave the inequalities (which
is why the start must satisfy them strictly). The solver then applies Newton's method, which
repeatedly fits a quadratic to the penalized problem, using its :term:`gradient` and :term:`Hessian`, and moves
toward the minimum of that quadratic, while it shrinks the :term:`barrier parameter` :math:`\mu` toward 0,
so that the minimum of the penalized problem approaches the constrained minimum. Along the way it
also computes the multipliers (Lagrange multipliers): :math:`\lambda_i`, close to
:math:`\mu / F_i(x)`, for each inequality and :math:`\nu_j` for each equality. At the solution,
:math:`\lambda_i` is the rate at which the optimal cost would decrease if the inequality
:math:`F_i(x) \ge 0` were relaxed to :math:`F_i(x) \ge -\epsilon`; it is zero for an inequality that
is not :term:`active` (does not hold with equality) at the solution.

.. warning::

   The answer can depend on where you start. On a :term:`nonconvex <convex>` problem, whose cost or
   constraints are not bowl-shaped, there can be several local minima: points better than all their
   neighbors, but not always the best of all. The solver finds at most one of them, so start it in a
   region where you expect the solution, or solve from several starts. On a convex problem (a convex
   cost, linear equalities and concave :math:`F`), every local minimum is global.

The solver class
~~~~~~~~~~~~~~~~

An instance of the class returned by :func:`~pytenscalc.solvers.optimize_solver.optimize` has these
methods (from :class:`~pytenscalc.solvers.optimize_solver.OptimizerMixin` and the generated code):

``set(**values)``
   Sets parameters and the initial values of optimization variables, one or several at once, by name:
   ``solver.set(c=c, x=x0)``. A name that is a Python keyword, such as ``lambda``, needs
   ``solver.set(**{"lambda": value})``, so another name is easier.

``solve(mu0=1.0, max_iter=200, initial_regularization=None, loop=None)``
   Solves from the values set. Two arguments matter to most users: ``max_iter``, the most steps
   (:term:`Newton steps <Newton step>`) it may take, and ``mu0``, how cautiously it starts (the starting
   :term:`barrier parameter`, see `How the solver works, in short`_): keep 1.0 for a first solve, and use
   about 0.01 when you start from a previous solution (see `Repeated solves`_).

   The other two are for experts; skip them on a first read. The argument ``initial_regularization`` gives the initial multiples of
   the identity added to the :term:`Hessian` and to the block of the equalities (the rows of the Newton
   matrix that belong to the equality constraints; one number for both, or a tuple; by default ``1e-9``, or ``1e-6`` with
   ``precision="single"`` or ``"mixed"``; with ``regularization="inertia_refinement"``, they are used
   only before the first step). On the C backends, ``loop="c"`` (their default) runs the whole loop in one call to the
   library, and ``loop="python"`` runs the loop in Python, calling the generated functions; both
   take the same steps.

``get_outputs()``
   The values of the outputs at the last point the solver reached, as a dictionary by name. They are
   a solution only if ``result.success`` is true: check it first, since there is no error otherwise.

``get_parameters()``
   Everything that defines a run of the solver, as a dictionary of plain values, for logging: the
   generator, backend and version, the options, with the values used where the solver chooses them
   (``affine_step``, for example), the sizes, the shapes of the variables and
   parameters, the names of the outputs, the problem's expressions (by their structural hashes),
   how the C code was built, and the arguments of the last ``solve``. The values of the
   parameters are not included.

The method ``solve`` returns a :class:`~pytenscalc.solvers.result.SolveResult`. When
``result.success`` is true, the solver found a solution. Otherwise ``result.reason`` tells why it stopped,
and :ref:`optimization-when-a-solve-fails` what to do. The rest of this paragraph is the full list, for
reference. The reason is one :class:`~pytenscalc.solvers.result.ExitReason`: ``SUCCESS``,
``VIOLATED_INEQUALITIES``, ``NEGATIVE_DUAL``, ``NAN``, ``MAX_ITERATIONS``, ``WRONG_INERTIA`` (the point
found is stationary but not a minimum, see `Second-order conditions`_), ``CANNOT_SCALE_COST`` (the option
``scale_cost`` divides by the cost at the start, which is 0; without the option, such a cost is no
problem) or ``LOCALLY_INFEASIBLE`` (with
``line_search="filter"``, the default on nonconvex problems, at a point that violates the equalities, when none near it violates them
less). The other fields tell how far the
solver got, at its last point:

- ``iterations``, the number of Newton steps, and ``time``, in seconds;
- ``gradient``, how far the point is from satisfying the :term:`optimality conditions <first-order
  optimality conditions>`: above ``gradient_tolerance`` (the option, ``1e-4`` by default, or, with
  ``scale_cost``, the field of that name, which is the option scaled as the cost), it is not yet at a
  minimum;
- ``equalities``, the largest violation of an equality, which must fall below ``equalities_tolerance``
  (``1e-4``);
- ``gap``, the :term:`duality gap`, which tells how far the solver still is from the exact solution, and
  ``gap_tolerance``, the value at which it stops (the option, unless the cost is very large);
- ``mu``, the barrier parameter, and ``step``, the length of the last step: below about 0.1, the solver
  has stalled;
- ``regularization``, the multiple of the identity added to the Hessian (and ``regularization_max``, the
  maximizer's, in a min-max): above ``regularization_tolerance`` (``1e-6``), the cost does not curve upward near the point (the problem is
  :term:`nonconvex <convex>` there, so it can have several :term:`local minima <local minimum>`);
- ``unmet``, the names of those among them that are too large for the solver to stop;
- ``convex``, whether the problem was found convex (see `Convex problems`_).

A value that the problem does not have, such as ``equalities`` without equalities, is ``None``. The property
``message`` puts the reason in words, and ``as_dict()`` returns everything as plain values, to log it.
`The method`_ defines these quantities precisely. For example, a solve stopped after 3 iterations, then one that
converges:

.. code-block:: python

   solver = Projection()
   solver.set(c=np.array([0.8, 0.6, -0.5]), x=np.full(3, 1 / 3))
   result = solver.solve(max_iter=3)
   print(result.success, result.reason.name, result.unmet)
   # False MAX_ITERATIONS ('gap',)
   print(result.gap > result.gap_tolerance)  # True

   result = solver.solve()
   print(result.success)  # True
   print(result.unmet)  # ()

   parameters = solver.get_parameters()
   print(parameters["backend"], parameters["sizes"])
   # python {'primal': 3, 'equalities': 1, 'inequalities': 3}
   print(parameters["solve"])
   # {'mu0': 1.0, 'max_iter': 200, 'initial_regularization': 1e-09, 'loop': 'python'}

With ``verbose_level=2`` (the default), building the solver prints its progress, which tells whether the
problem was found convex (see `Convex problems`_)::

   info: Projection: generating a solver (backend "python")
   info: Projection: the problem is convex (proved): the solver needs no second-order conditions
   info: Projection: 3 variables, 1 equalities, 3 inequalities; derivatives and Newton system done in 0.02 s; writing the code
   info: Projection: ready in 0.09 s, saved in .../.pytenscalc-cache/Projection-...

or, when it was built before, that it was loaded from the cache. Each call to ``solve`` then prints a
summary, such as::

   ipm_solve (same_step=1, regularization=inertia_refinement): 3 primal variables, 1 equality constraints, 3 inequality constraints
     -> clean exit
      8 iterations, SUCCESS: solved; cost 3.300017e-01, |grad| ..., ... ms

The first line gives the sizes of the problem and, in parentheses, two internal settings that you
can ignore until you change them (they are in `Options`_). The last line says how the solve went:
the number of iterations, why the solver stopped, the cost reached, how far the point is from satisfying the
:term:`optimality conditions <first-order optimality conditions>` (``|grad|``, near 0 at a solution)
and the time. The C backends print the name of the class instead of ``ipm_solve``, and no time (it is
in ``result.time``).

The class itself has the attributes ``options``, ``backend``, ``sizes`` (the numbers of primal
variables, equalities and inequalities), ``output_names`` and ``cache_entry``, and a docstring that
summarizes the problem.

.. _optimization-when-a-solve-fails:

When a solve fails
~~~~~~~~~~~~~~~~~~

The field ``result.reason`` says why the solver stopped, and this table what to try first. Nothing here needs `The method`_: the
solver starts from your initial value, improves it step by step without leaving the inequalities, and
stops when no nearby point is better.

.. list-table::
   :header-rows: 1
   :widths: 3 4 5

   * - Reason
     - What happened
     - What to try first
   * - ``VIOLATED_INEQUALITIES``, 0 iterations
     - The initial value violates an inequality or lies on its boundary.
     - Start strictly inside every inequality, or build the solver with ``slack_inequalities=True``
       (:ref:`optimization-slack-start`).
   * - ``VIOLATED_INEQUALITIES``, later
     - During the solve, a trial point reached or crossed the boundary of an inequality.
     - Watch the iterations with ``verbose_level=3``; try another start.
   * - ``NEGATIVE_DUAL``
     - A step was too long: one of the solver's internal quantities (a multiplier, which measures
       how strongly a constraint pushes on the solution) became negative.
     - Watch the iterations with ``verbose_level=3``; try the same solve on ``backend="python"``.
   * - ``NAN``
     - A NaN (not a number) appeared in the solver's computations.
     - Look for a NaN in the data, or a function undefined at the start (a logarithm or square
       root of a nonpositive number, a division by zero). If it appears after some steps and the
       build warned with ``DomainWarning``, add the inequality it names
       (:ref:`optimization-structure-warnings`). Otherwise, try ``backend="python"``.
   * - ``MAX_ITERATIONS``
     - The limit ``max_iter`` was reached; ``result.unmet`` says what had not converged.
     - Raise ``max_iter``; watch the iterations with ``verbose_level=3``; start closer to the
       solution.
   * - ``MAX_ITERATIONS`` with ``"equalities"`` in ``unmet`` (often with ``"gap"``)
     - The constraints may contradict each other: no point satisfies them all.
     - Check that some point satisfies every constraint.
   * - ``MAX_ITERATIONS`` with ``"gradient"`` in ``unmet``, and a cost that keeps falling (a huge negative number,
       such as ``-5e12``)
     - The problem has no minimum: the cost decreases forever.
     - Add a bound or a penalty.
   * - ``MAX_ITERATIONS`` with ``"regularization"`` in ``unmet``
     - The solver is held at a :term:`saddle point` or a maximum, often because the start is exactly
       symmetric: nothing tells it which way is down.
     - Move the start a little in every variable; check the sign of the cost and that it has a minimum.
   * - ``WRONG_INERTIA``
     - The solver stopped where the cost is flat, but at a :term:`saddle point` or a maximum: the cost
       still decreases in some direction from there.
     - Start from another point. If you minimize what you meant to maximize, change the sign of the
       cost. (More in `Second-order conditions`_.)
   * - ``CANNOT_SCALE_COST``
     - With the option ``scale_cost``, the cost is 0 at the start, so no factor can scale it.
     - Start from another point, add a constant to the cost, or leave out ``scale_cost``.
   * - ``LOCALLY_INFEASIBLE``
     - With ``line_search="filter"``, no point near the last one violates the equalities less.
     - Check whether the constraints can hold together, by solving with a cost of 0 from several
       starts. If they can, solve from another start.
   * - ``SUCCESS``, but not the expected answer
     - On a nonconvex problem, the solver finds a local minimum near the start.
     - Solve from several starts far apart and keep the solution of lowest cost, or try a larger
       ``mu0`` (step 6 below).

When the first try does not help:

1. Print ``result.as_dict()``: the reason, the values at the last point and which are too large.
2. Check that every parameter and initial value was set, and that the initial value satisfies every
   inequality strictly.
3. Build the solver again with ``options=tc.OptimizeOptions(verbose_level=3)`` (it is an option of
   ``tc.optimize``, not an argument of ``solve``): each solve then prints a line per iteration. For
   the projection above, a healthy solve prints (some lines left out)::

      Iter       cost   |grad|    |eq|   ineq.    dual     gap  l(mu)  l(Hp)  l(H=)
         1:  9.833e-01 1.6e+00 0.0e+00 1.0e+00 1.0e+00 3.0e+00   0.0 -10.0  -6.0 1.0e+00 1.0e+00 1.0e+00v e
         5:  4.119e-01 9.8e-12 3.8e-08 1.7e-01 1.4e-02 1.5e-01  -2.1 -10.0  -8.1 1.0e+00 1.0e+00 1.0e+00 *
         8:  3.300e-01 7.5e-14 9.3e-14 4.0e-05 8.7e-06 5.0e-05  -5.8 -10.0 -11.8 1.0e+00 1.0e+00 1.0e+00 *
         9:  3.300e-01 1.3e-15 2.2e-16 3.6e-06 9.3e-07 5.0e-06  -> clean exit

   The last line only checks that the solver can stop, so these 9 lines are 8 iterations. Look at four
   columns first: ``|grad|``, ``|eq|``, ``gap`` and ``l(mu)`` should fall, and the three step
   lengths, at the end of the line, stay near 1. All the columns, for reference: ``cost``; ``|grad|``, how far the point is from satisfying the optimality conditions (it must
   reach ``gradient_tolerance``); ``|eq|``, the largest violation of an equality; ``ineq.``, the
   smallest inequality, rescaled to start at 1 (it must stay above 0); ``dual``, the smallest multiplier (it must stay
   above 0); ``gap``, how far the solver still is from the exact solution (it must reach
   ``gap_tolerance``); ``l(mu)``, the log10 of the barrier parameter, which should fall
   steadily; ``l(Hp)`` and ``l(H=)``, the log10 of the small terms added to the Hessian and to the
   equalities to keep each step computable. The three unlabeled numbers are the step lengths (of
   the variables, of the inequalities' multipliers and of the equalities' multipliers): 1 is a full
   step, and steps that stay small mean the solver is stuck. The mark says how ``mu`` changed:
   ``*`` a fast decrease, ``v`` a slow one, ``=`` unchanged, ``^`` increased after a short step;
   ``g`` and ``e`` mark a small gradient and small equalities.
4. Solve the same problem with ``backend="python"``: if it succeeds where ``"c"`` fails, also from
   slightly different starts, the problem is probably fine, and the way the C code does its arithmetic
   is the likely cause. Use ``"python"`` meanwhile, and :doc:`debugging` to find the cause.
5. Solve again from slightly perturbed initial values: different results mean that the problem has
   several local solutions close to each other.
6. Solve again with ``mu0`` over several decades (0.01 to 100). The argument ``mu0`` sets how
   cautiously the solver starts: a large ``mu0`` (10 to 100) first pushes the point far from every inequality's
   boundary, toward the middle of the allowed region, so the solve depends less on where it
   started, which helps on problems started far from the solution: on 62 small convex quadratic programs of a
   standard collection, ``mu0=100`` takes 35% fewer Newton steps than the default 1. A start taken from a
   previous solution (a :term:`warm start`) needs a small ``mu0`` (0.01), or the solver first moves away
   from it.
7. Look at the magnitudes of the variables, of the gradient of the cost and of the equalities at
   the start (the first line of ``verbose_level=3`` shows ``|grad|`` and ``|eq|``; or add
   ``tc.gradient(J, x)`` as an output). The inequalities are rescaled automatically (option
   ``scale_inequalities``), but the variables and equalities are not. If they differ by many
   orders of magnitude, write each variable as a typical magnitude times a variable of order one
   (``x = 1e3 * xs``, with ``xs`` the variable passed to the solver), and each equality likewise.

:doc:`debugging` gives the commands that run these experiments, and a guide that an AI coding agent
can follow.

.. _optimization-repeated-solves:

Repeated solves
~~~~~~~~~~~~~~~

The class is generated once and then solves the same problem many times with new values of the
parameters, as in model predictive control, where the problem is solved again at every sampling
time with new measurements. Successive problems are often close, so the last solution is a good
start for the next one (a *warm start*). A warm start sits near the boundary of the inequalities
that are active at the solution (those that hold with equality there), so start it with a small barrier parameter ``mu0``: with the
default ``mu0=1``, the solver first moves away from that boundary, and the warm start can take more
steps than a cold one:

.. code-block:: python

   solver = Projection()
   solver.set(x=np.full(3, 1 / 3))  # the first start
   for k in range(5):
       solver.set(c=np.array([0.8, 0.6, -0.5]) + 0.05 * k * np.array([1.0, -1.0, 0.5]))
       result = solver.solve(mu0=1e-2)
       outputs = solver.get_outputs()
       solver.set(x=outputs["x"])  # warm start: the next solve starts from this solution
   print(result.success, result.iterations, np.round(outputs["x"], 4))  # True 6 [0.8 0.2 0. ]

Here the warm-started solves take 6 Newton steps, against 8 from the cold start and 10 warm-started
with ``mu0=1``. A solution stays strictly inside the inequalities (by about the final barrier
parameter divided by the :term:`dual variable`), so it is a valid start, unless the
inequalities depend on the parameters: then the last solution can violate the new ones, so move it
strictly inside them first (with ``np.clip``, for bounds). If a solve of the sequence fails
(``not result.success``), do not start the next one from its outputs: go back to a safe
start, with ``mu0=1``. The scripts of ``examples/`` in the
repository (such as ``mpc_dcmotor.py``, ``mpc_unicycle.py`` and ``mpcmhe_dcmotor.py``) run closed
loops of model predictive control and estimation this way.

A solve only needs the values that change: a parameter or an initial value that is not set again keeps
the one last set. Two things follow:

- **The start is the one last set, not the last solution,** so a warm start needs the call of ``set``
  above. Without it, the solver runs all its iterations again, from the same start.
- **What depends only on the parameters is not computed again.** With the cost ``a**2 * x**2``, where
  ``a`` is a parameter, the second solve reuses ``a**2``, until ``a`` is set again, even to the same
  value. What depends on the optimization variables is computed at every iteration. So put formulas of
  the parameters in the problem itself: there is no need to compute them outside, and set only the
  parameters that changed.
  How much this saves depends on the problem. For the least squares of a 400 by 32 matrix ``A``, with
  bounds, the first solve takes 0.62 ms and the next ones 0.41 ms when only the measurements ``b``
  change, since the products ``A' A`` are not computed again. For an MPC of a DC motor, whose
  parameters enter only as numbers, there is nothing to save: 0.09 ms either way.

The method
~~~~~~~~~~

This section states precisely what `How the solver works, in short`_ describes. The solver can be
used without it: skip it on a first read, and come back for what the options and the special
variables below refer to.

The solver stacks all the optimization variables into one vector :math:`u`, all the
equalities into one vector :math:`G(u)` and all the inequalities into one vector :math:`F(u)`, and
finds a point where the gradient of the :term:`Lagrangian`

.. math::

   L(u, \nu, \lambda) = f(u) + \nu' G(u) - \lambda' F(u)

vanishes, with :math:`G(u) = 0`, :math:`F(u) \ge 0`, :math:`\lambda \ge 0` and
:math:`\lambda_i F_i(u) = \mu` for every :math:`i` (these are the first-order optimality
conditions, the constrained counterpart of :math:`f'(x) = 0`, with :math:`\mu = 0` at the exact
solution; the points that satisfy them for each :math:`\mu > 0` form the :term:`central path`, which the
iterates follow as :math:`\mu` decreases). Each iteration takes a Newton step on these equations, with a :term:`line search` that takes
a fraction of the step, short enough to keep :math:`F(u) > 0` and :math:`\lambda > 0`, and then
decreases the barrier parameter :math:`\mu`. The solver stops when the gradient of the Lagrangian,
the equalities and the *duality gap* (:math:`\lambda' F(u)`, a measure of how far the iterate still
is from the exact solution) are all below their tolerances. The linear system of each Newton step
has a symmetric matrix, the :term:`Newton matrix`, which holds the Hessian of the Lagrangian and the
derivatives of the constraints. It is solved with an LDL :term:`factorization` (:math:`L D L'`, with
:math:`L` triangular and :math:`D` diagonal), after adding small :term:`multiples of the identity` to the
Hessian and to the block of the equalities, which the solver adjusts as it goes. The method is that
of the TensCalc paper, with the changes listed in :doc:`../differences`.

.. _optimization-affine-step:

The affine step is a second way to decrease :math:`\mu`, which the solver uses by default when it knows
that the problem is convex. Without it, :math:`\mu` decreases by a fixed rule after each step. With it, each
iteration first computes the *affine direction*, the Newton direction with :math:`\mu = 0`, and the
duality gap that a step along it would reach; the less that step would close the gap, the less
:math:`\mu` decreases. When that step is short (below half of ``max_step``), or while the
equalities do not yet nearly hold, the predicted gap can only raise :math:`\mu`, which moves the
iterates away from the boundary, and :math:`\mu` is updated after the step as without the :term:`affine step`. The step is then taken along the Newton direction for that :math:`\mu`, with
a second-order correction from the affine direction (Mehrotra's predictor-corrector method). On the
examples and benchmarks of the repository, it usually takes 1.5 to 3 times fewer Newton steps on
problems with scalar inequalities, each of which costs 1.1 to 2.1 times as much, so most of those
solves are faster, but not all; it helps less with matrix inequalities, and it fails on some solves
of a nonconvex game that the default solves
(:ref:`the measurements <measurements-affine>`).

On 62 small convex quadratic programs of a standard collection, the solvers with the affine step solve
all 62, and those without it 58 (within 500 Newton steps). So ``tc.optimize`` takes the affine step by default when it proves that
the problem is convex, or when ``convexity="assume"`` says so (:ref:`optimization-options`). The
exceptions are the :term:`backend` ``"jax"`` and ``line_search="filter"``, which do not have it. Elsewhere it is
off, the more robust choice. ``affine_step=True`` or ``affine_step=False`` overrules this: when a
problem is solved many times (a closed loop, for example), try both, and check that they solve the
same instances. The build says when the affine step is on, and so does
``Solver.options.affine_step``. The options in ``solver.get_parameters()`` are those used too, so a log
tells what each run did.

.. _optimization-filter:

The option ``line_search`` says how the solver chooses the length of a step. With ``"distance"``, the
step is the longest one that keeps the inequalities, whatever it does to the cost and to
the equalities. With ``"filter"``, the line search is that of Ipopt: a step must also
reduce enough either the cost (with the barrier) or the violation of the equalities, and it is halved
until it does. It also shortens the steps that leave the domain of a function, such as the logarithm
of a variable that no inequality keeps positive.

When no step passes these tests, the solver sets the cost aside for a while and looks for a nearby point
that violates the equalities less, from which it goes on (Ipopt's *restoration phase*). If the violation
cannot decrease near the point found, the solver stops with the reason ``LOCALLY_INFEASIBLE``: the
problem may have no feasible point, or the solve may need another start. The generated code holds the
computations of this second optimization too, which share the Newton system of the first: with
equalities, it is up to 1.4 times as long.

On 355 small nonconvex programs of MINLPLib, the filter solves 333 on ``"c-blocks"``, ``"distance"`` 296
and Ipopt 332. So ``tc.optimize`` takes the filter by default, unless it recognizes the problem as
convex, where every step already leads toward the solution. It keeps ``"distance"`` also where the filter
cannot be used: with matrix inequalities, with ``affine_step=True`` or a ``regularization`` other than
the default, and on the backend ``"jax"``, which runs the filter only on request
(``line_search="filter"``) and with the loop in Python. The build says when the filter is on, and
``Solver.options.line_search`` holds the choice made.

``line_search="distance"`` is worth trying when a nonconvex problem that the filter solves must be
solved faster, or built faster. The filter takes fewer Newton steps, or as many, but each
costs more: on the nonconvex problems of the examples, its solves take from 0.7 to 3.1 times as long as
those of ``"distance"``, and its builds up to 1.5 times.

On a nonconvex problem, the solver seeks a local minimum but does not guarantee one. When the Hessian
has zero or negative curvature in a direction that the constraints allow, it adds a larger multiple of the
identity to it, so that its steps go downhill, and it stops only once that multiple is small again (the
option ``regularization``). If it still stops at a saddle point or a maximum, it reports the reason
``WRONG_INERTIA`` (see `Second-order conditions`_).

.. _optimization-options:

Options
~~~~~~~

The options are the fields of the frozen dataclass
:class:`~pytenscalc.solvers.options.OptimizeOptions`, which takes them as keyword arguments. They
have TensCalc's names in snake case (``gradTolerance`` is ``gradient_tolerance``) and mostly its defaults;
the main exception is ``regularization``. The
defaults suit most problems. The options most users change are ``verbose_level`` (3 prints a line
per iteration, useful when a solve fails) and the tolerances (``gradient_tolerance``,
``equalities_tolerance``, ``gap_tolerance``), for more or less accuracy; together with the argument
``max_iter`` of ``solve``. The others tune the method and the generated code, and most users
never need them: the options are therefore in three tables, of which only the first is needed on a
first read.

Common options
^^^^^^^^^^^^^^

The accuracy of the solution and what the solver prints.

.. list-table::
   :header-rows: 1
   :widths: 2 1 5

   * - Option
     - Default
     - Description
   * - ``gradient_tolerance``
     - ``1e-4``
     - How close to a minimum the solver must get: smaller is more accurate and takes more steps.
       Precisely, the largest norm of the gradient of the Lagrangian at which the first-order
       optimality conditions are taken to hold.
   * - ``equalities_tolerance``
     - ``1e-4``
     - How far from holding exactly the equalities may be. Precisely, the largest norm of the equality
       constraints at which they are taken to hold.
   * - ``gap_tolerance``
     - ``1e-5``
     - How close to the exact solution to get when inequalities limit it: smaller is more accurate.
       Precisely, the :term:`duality gap` below which the optimization ends. With a very large cost
       (above ``1e7``, by default), rounding can keep the gap above it, so a gap of ``1e-12`` times the
       cost is accepted too.
   * - ``verbose_level``
     - ``2``
     - 0 and 1 silent (TensCalc's level 1 only adds the solve time, which pyTensCalc always
       reports), 2 the progress of the build and a summary of each solve, 3 a line per iteration.

Options of the method
^^^^^^^^^^^^^^^^^^^^^

How the solver scales the problem, takes its steps and updates the :term:`barrier parameter`; they
refer to `The method`_. This table can be skipped on a first read.

.. list-table::
   :header-rows: 1
   :widths: 2 1 5

   * - Option
     - Default
     - Description
   * - ``scale_inequalities``
     - ``True``
     - Multiply each inequality by a constant so that it starts at :math:`1 \ge 0`.
   * - ``slack_inequalities``
     - ``False``
     - Move each inequality onto a new variable, so that the initial value may violate it. Only in
       ``tc.optimize`` (:ref:`how, and at what price <optimization-slack-start>`).
   * - ``scale_cost``
     - ``0.0``
     - When nonzero, multiply the cost by a constant so that it starts at this value (the cost
       must not start at zero). The tolerances on the gradient and on the gap are multiplied by the same
       constant, so the solution is as accurate as without it.
   * - ``mu_factor_fast``
     - ``0.2``
     - Factor of the barrier parameter after good progress, with the equalities satisfied and a
       small gradient.
   * - ``mu_factor_slow``
     - ``0.95``
     - Factor of the barrier parameter after good progress with a large gradient.
   * - ``min_step``
     - ``1e-7``
     - Smallest step of the line search, below which the search direction has failed.
   * - ``max_step``
     - ``1.0``
     - Largest step of the line search; set it below 1 only for very poorly scaled problems.
   * - ``same_step``
     - ``True``
     - Take the same step for the primal and the dual variables. With ``False``, each takes its
       own. It saves a few Newton steps on some problems but fails on others that the same step
       solves; try it only when the default converges slowly
       (:ref:`the measurements <measurements-coupled>`).
   * - ``line_search``
     - ``None`` (``"distance"`` in ``tc.equilibrium`` and ``tc.minmax``)
     - How the length of a step is chosen: ``"distance"``, the longest that keeps the inequalities, or
       ``"filter"``, as Ipopt, one that also improves the cost or the equalities. By default,
       ``tc.optimize`` takes the filter, unless it recognizes the problem as convex or the filter
       cannot be used; the second is only
       in ``tc.optimize`` (:ref:`what it does and needs <optimization-filter>`).
   * - ``affine_step``
     - ``None`` (``False`` in ``tc.equilibrium`` and ``tc.minmax``)
     - When ``True``, each iteration first computes the *affine step*, along the Newton direction
       with :math:`\mu = 0`, without taking it, sets :math:`\mu` from the duality gap it would reach, and then steps
       along a corrected direction (Mehrotra's predictor-corrector method). It usually saves
       Newton steps, but fails on some nonconvex problems that are solved without it.
       With ``None``, it is ``True`` only where the problem is known to be convex
       (:ref:`its effect <optimization-affine-step>`).
   * - ``affine_exponent``
     - ``3``
     - With ``affine_step=True``: the exponent, 2 or 3, of the ratio of the gaps after and before
       the affine step that sets :math:`\mu` (TensCalc's ``delta``).
   * - ``weight_correction``
     - ``True``
     - With ``affine_step=True``, multiply Mehrotra's correction by the length of the affine
       step: the whole correction is exact only for a full step, and overshoots after short affine
       steps. Not in TensCalc. It also makes the search
       of the affine step finer. ``False`` in ``tc.equilibrium``. The whole correction
       fails on several problems that the weighted one solves
       (:ref:`the measurements <measurements-weight>`).
   * - ``affine_gradient_condition``
     - ``False``
     - With ``affine_step=True``, set :math:`\mu` from the affine step only when the gradient is
       small too. Not in TensCalc. It takes more Newton steps on many problems, and fails some that
       ``weight_correction`` solves, such as 8 of 95 solves of the unicycle MPC. On 200 small nonconvex
       programs, the affine step with neither option solved 158, with this one 198, and with
       ``weight_correction`` all 200.
   * - ``regularization``
     - ``"inertia_refinement"`` (``"none"`` in ``tc.equilibrium``)
     - Keeps each step computable and pointing downhill, by adding small numbers to the diagonal of
       the :term:`Newton matrix`: a multiple of the identity for the Hessian and one for the
       equalities. ``"none"`` adds none, and fails when the matrix then has a zero pivot; ``"fixed"``
       keeps their initial values (the argument ``initial_regularization`` of ``solve``); the other
       three adjust them while solving. With
       ``"inertia_refinement"``, each has its own purpose: the Hessian's multiple is there only to
       reach a minimum instead of a maximum or a saddle, decided from the :term:`inertia` of the
       Newton matrix, which looks at all directions; and the equalities' only to keep the direction
       accurate, together with ``refinement_steps``. With ``"curvature"``, TensCalc's default, both grow
       when the cost curves down along the Newton direction, and also when the direction is
       inaccurate; ``"inertia"`` is the same with the inertia. On 200 small nonconvex programs,
       ``"inertia_refinement"`` ended at a local minimum on all, ``"inertia"`` on 151 and
       ``"curvature"`` on 57. On convex problems the three find the same
       solutions, and on those recognized as such (`Convex problems`_) each step takes about as long
       with either; elsewhere, ``"curvature"`` can save up to 30% of the time of each step.
       ``tc.equilibrium`` takes only ``"none"``, and ``tc.minmax`` all but ``"curvature"``. On
       320 small random games, ``"inertia_refinement"`` solved all and ``"fixed"`` 274, which fails
       on nonconvex costs. On the min-max MPC-MHE examples, where both solve every problem of the
       closed loops, ``"fixed"`` takes 0.4 to 0.6 times the time per Newton step, so it is worth
       trying in a controller that must be fast; ``"inertia"`` took 4 times as many steps on one of
       them.
   * - ``check_inertia``
     - ``True``
     - At the exit, check the :term:`second-order conditions` from the inertia of the Newton matrix, and
       return ``WRONG_INERTIA`` when they fail (see `Second-order conditions`_; ``False`` for the
       equilibrium solver, which has no such check).
   * - ``regularization_tolerance``
     - ``1e-6``
     - The solver only stops once the multiple added to the Hessian is below this value.
   * - ``regularization_tolerance_max``
     - ``1e-6``
     - Only in ``tc.minmax``: the same for the multiple of the maximizer's Hessian.
   * - ``repel_wrong_inertia``
     - ``False``
     - Only in ``tc.minmax``, with ``regularization="inertia_refinement"``, its default: push the iterates away from a stationary point that
       is not a local min-max, where they could otherwise stay until ``max_iter``. The solver never
       reports such a point as a solution, with or without this option. It costs a few more
       factorizations in some steps, and found no more solutions in our tests: try it when a min-max
       solve ends with ``MAX_ITERATIONS`` and the multiples did not shrink. Not in TensCalc.
   * - ``refinement_steps``, ``refinement_tolerance``
     - ``2``, ``1e-8``
     - With ``regularization="inertia_refinement"``: correct the Newton direction at most this number of
       times, and only while its relative error is above the tolerance.
   * - ``relative_direction_error``
     - ``False`` (``True`` in ``tc.minmax``)
     - Judge the accuracy of each Newton direction relative to the sizes of the terms of the
       Newton system, instead of in absolute terms; when the direction is inaccurate, the
       solver raises the multiples of the identity (with ``regularization="curvature"`` or
       ``"inertia"``; the default rule does not use this option). With ``True``, that test no longer depends on
       the units of the variables and constraints. Not in TensCalc. On the examples, it solved 2
       of 10 minimum-volume ellipsoids that ``"curvature"`` alone fails and changed nothing else, at up to
       1.2 times the time per Newton step.
   * - ``factorization``
     - ``"ldl"``
     - How each step solves the :term:`Newton system <Newton matrix>`. ``"ldl"`` uses the symmetry
       of the matrix. ``"lu"``, for experts, also finds its :term:`pivots <pivot>` where the diagonal
       is 0, so it solves some problems without multiples of the identity, such as a linear cost with
       as many equalities as variables. LU does not give the :term:`inertia`: it needs
       ``check_inertia=False`` and ``regularization`` ``"none"``, ``"fixed"`` or (in ``tc.optimize``)
       ``"curvature"``, and the solver can then stop at a maximum or a saddle point of a problem that
       is not convex. On the C backends, see also ``lu_pivot_threshold`` and ``typical_instance`` in
       `Nash equilibria`_. ``tc.equilibrium`` has its own values.
   * - ``lu_refinement_tolerance``
     - ``1e-8``
     - With ``factorization="lu"``: refine a direction only while its error, relative to the right-hand
       side of the Newton system, is above this value (at most ``lu_refinement_steps`` times).
   * - ``convexity``
     - ``"detect"``
     - Whether to leave out the checks that only nonconvex problems need. With ``"detect"``, the
       solver generator tries to prove that the problem is :term:`convex`; with ``"assume"``, it
       takes your word for it; with ``"ignore"``, it always keeps the checks (see
       `Convex problems`_). Only for ``tc.optimize``; not in TensCalc.

By default (``scale_inequalities=True``), the solver multiplies each inequality by a constant so
that it starts at :math:`1 \ge 0`, and with ``scale_cost`` it multiplies the cost by a constant
too. The scaling does not change the outputs: the dual variables, ``mu_`` and the derivatives of the
Lagrangian are those of the problem as written, whose dual variables satisfy
:math:`\nabla f + \nabla G' \nu - \nabla F' \lambda = 0`. Only the Newton system (the special variables ``Hess_``,
``dHess_``, ``lHess_``, ``b_``, ``dx_``, see `Special variables in the outputs`_) is that of the scaled problem the solver works on.

Options of the code generation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

How the code is generated and compiled: they change the build time, the size of the code and the
time per Newton step, not the steps the solver takes (except, by rounding, the rewrite rules and
``precision``). This table can be skipped on a first read.

.. list-table::
   :header-rows: 1
   :widths: 2 1 5

   * - Option
     - Default
     - Description
   * - ``c_max_operands_per_function``, ``c_max_operands_for_o1``, ``c_min_instructions_for_loop``
     - see the class
     - C backends only: how the C code is split into functions, which functions are compiled with
       ``-O1`` rather than ``-O0``, and how long a run of similar instructions must be to become a
       loop (TensCalc's ``maxInstructionsPerFunction`` and ``minInstructions4loop``).
   * - ``c_flags``
     - ``None``
     - C backends only: the compiler's optimization flags, such as ``("-O3",)`` or ``("-Os",)``
       (TensCalc's ``compilerOptimization``); ``None`` gives ``-O1`` (``-O1 -funroll-loops`` on
       ``"c-blocks"``, except with MSVC), or ``-O0`` above ``c_max_operands_for_o1`` operands.
   * - ``c_reuse_memory``, ``c_share_local_memory``
     - ``True``, ``True``
     - Backend ``"c"`` only: the values local to a dependency group share memory slots
       (TensCalc's ``reuseMemory``), and the local values of all groups share one region of slots
       (TensCalc's ``reuseLocalMemory``): 10 to 24% fewer slots on the benchmarks than within
       groups only. The values are the same bit for bit; ``False`` gives more memory, and a little
       shorter code on some problems (a run of instructions that mixes local values and others can
       lose its loop).
   * - ``c_unroll_loops``
     - ``None``
     - Backend ``"c-blocks"`` only: the generator unrolls the innermost loops by this factor, with
       the same values. ``None`` unrolls by 8 with MSVC's default flags, which have no
       ``-funroll-loops`` (the other compilers get that flag), and not otherwise. With clang's
       ``-O1`` alone, unrolling by 8 recovers a third to all of what ``-funroll-loops`` gains.
   * - ``c_ldl_ordering``
     - ``"stages"``
     - C backends only: the ordering of the LDL factorization of the Newton matrix. ``"stages"``
       orders and factors it :term:`stage` by stage on ``"c-blocks"`` when the matrix has stages (the repeated blocks, one per time step, of MPC and :term:`MHE` problems; and so
       the LU of the equilibrium solver), and by minimum degree elsewhere and on ``"c"``;
       ``"minimum_degree"`` (SuperLU's) and ``"grouped"`` (a minimum degree on groups of rows that
       repeats stage by stage) choose an ordering for every case.
   * - ``rewrite_rules``
     - all but ``"as_products"``
     - The rules that add alternative forms of the expressions before code generation, by name;
       the cheapest form, by a count of operations, is then chosen. The structure that holds all
       the equivalent forms at once, sharing their common parts, is an :term:`e-graph`
       (:mod:`pytenscalc.codegen.core.rewrites`); most problems can keep these options at their
       defaults. ``sink_slices`` computes once the entries that
       entry-by-entry functions of overlapping slices of one tensor share; the others work on
       slices of slices, of concatenations and of sums, and merge, split and distribute products and factor
       sums, which can change the values by rounding; ``as_products`` (diagonal matrices and transposes as
       products) is off, since it makes some computations larger. On 24 problems, these defaults made each
       Newton step 1% faster on average, and 2.1 times on a least squares over a matrix, for under 0.7 s more
       to build. ``()`` uses the expressions as written, and so do problems whose expressions have more
       than 1000 nodes (formulas written term by term, not with tensors), which would take minutes.
   * - ``rewrite_rounds``
     - ``2``
     - The most rounds of those rules: with more, a rule applies to the forms that other rules
       added. The rules of a round already see the forms the rules before them added (one round of
       ``merge_products`` and ``split_products`` reorders a product of three factors); the
       rounds stop early when one adds nothing (the e-graph is saturated) or when the e-graph
       holds 10 times the nodes of the expressions, plus 1000. The attribute ``code_statistics`` of the
       solver's class (see `Timing and the choice of backend`_) says, under
       ``["graph"]["rewrites"]``, how many rounds ran, why they stopped and which round found
       the chosen forms.
   * - ``rewrite_objective``
     - ``"estimated_operations"``
     - What the choice among those forms minimizes. Three estimates, made before any code
       exists: ``"estimated_operations"`` (arithmetic operations), ``"estimated_memory"`` (entries
       stored) and ``"estimated_code_size"`` (nodes of the graph). They can disagree: a form with
       fewer operations can need more memory. For speed, keep the default: on 26 problems, the two
       others took 0.93 to 1.16 times its time per Newton step on 22, and 3.5 to 14 times on four.
       ``"measured_memory"`` and ``"measured_code_size"`` instead generate the code with each
       estimate and keep the one with the fewest memory slots (entries on the Python backends) or
       the shortest source, at the price of three more code generations;
       ``code_statistics["rewrite_choice"]`` gives the numbers.
   * - ``precision``
     - ``"double"``
     - The number format of the generated computations: ``"double"`` (64-bit floating point,
       about 16 significant digits), ``"single"`` (32-bit, about 7 digits; ``float`` in C and
       float32 arrays in Python) or ``"mixed"``. Single precision halves the memory of the
       values; it rounds every result more coarsely, so the solver may take other steps, reach
       its tolerances less often, or fail where double succeeds: compare with double before
       relying on it, and loosen ``gradient_tolerance``, ``equalities_tolerance`` and
       ``gap_tolerance`` if it stops short of them. The solver's own bookkeeping (the
       barrier parameter, the gap, the norms and its tests) stays in double, and the class takes
       and returns float64 arrays either way. With ``"mixed"``, only the most costly part of each
       iteration, the factorization of the Newton matrix and the solves with it, is in single
       precision, so the solver can reach tolerances that ``"single"`` does not. It suits
       ``tc.optimize`` best with ``regularization="inertia_refinement"``, and ``tc.minmax`` with ``"fixed"``. On
       the processor tried it is at most 1.25 times faster than double, and problems that need
       the most accuracy still fail. With ``"single"`` and ``"mixed"``, the initial multiples of
       the identity are ``1e-6`` instead of ``1e-9``.

TensCalc's options that are not listed here are in :doc:`../tenscalc-users`.

Special variables in the outputs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The outputs may use variables with the following names, which the solver replaces by its own
values at the last iterate. Create each with ``tc.variable`` and the right shape. The first two are
the ones most users need; the others serve to inspect the method.

``lambda1_``, ``lambda2_``, ...
   Dual variables of the inequality constraints, in the order in which the inequalities appear in
   ``constraints``, with the shapes of the constraints.

``nu1_``, ``nu2_``, ...
   Dual variables of the equality constraints, in the same way.

``slack1_``, ``slack2_``, ...
   With ``slack_inequalities=True``, the slack variables of the inequality constraints, in the same way.

``Lambda1_``, ``Lambda2_``, ...
   Dual matrices of the matrix inequalities, in the same way, with the shapes of the matrices
   (symmetric, positive definite, :math:`\mu M^{-1}` on the central path, with :math:`M` the matrix
   that the inequality keeps positive definite).

``u_``, ``F_``, ``G_``, ``lambda_``, ``nu_``
   The vectors with all the primal variables, all the inequalities, all the equalities, and their
   dual variables, stacked.

``mu_``
   The barrier parameter.

``Hess_``, ``dHess_``, ``lHess_``
   The Newton matrix, and the D and L factors of its LDL factorization (of the scaled problem, see
   `Options`_); the factors do not exist with ``factorization="lu"``.

``Lf_u_``, ``Lf_uu_``
   The gradient and the Hessian of the Lagrangian with respect to :math:`u`. TensCalc's guide calls
   the gradient ``Grad_``, a name that does not exist in either package.

``b_``, ``dx_``
   The right-hand side and the solution of the last Newton system (of the scaled problem).

``addEye2HessianU_``, ``addEye2HessianEq_``
   The multiples of the identity added to the Hessian and to the block of the equalities.

The solver recognizes a special variable by its name, so it is created like any other variable:

.. code-block:: python

   nu1_ = tc.variable("nu1_")  # the equality sum(x) == 1 is a scalar
   lambda1_ = tc.variable("lambda1_", 3)  # the inequality x >= 0 has the shape of x

   ProjectionDuals = tc.optimize(
       objective=J,
       variables=[x],
       constraints=[tc.sum(x) == 1, x >= 0],
       parameters=[c],
       outputs={"x": x, "nu": nu1_, "lambda": lambda1_},
       options=tc.OptimizeOptions(verbose_level=0),
       classname="ProjectionDuals",
   )
   solver = ProjectionDuals()
   solver.set(c=np.array([0.8, 0.6, -0.5]), x=np.full(3, 1 / 3))
   solver.solve()
   outputs = solver.get_outputs()
   print(round(float(outputs["nu"]), 4))  # 0.4
   print(np.round(outputs["lambda"], 4))  # [0.  0.  1.4]

Only the inequality :math:`x_3 \ge 0`, which is active at the solution (it holds with equality),
has a nonzero dual variable.

.. _optimization-second-order:

Second-order conditions
~~~~~~~~~~~~~~~~~~~~~~~

In short: when it stops, the solver checks that the cost curves upward around the point; if not,
the reason is ``WRONG_INERTIA``, the point is a saddle or a maximum, and another start is needed.
The rest of this section gives the details.

The first-order conditions are the constrained counterpart of :math:`f'(x) = 0`, and the
second-order conditions that of :math:`f''(x) > 0`: in every direction in which the variables can
move without breaking the active constraints, the cost curves upward.

The solver stops at a point that satisfies the first-order conditions. On a nonconvex problem such a
point can be a saddle point or a maximum, not a minimum, and the first-order conditions alone do not
tell them apart. The adjustment of the multiples of the identity added to the Hessian steers the
optimization solver toward local minima, and the min-max solver toward local min-max points (see
`The method`_), but not when they are built with ``regularization="fixed"``. With
``check_inertia=True``, the default of :func:`~pytenscalc.solvers.optimize_solver.optimize` and
:func:`~pytenscalc.solvers.minmax_solver.minmax`, the solver also checks the second-order conditions when
it exits (unless the problem was proved convex, see `Convex problems`_): the Hessian of the Lagrangian must be positive definite on the directions that keep the
active constraints (for a min-max, also negative definite in the maximizer's variables). It reads
them from the *inertia* of the last factorization of the Newton matrix: the numbers of positive and
negative entries of the diagonal factor :math:`D` of its LDL factorization, which equal the numbers
of positive and negative eigenvalues of the matrix. The check adds 2 to 13% to the generated code.
With the default ``regularization``, it works whatever the scales of the cost and of
the constraints, and takes more factorizations (up to three, or six with inequalities) only when the
last one has the wrong inertia; so does ``"fixed"`` in ``tc.minmax``. With the other rules, it reads the last factorization. Entries of :math:`D` within :math:`10^{-9}` times the largest entry of the Newton matrix (for a min-max, of its
rows of the primal variables) then count as neither positive nor negative, so the flat directions of
convex problems pass; those that come from an equality, recognized by the huge entry of the
opposite sign that each creates, do count. When the factorization itself fails (a zero pivot), the
check cannot tell, and the solver says so in its printed summary instead of returning
``WRONG_INERTIA``. When the check fails, the reason is ``WRONG_INERTIA``
instead of ``SUCCESS``, and the summary printed by the solver names the function that shows
the directions of wrong curvature, :func:`~pytenscalc.debugging.second_order.second_order_directions`
(an example is in :doc:`debugging`).

The check is local: a point that passes it is a local minimum (for a min-max, a local min-max point),
not necessarily a global one. In the example ``examples/disturbance_attenuation.py``, the min-max
solution does not satisfy the first-order conditions in one region of the initial states, and there
the check rejects the points where the solver stops; the example also compares each solution with the
global maximum of the maximizer's problem, which the check cannot do. Starting the solver from
several points, as that example does, is the usual remedy.

Convex problems
---------------

Some problems, called :term:`convex`, have a single valley: any minimum the solver finds is the best
one, whatever the start. pyTensCalc tries to recognize them by itself, and then makes a faster solver.
You need to do nothing; if a parameter can never be negative (a weight, for example), saying so helps
the recognition (below). The result is printed when the solver is built; it is also in the attribute
``convexity`` of the solver's class, in ``solver.get_parameters()["convexity"]`` and in
``result.as_dict()["convex"]``: ``True`` means convex, ``False`` not proved, which does not mean that the
problem is nonconvex.

In detail: in a convex problem, every point that satisfies the first-order conditions is a global
minimum, so the solver needs no second-order conditions. When :func:`tc.optimize
<pytenscalc.solvers.optimize_solver.optimize>` generates a solver, it tries to prove that the
problem is convex, with the rules that CVXPY uses (*disciplined convex programming*): from the sign
and the curvature of each operation, they find those of the whole expression. If it succeeds, the
solver leaves out the check at the exit (`Second-order conditions`_) and the test, at each step, that
it is heading to a minimum (the :term:`inertia`), and, with inequalities, takes the
:term:`affine step` unless told otherwise (:ref:`its effect <optimization-affine-step>`). On the benchmarks tried, leaving out the inertia makes each Newton step 1.1 to 1.3 times faster and the code up to 19%
smaller; the solution is the same.

A weight whose value is not known when the code is generated may be negative, which would make a
convex cost concave. Declare that a parameter is nonnegative with ``nonneg=True``;
``solver.set`` then refuses negative values:

.. code-block:: python

   z = tc.variable("z", 3)
   target = tc.variable("target", 3)
   weight = tc.variable("weight", nonneg=True)
   Shrink = tc.optimize(
       objective=tc.sum_squares(z - target) + weight * tc.sum_squares(z),
       variables=[z],
       constraints=[z >= 0],
       parameters=[target, weight],
       options=tc.OptimizeOptions(verbose_level=0),
       classname="Shrink",
   )
   print(Shrink.convexity.convex)  # True

The attribute ``convexity`` of the class tells whether the proof succeeded and, if not, why:

.. code-block:: python

   gain = tc.variable("gain")
   Shrink2 = tc.optimize(
       objective=tc.sum_squares(z - target) + gain * tc.sum_squares(z),
       variables=[z],
       constraints=[z >= 0],
       parameters=[target, gain],
       options=tc.OptimizeOptions(verbose_level=0),
       classname="Shrink2",
   )
   print(Shrink2.convexity.reasons)
   # ['weights of unknown sign; if nonnegative, declare them with nonneg=True: gain']

A sum of squares divided by a variable, ``tc.quad_over_lin(z, t)``, is convex only where ``t`` is
positive, so the rules accept it when the inequalities of the problem say so: add ``t >= 0``.

The rules can miss a convex problem, never the opposite: for example, they do not know that ``z @ Q
@ z`` is convex when ``Q`` is a parameter. The solver then keeps its checks, and works as well. If
you know that the problem is convex, ``convexity="assume"`` leaves them out; if you are wrong, the
solver can report a saddle point or a maximum as a solution.

Writing problems for the solver
-------------------------------

The same problem can be written in ways the solver handles very differently. This section answers
three questions: what to do when you cannot find a start inside the inequalities; how to write absolute
values, norms and maxima, whose sharp corners can keep the solver from converging; and what the
warnings printed when a solver is built mean (usually, that a variable or constraint was forgotten or
written twice).

.. _optimization-slack-start:

Starting outside the inequalities
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The initial value must satisfy every inequality strictly, but the equalities need not hold at the
start. So an inequality can be moved onto a new variable, a slack variable, tied to the original
expression by an equality. The option ``slack_inequalities=True`` of ``tc.optimize`` does it for every
inequality, and chooses the start of the new variables. The projection of a point on the simplex, the
example above, then starts from a point with an entry on the boundary, from which the first
formulation stops at once:

.. code-block:: python

   ProjectionAnyStart = tc.optimize(
       objective=J,
       variables=[x],
       constraints=[tc.sum(x) == 1, x >= 0],
       parameters=[c],
       outputs={"x": x, "J": J},
       options=tc.OptimizeOptions(slack_inequalities=True, verbose_level=0),
       backend="python",
       classname="ProjectionAnyStart",
   )

   solver = ProjectionAnyStart()
   solver.set(c=np.array([0.8, 0.6, -0.5]))
   solver.set(x=np.array([0.5, 0.5, 0.0]))  # the last entry on the boundary of x >= 0
   result = solver.solve(mu0=1.0, max_iter=50)
   print(result.success, result.iterations)  # True 4
   print(np.round(solver.get_outputs()["x"], 4))  # [0.6 0.4 0. ]

The price is a larger Newton matrix, with one more variable and one more equality per entry of the
inequalities, and the start can be farther from the solution, so the solver may need more iterations.
Three more things to know:

- the inequalities hold only at the solution, up to ``equalities_tolerance``, and not at each
  iteration. If the cost has, for example, the logarithm of a quantity that an inequality keeps
  positive, that quantity must still be positive at the start, and stay so;
- a curved inequality, such as :math:`\|y\|_2^2 \le 1`, becomes a curved equality, so a convex problem
  is no longer treated as one (:ref:`why it matters <optimization-affine-step>`). With
  ``convexity="assume"``, a curved inequality is therefore an error, explained below;
- matrix inequalities do not change: the start must still satisfy them.

To do it by hand, for some of the inequalities only, or to choose the start of the slacks, replace the
inequality :math:`F(x) > 0` by

.. math::

   s > 0, \qquad F(x) = s,

and only :math:`s` must start inside its inequality. Start :math:`s` at :math:`F(x)`, the value it
will take, wherever that is positive, so that the equality already holds there; elsewhere, where
:math:`x` starts on the boundary or outside, any positive value will do (the option takes 0.01). In
the same example, the slack ``s`` takes over the inequality :math:`x \ge 0`:

.. code-block:: python

   s = tc.variable("s", 3)  # slack of x >= 0

   ProjectionSlack = tc.optimize(
       objective=J,
       variables=[x, s],
       constraints=[tc.sum(x) == 1, x == s, s >= 0],
       parameters=[c],
       outputs={"x": x, "J": J},
       options=tc.OptimizeOptions(verbose_level=0),
       backend="python",
       classname="ProjectionSlack",
   )

   solver = ProjectionSlack()
   solver.set(c=np.array([0.8, 0.6, -0.5]))
   x0 = np.array([0.5, 0.5, 0.0])  # the last entry on the boundary of x >= 0
   solver.set(x=x0)
   solver.set(s=np.where(x0 > 0, x0, 0.1))  # s = x where x > 0, else a positive value
   result = solver.solve(mu0=1.0, max_iter=50)
   print(result.success, result.iterations)  # True 4
   print(np.round(solver.get_outputs()["x"], 4))  # [0.6 0.4 0. ]

The same works for a nonlinear inequality, such as :math:`\|y\|_2^2 \le 1`, written as
``1 - tc.sum(y * y) == t`` and ``t >= 0`` with a scalar slack ``t``.

**Slacks and** ``convexity="assume"``. This option tells the solver that the problem is
:term:`convex`, so that it leaves out its checks. With ``slack_inequalities=True``, it is accepted only
when every inequality is linear in the variables, as bounds are: a linear inequality becomes a
linear equality, and the problem stays convex. A curved inequality becomes a curved equality. The set
of points that satisfy it is a curved surface, not a convex set, and until the solver converges the
:term:`dual variable` of that equality can have either sign, so that the solver can see a valley where
there is a ridge, with no check to notice it. The solver generator then stops with an error, which
gives the numbers of the inequalities that it did not recognize as linear. There are two ways out:

- leave out ``convexity="assume"``: the solver keeps its checks, at the price of a longer iteration;
- add the slacks by hand, as above, to the linear inequalities only, and keep each curved inequality as
  it is. The start must then be strictly inside the curved ones, but not the linear ones, and the problem
  stays convex. This is also the way out when a linear inequality is not recognized as such.

Nothing prevents you from adding a slack to a curved inequality by hand and still writing
``convexity="assume"``; the solver takes your word for it, and can then fail to converge or stop at a
point that is not a minimum.

.. _optimization-smoothness:

Avoiding lack of smoothness
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The solver uses the first and second derivatives of the cost and constraints (Newton's method fits a
quadratic to them at each iterate). At a kink, such as :math:`|x|` at 0, these derivatives jump or
do not exist, and the iterates can oscillate around the kink instead of converging. Norms have
kinks:

- the 2-norm is not differentiable at the origin, because of the square root;
- the 1-norm is not differentiable where an entry is zero, because of the absolute value;
- the infinity norm is not differentiable where two or more entries have the same largest absolute
  value, because of the maximum.

For an optimization, this is a problem when the optimum lies where the norm is not differentiable,
which is almost always the case for the 1-norm and the infinity norm. Slack variables and
constraints make the problem smooth, without losing convexity:

- a minimization with a 2-norm,

  .. math::

     \min \bigl\{ \|x\|_2 + f(x) : x \in \mathbb{R}^n, F(x) \ge 0, G(x) = 0 \bigr\},

  becomes

  .. math::

     \min \bigl\{ v + f(x) : v \in \mathbb{R}, x \in \mathbb{R}^n, v > 0, v \ge \|x\|_2^2 / v,
     F(x) \ge 0, G(x) = 0 \bigr\},

  with the constraints ``v >= 0`` and ``tc.quad_over_lin(x, v) <= v``. The form
  :math:`v^2 \ge \|x\|_2^2` has the same solutions, but pyTensCalc does not recognize it as convex;

- a minimization with a 1-norm,

  .. math::

     \min \bigl\{ \|x\|_1 + f(x) : x \in \mathbb{R}^n, F(x) \ge 0, G(x) = 0 \bigr\},

  becomes

  .. math::

     \min \Bigl\{ \sum_i v_i + f(x) : x, v \in \mathbb{R}^n, -v \le x \le v,
     F(x) \ge 0, G(x) = 0 \Bigr\};

- a minimization with an infinity norm,

  .. math::

     \min \bigl\{ \|x\|_\infty + f(x) : x \in \mathbb{R}^n, F(x) \ge 0, G(x) = 0 \bigr\},

  becomes

  .. math::

     \min \bigl\{ v + f(x) : v \in \mathbb{R}, x \in \mathbb{R}^n, -v \le x \le v,
     F(x) \ge 0, G(x) = 0 \bigr\}.

The new problems have the same solutions: at the optimum of the second one, for example,
:math:`v_i = |x_i|`, since a larger :math:`v_i` would only raise the cost, and the constraints
:math:`-v_i \le x_i \le v_i` keep it from being smaller. In pyTensCalc, the slack variables are
ordinary variables and the constraints are written with the comparison operators; for the 1-norm
and the infinity norm of a vector :math:`z`:

.. code-block:: python

   z = tc.variable("z", 2)
   v = tc.variable("v", 2)  # slack variables of the 1-norm
   cost1 = tc.sum(v)  # in place of tc.norm1(z)
   constraints1 = [z <= v, -v <= z]

   w = tc.variable("w")  # slack variable of the infinity norm, a scalar
   cost_inf = w  # in place of tc.norminf(z)
   constraints_inf = [z <= w, -w <= z]

.. _optimization-structure-warnings:

Warnings about the structure of a problem
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When it generates a solver, :func:`~pytenscalc.solvers.optimize_solver.optimize` (as
:func:`~pytenscalc.solvers.equilibrium_solver.equilibrium` and :func:`~pytenscalc.solvers.minmax_solver.minmax`)
looks at which entries of the variables each cost term and each constraint involves, and warns
about three kinds of problems, naming the entries of the variables and of the constraints as you
wrote them (``x1[1, 29]``, ``the equality constraints[0] at [1, 29]``):

- :class:`~pytenscalc.solvers.structure.StructureWarning`: the solve may fail, because something in
  the problem is missing or repeated: a variable that nothing uses, or the same equality written
  twice. Look at the entries it names; often one was forgotten in the cost or a constraint. In
  detail (skip this if the names were enough): an entry that appears in neither the cost nor any constraint, an equality that depends on no variable,
  equalities that are linearly dependent, or more generally a Newton matrix singular for every
  value: the Newton matrix is then singular. An entry that appears only in the one equality that
  defines it, which nothing else needs, is *removable*: the problem is well posed, but a :term:`pivot`
  order (the order in which the :term:`factorization` eliminates the rows, see
  :ref:`operations-linear-systems`) fixed from the :term:`sparsity pattern` (the C :term:`backends <backend>`' LDL) may meet a zero pivot. The checks
  then go on without the removable entries and their equalities: an entry used only by those
  equalities is not determined by the problem. When the pivot order of the LDL, fixed from the
  sparsity pattern, does meet a pivot that vanishes for random values of the entries, the build
  moves it later and warns with :class:`~pytenscalc.codegen.core.orderings.VanishingPivotWarning`.
- :class:`~pytenscalc.solvers.structure.DecoupledWarning`: harmless to the solver, but often a
  modelling slip. Every cost term and constraint of the entry involves no other entry, so its
  value is set by its own terms and affects nothing else: a control at the end of a :term:`horizon` whose
  effect no cost sees, for example. A problem whose entries are all decoupled (a separable
  problem) gets no warning.
- :class:`~pytenscalc.solvers.structure.DomainWarning`: a function may be asked for a value that
  does not exist, such as the logarithm or the square root of a negative number, and the solve then
  stops with the exit reason ``NAN``. The solver keeps the inequalities satisfied at every step,
  but the equalities hold only at the solution, so only an inequality protects the argument of the
  function. The warning names each argument that no inequality is found to keep positive:

  .. code-block:: python

     p = tc.variable("p", 3)
     entropy = -tc.sum(p * tc.log(p))
     tc.optimize(-entropy, [p], [tc.sum(p) == 1])  # warns about p
     tc.optimize(-entropy, [p], [tc.sum(p) == 1, p >= 0])  # does not

  The build finds the range of each argument from those of the variables, so it also warns about
  some arguments that are always positive, such as ``1 + 2 * a * (a - b) + b**2``. For those, say
  that the argument is nonnegative, which prevents the warning and changes nothing else:
  ``tc.sqrt(1 + 2 * a * (a - b) + b**2, nonneg=True)``. The build does not look at divisions, nor
  at arguments that depend only on parameters. With ``line_search="filter"``, the default on nonconvex
  problems, a step that leaves the domain is shortened, so the solve may succeed in spite of the warning.

A removable entry often marks a horizon one step too long (see `Issues met with MPC and MHE`_).

The checks run when the code is generated, not when a solver is loaded from the cache. They are
Python warnings, which ``warnings.filterwarnings`` can silence or turn into errors:

.. code-block:: python

   import warnings

   warnings.filterwarnings("error", category=tc.StructureWarning)  # stop the build
   warnings.filterwarnings("ignore", category=tc.DecoupledWarning)

.. _optimization-mpc:

Model predictive control and moving horizon estimation
------------------------------------------------------

In model predictive control (:term:`MPC`), a controller solves at every sampling time an optimization over
the next samples of a trajectory, applies the first control, and solves again at the next sample
with the new measurement. In moving horizon estimation (:term:`MHE`), an estimator solves an optimization
over the last samples, to find the state and disturbances that best explain the measurements. Both
solve the same problem many times with new data, which is what the generated solvers are for (see
`Repeated solves`_).

Time series
~~~~~~~~~~~

A trajectory is a *time series*, a matrix with one time per column: ``x[:, k]`` is the state at
the time :math:`t_k`. The module :mod:`pytenscalc.timeseries`, imported as
``from pytenscalc import timeseries as ts``, holds TensCalc's functions of time series, with the
names of TensCalc without its prefix ``ts`` (TensCalc's ``tsIntegral`` is ``ts.integral``) and,
where numpy or SciPy has the same operation, its name as an alias. The times are given by a
sampling time (a scalar: :math:`t_k = k\,T_s`) or by a vector with one time per column:

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Function
     - Alias
     - Result
   * - ``ts.integral(x, Ts)``
     - ``trapezoid``
     - integral by the trapezoidal rule, without the last dimension of ``x``
   * - ``ts.derivative(x, Ts)``
     - ``gradient``
     - time derivative, taking the series piecewise quadratic (as numpy's ``gradient`` with
       ``edge_order=2``)
   * - ``ts.derivative2(x, Ts)``
     -
     - second time derivative (constant sampling time)
   * - ``ts.integrate(x, x0, Ts, method)``
     - ``cumulative_trapezoid`` (with ``method="trapezoidal"``)
     - running integral from ``x0``, by forward Euler (the default) or the trapezoidal rule; a
       product by a triangular matrix, so its cost grows as the square of the number of times
   * - ``ts.dot(x1, x2)``, ``ts.cross(x1, x2)``
     -
     - dot and cross products, time by time
   * - ``ts.qdot(q1, q2)``, ``ts.qdot_star(q1, q2)``
     -
     - products of quaternions (4 rows, or 3 for a pure quaternion), ``q1 q2`` and ``q1* q2``
   * - ``ts.rotation(q, x)``, ``ts.rotation_t(q, x)``
     -
     - rotation of 3-vectors by unit quaternions, ``R x`` and ``R' x``
   * - ``ts.step(f, method)``, ``ts.ode(x, f, Ts, ...)``
     -
     - discretized dynamics, below

``ts.gradient``, the derivative in time, is not ``tc.gradient``, the derivative with respect to a
variable.

Dynamics as equality constraints
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The states over the :term:`horizon` are variables, and the dynamics :math:`\dot x = f(x, u)` are equality
constraints between consecutive columns. With the controls held constant between samples
(zero-order hold, as a digital controller applies them) and the forward Euler rule, the constraint
is one line. Here ``x`` holds the states, a position and a velocity, with one column per time; ``u``
holds the control, a force, with one column fewer; and ``Ts`` is the sampling time:

.. code-block:: python
   :class: no-test

   def f(state, control):  # the vector field, one time per column
       return tc.vstack([state[1, :], control[0, :]])

   dynamics = [x[:, 1:] == x[:, :-1] + Ts * f(x[:, :-1], u)]

``ts.step(f, method)`` gives the right-hand side of one step of another method, in the same form
(as CasADi's ``simpleRK``); ``ts.ode`` gives the constraints over the whole trajectory (TensCalc's
``tsODE``), and also takes inputs that vary continuously between samples (``u_continuous``) and
the times (``with_time=True``):

.. code-block:: python
   :class: no-test

   F = ts.step(f, method="rk4")
   dynamics = [x[:, 1:] == F(x[:, :-1], u, Ts)]

   F = ts.step(f, method="trapezoidal")  # implicit: the end of the step is given too
   dynamics = [x[:, 1:] == F(x[:, :-1], u, Ts, x_next=x[:, 1:])]

   dynamics = [ts.ode(x, f, Ts, u_zoh=u, method="forward_euler")]  # the first line above

The methods are ``"forward_euler"`` (the default), ``"backward_euler"``, ``"mid_point"`` (the
implicit mid-point rule), ``"trapezoidal"`` and ``"rk4"`` (Runge-Kutta of order 4). The implicit
ones evaluate ``f`` at the end of the step too, and ``"rk4"`` evaluates it four times per step,
which makes the generated code larger.

An MPC controller
~~~~~~~~~~~~~~~~~

The controller brings a unit mass, which starts at position 1 at rest, to the origin, with a force
:math:`u` between -1 and 1 (a *double integrator*: the force changes the velocity, and the velocity
the position). At each sampling time, it minimizes the integral over the horizon of the squared
position, plus 0.1 times the squared velocity, plus the squared force. The
outputs ``xWarm`` and ``uWarm`` are the solution shifted by one sample, the start of the next
solve, with the controls moved strictly inside their bounds:

.. code-block:: python
   :class: fresh

   import numpy as np
   import pytenscalc as tc
   from pytenscalc import timeseries as ts

   T = 20  # horizon, in samples
   Ts = tc.variable("Ts")  # sampling time
   x = tc.variable("x", 2, T)  # states x(1) ... x(T): position and velocity
   u = tc.variable("u", 1, T - 1)  # controls u(1) ... u(T-1), held between samples
   xinit = tc.variable("xinit", 2)  # the measured state

   def f(state, control):  # the vector field, one time per column
       return tc.vstack([state[1, :], control[0, :]])

   dynamics = [x[:, 1:] == x[:, :-1] + Ts * f(x[:, :-1], u), x[:, 0] == xinit]
   J = ts.integral(x[0, :] ** 2 + 0.1 * x[1, :] ** 2, Ts) + ts.integral(u[0, :] ** 2, Ts)

   x_warm = x[:, list(range(1, T)) + [T - 1]]  # shifted, the last state repeated
   u_warm = tc.hstack([u[:, 1:], tc.zeros(1, 1)])  # shifted, a zero control appended
   u_warm = tc.minimum(tc.maximum(u_warm, -0.9), 0.9)  # strictly inside |u| <= 1

   Mpc = tc.optimize(
       objective=J,
       variables=[x, u],
       constraints=dynamics + [u >= -1, u <= 1],
       parameters=[Ts, xinit],
       outputs={"u": u, "xWarm": x_warm, "uWarm": u_warm},
       options=tc.OptimizeOptions(verbose_level=0),
       backend="python",
       classname="Mpc",
   )

   solver = Mpc()
   solver.set(Ts=0.1)
   state = np.array([1.0, 0.0])
   x_start, u_start = np.tile(state[:, None], (1, T)), np.zeros((1, T - 1))
   for k in range(40):
       solver.set(xinit=state, x=x_start, u=u_start)
       result = solver.solve(mu0=1.0 if k == 0 else 1e-2)
       outputs = solver.get_outputs()
       control = outputs["u"][0, 0]  # the first control is applied
       state = state + 0.1 * np.array([state[1], control])  # the plant (here, the model)
       x_start, u_start = outputs["xWarm"], outputs["uWarm"]
   print(result.success, np.round(state, 3))  # True [-0.014 -0.002]

The scripts ``examples/mpc_dcmotor.py``, ``mpc_unicycle.py`` and ``mpc_quadcopter.py`` of the
repository are larger MPC controllers (:doc:`/examples/mpc`).

Moving horizon estimation, and the two together
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An MHE has the same structure over the past: the measurements and the controls applied over the
last :math:`L` samples are parameters, and the states and the disturbances over that window are
variables, linked by the dynamics; the cost weighs the measurement errors and the disturbances,
and the last state is the estimate:

.. code-block:: python
   :class: no-test

   L = 10  # window, in samples
   x = tc.variable("x", 2, L + 1)  # states over the window (unknown)
   w = tc.variable("w", 1, L)  # input disturbances (unknown)
   u_past = tc.variable("uPast", 1, L)  # the controls applied
   y_past = tc.variable("yPast", L + 1)  # the measured positions
   dynamics = [x[:, 1:] == x[:, :-1] + Ts * f(x[:, :-1], u_past + w)]
   lambda_w = tc.variable("lambda_w")  # weight of the disturbances
   J = ts.integral((x[0, :] - y_past) ** 2, Ts) + lambda_w * ts.integral(w[0, :] ** 2, Ts)
   # the estimate is x[:, -1]; the warm start shifts x and w by one sample, as in the MPC

Joined in one problem, MPC and MHE make a game: the controller minimizes the cost over its future
controls, while the past and future disturbances and the initial state are chosen against it,
consistently with the measurements (the cost subtracts their weighted sizes). It is solved with
:func:`~pytenscalc.solvers.minmax_solver.minmax` or :func:`~pytenscalc.solvers.equilibrium_solver.equilibrium`
(`Min-max problems`_, `Nash equilibria`_); the DC motor and the unicycle of :doc:`/examples/mpc` are
written both ways.

Issues met with MPC and MHE
~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **The discretization.** Forward Euler is the default, and the examples write it by hand: on the
  examples it is the most robust. The other methods are more accurate per step, but a more
  accurate model does not make the optimization easier. Change the method only after checking the
  solves, from several starts (:ref:`the measurements <measurements-discretization>`).
- **Derivatives as dynamics.** A constraint ``ts.derivative(x, Ts) == f(x, u)`` ignores that the
  controls are held between samples, and often gives controls with high-frequency components and
  a poor closed loop (TensCalc's warning); write the dynamics with ``ts.step`` or ``ts.ode``.
- **The last control.** With :math:`T` states and the controls held, the controls have
  :math:`T - 1` columns. A :math:`T`-th control would affect nothing, and the solver warns that it is
  decoupled (`Warnings about the structure of a problem`_). The same happens when the cost ignores a state: in
  the DC motor's MPC-MHE (``examples/mpcmhe_dcmotor.py``), the cost uses only the angle, so the velocity at the
  end of the horizon appears only in its own dynamics equality (removable); the last control and the last
  disturbance then act only on that velocity, and are decoupled. Such a problem still solves with the default
  options; removing the entry and its equality avoids the pivot trouble.
- **Warm starts.** Start each solve from the last solution shifted by one sample, computed as an
  output, with a small ``mu0`` (`Repeated solves`_), and move the shifted values strictly inside
  the inequalities, since the start must satisfy them strictly.
- **Speed.** The horizon multiplies the size of the problem. The :term:`backend` ``"c-blocks"``, whose code
  does not grow with the horizon, and its :term:`factorization` by :term:`stages <stage>` are meant for long horizons
  (`Types of code`_).

.. _optimization-equilibrium:

Nash equilibria
---------------

The function :func:`tc.equilibrium <pytenscalc.solvers.equilibrium_solver.equilibrium>` generates code to
compute a :term:`Nash equilibrium` of two players, a pair of decisions from which neither player gains by
changing its own decision alone:

.. math::

   u^* \in \arg\min_u \Big\{ f_1(u, d^*, z) : F_1(u, d^*, z) \ge 0,\ G_1(u, d^*, z) = 0,\
   K(u, d^*, z) = 0 \Big\}

   d^* \in \arg\min_d \Big\{ f_2(u^*, d, z) : F_2(u^*, d, z) \ge 0,\ G_2(u^*, d, z) = 0,\
   K(u^*, d, z) = 0 \Big\}

where the variables :math:`u` of player 1, :math:`d` of player 2 and :math:`z` can include several
tensors. Some quantities depend on the decisions of both players, such as the states of a
system that both of them drive. They are the :term:`latent variables <latent variable>` :math:`z`,
which appear in both minimizations and are defined by the equalities :math:`K(u, d, z) = 0`, the latent constraints, which must have as many entries as
:math:`z`; they are not free variables of either player.

For a :term:`zero-sum game` (one player's cost is the negative of the other's), prefer ``tc.minmax``
(`Min-max problems`_); :ref:`examples-which-game-solver` compares the two.

The arguments are ``objective1``, ``variables1`` and ``constraints1`` for player 1, the same with
``2`` for player 2, ``latent_variables`` and ``latent_constraints`` (equalities only), and
``parameters``, ``outputs``, ``options`` (an
:class:`~pytenscalc.solvers.options.EquilibriumOptions`), ``backend``, ``classname``, ``folder``
and ``cache`` as for :func:`~pytenscalc.solvers.optimize_solver.optimize`. The options have the same
fields, but the (nonsymmetric) :term:`Newton matrix` is factored with LU by default, and no multiple of
the identity is ever added. The class has the same methods, but ``result.success`` promises less than for
``tc.optimize``: the point satisfies the :term:`first-order optimality conditions` of both players, and the
solver does not check that it is a minimum for each. When a player's problem is not
:term:`convex`, check the result: fix the other variables and solve that player's problem with
``tc.optimize``.

A game with :term:`latent variables <latent variable>` :math:`z = u + d`, where player 1 minimizes
:math:`\|z - 1\|^2 + \|u\|^2` and player 2 minimizes :math:`\|z + 1\|^2 + \|d\|^2`; the
equilibrium is :math:`u = 1`, :math:`d = -1`, :math:`z = 0`:

.. code-block:: python

   u = tc.variable("u", 3)
   d = tc.variable("d", 3)
   z = tc.variable("z", 3)

   LatentGame = tc.equilibrium(
       objective1=tc.sum_squares(z - 1) + tc.sum_squares(u),
       objective2=tc.sum_squares(z + 1) + tc.sum_squares(d),
       variables1=[u],
       variables2=[d],
       latent_variables=[z],
       latent_constraints=[z == u + d],
       outputs={"u": u, "d": d, "z": z},
       options=tc.EquilibriumOptions(verbose_level=0),
       classname="LatentGame",
   )
   solver = LatentGame()
   solver.set(u=np.zeros(3), d=np.zeros(3), z=np.zeros(3))
   print(solver.solve().success)  # True
   outputs = solver.get_outputs()
   print(np.round(outputs["u"], 4), np.round(outputs["d"], 4))  # [1. 1. 1.] [-1. -1. -1.]

The second game is zero-sum. Player 1 picks a row of a given matrix :math:`A` with probabilities
:math:`u`, player 2 a column with probabilities :math:`d`, and player 1 pays player 2 the entry
picked, on average :math:`u' A d`. The solver finds the two vectors of probabilities. The function
``tc.equilibrium`` accepts such a game, although ``tc.minmax`` solves it faster:

.. code-block:: python

   A = tc.variable("A", 2, 2)
   u = tc.variable("u", 2)
   d = tc.variable("d", 2)
   cost = u @ A @ d

   Game = tc.equilibrium(
       objective1=cost,
       objective2=-cost,
       variables1=[u],
       variables2=[d],
       constraints1=[tc.sum(u) == 1, u >= 0],
       constraints2=[tc.sum(d) == 1, d >= 0],
       parameters=[A],
       outputs={"u": u, "d": d, "value": cost},
       options=tc.EquilibriumOptions(verbose_level=0),
       classname="Game",
   )
   solver = Game()
   solver.set(A=np.array([[2.0, -1.0], [-1.0, 1.0]]), u=np.full(2, 0.5), d=np.full(2, 0.5))
   print(solver.solve().success)  # True
   outputs = solver.get_outputs()
   print(np.round(outputs["u"], 4), np.round(outputs["d"], 4))  # [0.4 0.6] [0.4 0.6]
   print(round(float(outputs["value"]), 4))  # 0.2

This game is zero-sum (``objective2`` is ``-objective1``), so the call builds the solver as written but issues a
:class:`~pytenscalc.solvers.equilibrium_solver.ZeroSumWarning`, which gives the call of
:func:`~pytenscalc.solvers.minmax_solver.minmax` that solves the game faster
(:ref:`the measurements <measurements-minmax>`), with a symmetric Newton matrix factored with LDL. With
latent variables, they and their equalities go to one player, among that player's variables and
constraints; a game qualifies when that player's constraints do not depend on the other player's
variables, directly or through the latent equalities
(:func:`~pytenscalc.solvers.equilibrium_solver.is_zero_sum`).

Each player's constraints may include :term:`matrix inequalities <matrix inequality>` (:ref:`optimization-semidefinite`), but
the latent constraints may not.

The special variables of the outputs take the prefixes of the players: ``P1lambda1_``,
``P1nu1_``, ``P2lambda1_``, ``P2nu1_``, ... for the :term:`dual variables <dual variable>` of the constraints of each
player, ``P1Lambda1_``, ``P2Lambda1_``, ... for the dual matrices of their matrix inequalities, ``P1xnu1_``, ``P2xnu1_``, ... for those of the latent constraints, and ``mu_``, ``Hess_``,
``Lf_ux_``, ``Lg_dx_`` (the gradients of the two Lagrangians) and others, listed in the
documentation of :func:`~pytenscalc.solvers.equilibrium_solver.equilibrium`.

The next three paragraphs are about speed and about failures on the C backends; skip them until you
need them. In short: if a game solves with ``backend="python"`` but fails with ``"c"``, pass
``typical_instance``, the values of the parameters and of a start for one representative problem (the
example below), or set ``factorization="normal_equations"`` in the options.

The Newton matrix of an equilibrium, :math:`W`, is not symmetric, so the solver factors it with LU
by default (SciPy's ``splu`` on ``python-sparse`` and ``python-scipy``, a dense LU on ``python``). For a game whose matrix is sparse, ``factorization="normal_equations"`` (an LDL :term:`factorization` of the
symmetric matrix :math:`W^\top W` of the normal equations) solves 1.4 to 4.9 times faster on
``python-sparse`` and as fast on ``python-scipy``; for a dense one, :math:`W^\top W` is dense and
LU is much faster.

Two options are only for the LU. In the C :term:`backends <backend>`, whose :term:`pivots <pivot>` (the entries an elimination step
divides by) are fixed when the code is generated, ``lu_pivot_threshold`` (default ``1e-8``)
replaces each pivot smaller than that fraction of the largest entry of its column, keeping its
sign, so that a pivot that cancels near the solution does not stop the solver (on ``c-blocks``,
whose :term:`stage` LU orders its pivots by the stages, the separate option ``stage_lu_pivot_threshold``
applies, default 0: off); ``lu_refinement_steps`` (default 2) then refines the Newton direction
with the same factors, to recover the accuracy lost. 0 turns either off.

On ``"c"``, the LU's pivot order comes from random values of the entries of :math:`W`, chosen when
the code is generated. On some problems, every such order grows the entries of the factors by many
orders of magnitude on the real matrices, and the solves fail. The argument ``typical_instance`` of
:func:`~pytenscalc.solvers.equilibrium_solver.equilibrium`, the values of the parameters and of a start
by name, as given to ``solver.set``, makes the generator compute :math:`W` at the start
of a solve from that instance and order the LU from its values instead
(:ref:`the measurements <measurements-lu-order>`).

.. code-block:: python
   :class: no-test

   Solver = tc.equilibrium(
       ...,  # the problem, as above
       backend="c",
       typical_instance={"A": A0, "u": u_start, "d": d_start},
   )

Min-max problems
----------------

In a :term:`min-max problem`, one player chooses :math:`u` to make a cost small, and an opponent
chooses :math:`d` to make the same cost large. It serves to design for the worst case: a controller
that must work whatever the disturbance, for example. The function
:func:`tc.minmax <pytenscalc.solvers.minmax_solver.minmax>` generates code to solve

.. math::

   \min_u \max_d \Big\{ f(u, d) : F_u(u) \ge 0,\ G_u(u) = 0,\ F_d(u, d) \ge 0,\ G_d(u, d) = 0 \Big\}

where :math:`u` are the variables of the minimizer and :math:`d` those of the maximizer, and the
constraints of the minimizer cannot depend on :math:`d`. The arguments are ``objective``,
``min_variables``, ``max_variables``, ``min_constraints``, ``max_constraints``, and
``parameters``, ``outputs``, ``options`` (a :class:`~pytenscalc.solvers.options.MinmaxOptions`),
``backend``, ``classname``, ``folder`` and ``cache`` as for
:func:`~pytenscalc.solvers.optimize_solver.optimize`. The solver adjusts the :term:`multiples of the identity` it adds to the :term:`Hessian` from the
:term:`inertia` of the :term:`Newton matrix`, so that the Hessian is positive definite in :math:`u` and negative
definite in :math:`d`. This solver implements the min-max method of Chinchilla, Yang and Hespanha
only in part; :doc:`../differences` lists what is missing.

For :math:`f(u, d) = (u + d)^2 - 2 (d + 2)^2` with :math:`-1 \le d \le 1`, the maximizer picks
:math:`d = -1` for every :math:`u` near the solution, and the :term:`saddle point` is :math:`u = 1`,
:math:`d = -1`, with value :math:`-2`:

.. code-block:: python

   u = tc.variable("u")
   d = tc.variable("d")
   f = (u + d) ** 2 - 2 * (d + 2) ** 2

   Saddle = tc.minmax(
       objective=f,
       min_variables=[u],
       max_variables=[d],
       max_constraints=[d >= -1, d <= 1],
       outputs={"u": u, "d": d, "f": f},
       options=tc.MinmaxOptions(verbose_level=0),
       classname="Saddle",
   )
   solver = Saddle()
   solver.set(u=0.1, d=0.1)
   print(solver.solve(max_iter=30).success)  # True
   outputs = solver.get_outputs()
   print(round(float(outputs["u"]), 4), round(float(outputs["d"]), 4))  # 1.0 -1.0
   print(round(float(outputs["f"]), 4))  # -2.0

Both players' constraints may include :term:`matrix inequalities <matrix inequality>` (:ref:`optimization-semidefinite`),
with the minimizer's depending only on :math:`u`.

The special variables of the outputs are ``minimizerlambda1_``, ``minimizernu1_``,
``maximizerlambda1_``, ``maximizernu1_``, ... for the :term:`dual variables <dual variable>`, ``minimizerLambda1_``,
``maximizerLambda1_``, ... for the dual matrices of the matrix inequalities, and ``mu_``, ``Hess_``,
``HessD_`` (the maximizer's block of the Newton matrix) and others, listed in the documentation of
:func:`~pytenscalc.solvers.minmax_solver.minmax`.

.. _optimization-semidefinite:

Semidefinite constraints
------------------------

A constraint can also require a symmetric matrix :math:`M` to be positive definite, written
:math:`M \succ 0`: all its eigenvalues are positive.
:func:`tc.matrix_ge(X, Y) <pytenscalc.symbolic.constraints.matrix_ge>` requires :math:`X - Y \succ
0`, and :func:`tc.matrix_le(X, Y) <pytenscalc.symbolic.constraints.matrix_le>` requires :math:`Y -
X \succ 0`. Both sides are expressions of the same square shape, which may depend on the variables
in any way (linearly or not). Problems with such constraints are
semidefinite programs when everything else is linear, and they appear in control (Lyapunov and
bounded-real inequalities), in relaxations of combinatorial problems and in statistics.
:func:`tc.optimize <pytenscalc.solvers.optimize_solver.optimize>`, :func:`tc.equilibrium
<pytenscalc.solvers.equilibrium_solver.equilibrium>` and :func:`tc.minmax
<pytenscalc.solvers.minmax_solver.minmax>` accept them.

An example
~~~~~~~~~~

The largest eigenvalue of a symmetric matrix :math:`A` is the smallest :math:`t` with
:math:`tI - A \succ 0`:

.. math::

   \min_t \; t \quad \text{subject to} \quad tI - A \succ 0.

The constraint is written with ``tc.matrix_ge``, and the output ``Lambda1_`` (see `Special variables
in the outputs`_) returns the dual matrix of the constraint, which at the solution is
:math:`vv'` for a unit eigenvector :math:`v` of the largest eigenvalue:

.. code-block:: python

   import numpy as np
   import pytenscalc as tc

   def build_solver(n):
       a, A = tc.symmetric("A", n)  # a symmetric parameter: its free entries and the matrix
       t = tc.variable("t")
       Lambda1 = tc.variable("Lambda1_", n, n)
       return tc.optimize(
           objective=t,
           variables=[t],
           constraints=[tc.matrix_ge(t * tc.eye(n, n), A)],
           parameters=[a],
           outputs={"t": t, "Lambda": Lambda1},
           options=tc.OptimizeOptions(verbose_level=0),
       )


   n = 6
   rng = np.random.default_rng(0)
   A = rng.standard_normal((n, n))
   A = (A + A.T) / 2
   LargestEigenvalue = build_solver(n)
   solver = LargestEigenvalue()
   solver.set(A=A, t=np.abs(A).sum() + 1)  # t above every eigenvalue: strictly feasible
   result = solver.solve()
   outputs = solver.get_outputs()
   values, vectors = np.linalg.eigh(A)
   print(result.iterations, outputs["t"] - values[-1])
   print(np.abs(outputs["Lambda"] - np.outer(vectors[:, -1], vectors[:, -1])).max())

The solver takes 11 :term:`Newton steps <Newton step>`; the error of the eigenvalue is about 1e-6 and that of the dual
matrix 3e-6, of the order of the solver's tolerances.

How the solver handles them
~~~~~~~~~~~~~~~~~~~~~~~~~~~

This section is for readers who know the method (`The method`_), and can be skipped: nothing in it
is needed to write or solve a problem. Each :term:`matrix inequality` :math:`M(u) \succ 0` adds the barrier :math:`-\mu \log\det M(u)` to the
cost, which grows without bound as :math:`M` approaches a singular matrix. As for the other
inequalities, the solver works in primal-dual form: the constraint has a dual matrix
:math:`\Lambda`, symmetric and positive definite, which equals :math:`\mu M^{-1}` on the central
path (the counterpart of :math:`\lambda_i F_i(u) = \mu`), and :math:`\mathrm{tr}(\Lambda M)` adds to
:math:`\lambda' F(u)` in the :term:`duality gap`.

The step of :math:`\Lambda` is eliminated from the Newton system, as in the HKM direction
(Helmberg, Kojima and Monteiro), a standard choice of Newton direction for semidefinite programs.
This adds :math:`\mathrm{tr}(M_i M^{-1} M_j \Lambda)` to the entry :math:`(i, j)` of the :term:`Hessian`,
for the derivatives :math:`M_i` and :math:`M_j` of :math:`M` with respect to two entries of the
variables, so that block is dense in the variables that :math:`M` involves.

The :term:`line search` shortens the step until :math:`M` and :math:`\Lambda` stay positive definite.

Writing problems with matrix inequalities
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Symmetric part
   The constraint reads only the symmetric part :math:`(M + M')/2` of a matrix that is not
   symmetric, as for the quadratic form :math:`v'Mv`.

Symmetric matrix variables
   Build a symmetric matrix unknown with ``x, X = tc.symmetric("X", n)`` (see
   :ref:`basics-structured`) and pass ``x`` to the solver: it then has the :math:`n(n+1)/2` free
   entries as unknowns, its start value is the free entries or the full symmetric matrix, and the
   output ``X`` is the full matrix. A plain matrix variable has :math:`n^2` independent entries; when it enters the problem only through
   symmetric parts (a matrix inequality, a trace with a symmetric matrix), its antisymmetric part
   affects nothing and the :term:`Newton matrix` is singular, unless the cost sets that part, for example
   with :math:`\|X - X'\|^2` (``tc.sum_squares(X - X.T)``). The symmetric matrix is better: the Newton block
   of a matrix inequality, dense in the entries of :math:`X`, has about a quarter of the entries.

A strictly feasible start
   The start must satisfy every matrix inequality strictly, as for the other inequalities, since
   the barrier is infinite on the boundary; equalities need not hold at the start. A start is often
   easy to build from the problem's structure: :math:`X = I` with :math:`\mathrm{diag}(X) = 1`, a
   variable bound :math:`t` above a bound on the eigenvalues, or the solution of a Lyapunov
   equation.

Options
   With ``same_step=False``, the dual matrices take a step of their own, halved from the
   duals' largest step until they are positive definite. This saves Newton steps on some semidefinite
   problems and fails on others. The :term:`affine step` works with matrix inequalities too, as the
   HKM direction with :math:`\mu = 0` and its Mehrotra correction, and is the default when the problem
   is known to be convex (``affine_step``, :ref:`optimization-options`). It saves Newton steps on all
   the problems tried (:ref:`the measurements <measurements-semidefinite>`).

Log-determinants
   A cost or constraint with ``tc.logdet(tc.ldl(X))`` (such as the volume of an ellipsoid) is a
   barrier of its own, since :math:`-\log\det X` grows without bound as :math:`X` approaches a
   singular matrix, and needs no matrix inequality to keep :math:`X` positive definite.
   ``tc.ldl`` reads only the lower triangle of its argument, and so do the derivatives: declare
   :math:`X` symmetric, or, for a full :math:`X`, pass ``(X + X.T) / 2`` to use its symmetric
   part. The affine step (``affine_step=True``) helps on such problems
   (:ref:`the measurements <measurements-semidefinite>`).

Accuracy
   The solver stops at a duality gap of ``gap_tolerance`` (default 1e-5). The errors of the
   examples below range from about 1e-8 to 1e-4, the larger ones when the solution has low rank
   (a correlation matrix with several zero eigenvalues), since the matrix's smallest eigenvalues
   are then of the order of the duality gap; lower ``gap_tolerance`` for more digits.

Examples
~~~~~~~~

The folder ``examples/semidefinite`` has nine problems with matrix inequalities or log-determinants,
each checked against an independent solution: the largest eigenvalue above, a Lyapunov
certificate, the H-infinity norm of a linear system by the bounded-real lemma, a stabilizing state
feedback, the semidefinite relaxation of max-cut, the nearest correlation matrix, the
minimum-volume ellipsoid around points, and two problems with one matrix inequality per time step,
as in :term:`MPC`: covariance steering by linear feedback, and a trajectory that keeps a Cramér-Rao bound
below a threshold at every step. Each is described, with its results, in
:ref:`examples-semidefinite`.

.. _optimization-types-of-code:

Types of code
-------------

The argument ``backend`` selects the code that pyTensCalc generates. The solver class has the same
methods on every :term:`backend`, and gives the same results up to rounding; the backends differ in the
time to build the class (generate and, for C, compile the code) and the time to solve.

``"python"``
   Dense numpy: each node of the computation is a numpy array operation. The shortest builds, but
   sparse problems become slow, since every matrix is dense.

``"python-sparse"``
   numpy with a fixed :term:`sparsity pattern`: the code is :term:`scalarized` (every entry of every node is
   traced, so that the entries known to be zero whatever the data, the :term:`structural zeros <structural zero>`, are
   skipped), and the values are stored as flat arrays of their nonzero entries, computed with index
   operations; the :term:`Newton matrix` is factored with QDLDL. The build traces every entry, which takes
   seconds on medium problems, but the solve is fast.

``"python-scipy"``
   SciPy sparse matrices, with whole-matrix operations and no scalarization, as TensCalc's MATLAB
   code (``class2optimizeCS``). Builds as fast as the dense format, and can handle problems too
   large to scalarize; each operation costs more, since SciPy works out the sparsity patterns at
   every call.

``"c"``
   Scalarized C code, sparse, with the whole solver loop in C, compiled into a shared library that
   the class calls (as TensCalc's ``cmex2optimizeCS``). The fastest solves on small and mid-size
   problems, at the cost of the compilation, and it needs a C compiler (``cc``).

``"c-blocks"``
   C code as loop nests over blocks of entries, with the state, functions and solver loop of
   ``"c"``: the most scalable backend. Its code does not grow with the :term:`horizon` of a problem (0.04 to
   3 MB of C source on the benchmarks, the same at every horizon), and its LDL is factored :term:`stage` by
   stage when the Newton matrix has *stages*, the repeated blocks, one per time step, of :term:`MPC` and :term:`MHE`
   problems (option ``c_ldl_ordering``). A node with no rule for its blocks is written as scalar
   instructions, as on ``"c"``: the results are right but the code is larger, and the build warns
   with :class:`~pytenscalc.codegen.core.block_instructions.ScalarNodesWarning`. A constant
   keeps its zeros (its pattern of nonzeros) when the nonzeros form at most 16 blocks, or are at
   most 30% of its entries in at most 5000 blocks (as a list of scattered coefficients);
   otherwise (a zero diagonal larger than 9, a triangle larger than 16), it is one dense block, and
   its zeros are computed and stored as values. When such a constant reaches a :term:`factorization`, whose fixed :term:`pivot`
   order then treats its zeros as nonzeros, the build warns with
   :class:`~pytenscalc.symbolic.constructors.ConstantZerosWarning`: pass the matrix as a parameter
   instead.

The projection of `A first example`_ on the C backend only needs another ``backend`` (this compiles a
small library, which takes about a second):

.. code-block:: python

   c = tc.variable("c", 3)
   x = tc.variable("x", 3)
   J = tc.sum_squares(x - c)
   ProjectionC = tc.optimize(
       objective=J,
       variables=[x],
       constraints=[tc.sum(x) == 1, x >= 0],
       parameters=[c],
       outputs={"x": x},
       options=tc.OptimizeOptions(verbose_level=0),
       backend="c",
       classname="ProjectionC",
   )
   solver = ProjectionC()
   solver.set(c=np.array([0.8, 0.6, -0.5]), x=np.full(3, 1 / 3))
   result = solver.solve()
   print(result.success, np.round(solver.get_outputs()["x"], 4))  # True [0.6 0.4 0. ]

Timing and the choice of backend
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In short: start with ``"python"`` or ``"python-scipy"`` while the formulation changes; use
``"python-sparse"`` for small and medium sparse problems without a C compiler; use ``"c-blocks"`` for
fast solves of any size, and try ``"c"`` on small and mid-size problems, where it can be up to 1.3
times faster; use ``"python-scipy"`` for problems too large to scalarize.

The table summarizes the benchmarks of the repository (``benchmarks/README.md``: least squares with
1-norms, MPC and MPC-MHE problems, on one laptop with an Intel Core i7). The build is the code
generation and, for C, the compilation, paid once per problem, since the cache keeps the solver.
The solve times are relative to those of ``"c-blocks"``, the backend that covers every size, on four
small problems: a dense least squares with bounds, and three sparse smoothing problems, of 200
measurements without constraints and of 200 and 1000 measurements with sums of absolute values. The
introduction compares some of them with other tools (:doc:`intro`).

.. list-table::
   :header-rows: 1
   :widths: 2 1 5 4

   * - Backend
     - Build (s)
     - Solve
     - Use it for
   * - ``"c-blocks"``
     - 0.9-18
     - the reference: 0.02 to 5 ms on the four problems
     - repeated solves (MPC, estimation), of any size
   * - ``"c"``
     - 1.7-95
     - 0.76 to 1.2 times the time of ``"c-blocks"``, the MPC problems included; 2.7 to 6.5 times
       on the three slowest MPC problems, per Newton step
     - repeated solves of small and mid-size problems; its code and its build time grow with the
       problem
   * - ``"python-sparse"``
     - 0.12-2.8
     - 30 to 56 times the time of ``"c-blocks"``
     - sparse problems without a C compiler
   * - ``"python-scipy"``
     - 0.11-1.6
     - 26 to 79 times the time of ``"c-blocks"``
     - quick builds, problems too large to scalarize
   * - ``"python"``
     - 0.12-0.46
     - about 36 times the time of ``"c-blocks"`` on the dense problem, 110 to 6500 times on the sparse
       ones
     - small dense problems, debugging

One case is not in the table: a large problem with a dense block, such as the least squares of 10000
equations in 800 unknowns of ``examples/slseq.py``. The backend ``"c"`` cannot build it, because it
writes every product of :math:`2 A'A`, 6.4 billion of them. ``"python-sparse"`` and
``"python-scipy"`` can, in seconds, and take 0.12 to 0.19 seconds per :term:`Newton step`.

The tables of every backend on every problem, and how to run the benchmarks, are in
``benchmarks/README.md`` in the repository.

To time a solver, ``solve`` returns the time (``result.time``, in seconds) and the number of
Newton steps (``result.iterations``). When two backends, or two options, can take different paths,
compare the time per Newton step, ``result.time / result.iterations``, not the time per solve: on a
:term:`nonconvex <convex>` problem, or in a closed loop that warm-starts each solve from the last, rounding alone can
lead to another local solution, after more or fewer steps. Compare failures only on the same
problems, solved by both from the same start.

The attribute ``code_statistics`` of a solver's class says what the code generation did, as
plain data that goes into a JSON file: the graph (its nodes by operation, its dependency groups,
the sets of values that the generated code recomputes together, see
:ref:`computation-dependency-groups`; the rules of the option ``rewrite_rules`` that changed it,
see `Options`_), and on the C backends the instructions by type, the :term:`sparsity patterns <sparsity pattern>` (``"c"``) or
the block program (the loop nests of ``"c-blocks"``), the memory of the state, the
sizes of the source and of the library, and the times to generate and compile the code
(:mod:`pytenscalc.codegen.core.statistics`). A solver loaded from the cache has the statistics of
the solver generated.

.. code-block:: python

   statistics = Projection.code_statistics
   print(statistics["graph"]["nodes"], statistics["graph"]["groups"]["count"])

.. _optimization-from-c:

Calling a solver from C
~~~~~~~~~~~~~~~~~~~~~~~

The backends ``"c"`` and ``"c-blocks"`` write the whole solver as two files, a C source and its
header, which need neither Python nor any library besides C's own. A C or C++ program can therefore
call the solver directly, for example the controller of a robot, or a program that solves a small
problem many times: a call from Python costs a few microseconds more, which only matter when the
solve itself is that short. If you only use solvers from Python, skip this section.

First generate the files, with ``folder`` to choose where they go. The class name is the name of the
files and the prefix of every function:

.. code-block:: python

   Closest = tc.optimize(
       objective=tc.sum_squares(x - c),
       variables=[x],
       constraints=[tc.sum(x) == 1, x >= 0],
       parameters=[c],
       outputs={"x": x, "J": tc.sum_squares(x - c)},
       options=tc.OptimizeOptions(verbose_level=0),
       backend="c-blocks",
       classname="closest",
       folder="closest_files",
   )  # writes closest_files/closest.c and closest_files/closest.h

The program does what ``set``, ``solve`` and ``get_outputs`` do in Python. Save this one as
``main.c`` in the same folder:

.. code-block:: c

   #include <stdio.h>
   #include "closest.h"

   static closest_state solver; /* everything the solver stores; no other memory is used */

   int main(void)
   {
     double c[3] = {0.8, 0.6, -0.5}; /* the parameter */
     double x[3] = {0.3, 0.3, 0.4};  /* where to start */
     double J;
     closest_result result;

     closest_init(&solver); /* once, before anything else */
     closest_set_c(&solver, c);
     closest_set_x(&solver, x);
     if (closest_solve(&solver, 1.0, 200, 1e-9, 1e-9, &result) != closest_SUCCESS) {
       printf("not solved: reason %d\n", result.reason);
       return 1;
     }
     closest__get_outputs(&solver, x, &J);
     printf("x = %.4f %.4f %.4f, J = %.4f\n", x[0], x[1], x[2], J);
     return 0;
   }

Compile the two C files together, here with ``cc`` on macOS or Linux, and run the program:

.. code-block:: console

   $ cc -O1 -o closest main.c closest.c -lm
   $ ./closest
   x = 0.6000 0.4000 0.0000, J = 0.3300

What to know to write your own:

- **Values** are arrays of ``double``. A matrix is stored row by row, as numpy does, with all its
  entries, and a scalar is an array of one entry (pass its address).
- **Parameters and variables** each have a function ``<classname>_set_<name>``. As in Python, set all
  the parameters and a starting point before the first solve. The values stay, so before the next
  solve set only what changes; the variables stay at the last solution, a good start for a similar
  problem.
- **The arguments of** ``<classname>_solve`` are those of ``solve`` in Python: ``mu0``, ``max_iter``
  and the two values of ``initial_regularization``, whose defaults in Python are ``1.0``, ``200`` and
  ``1e-9`` twice (C has no default values). It returns why it stopped, which is 0
  (``<classname>_SUCCESS``) for a solution; the header lists the other reasons, and the fields of the
  result (`The solver class`_ explains them).
- **The outputs** are all written by one call, ``<classname>__get_outputs`` (with two underscores),
  one argument per output, in the order of ``outputs``.
- **Several solvers, or several threads.** All the values are in the ``<classname>_state``, so each
  one is a solver of its own, and each thread can use its own. It can be large: make it ``static``, as
  above, or let ``<classname>_create()`` allocate and initialize it, and ``<classname>_free`` release
  it. The solves allocate no memory.
- **Progress messages.** Compile with ``-D<CLASSNAME>_VERBOSE=2`` (the class name in capitals) to
  print a summary of each solve, as in Python.

The cache of generated solvers
------------------------------

Generating the code of a solver, and compiling it on the C :term:`backend`, takes from a fraction of a
second to minutes. pyTensCalc therefore keeps the generated code in a folder, the cache, with one subfolder
(an *entry*) per solver: a later call of :func:`~pytenscalc.solvers.optimize_solver.optimize` with the same problem
loads the class from the cache, without generating or compiling anything. The same holds for
:func:`~pytenscalc.solvers.equilibrium_solver.equilibrium` and :func:`~pytenscalc.solvers.minmax_solver.minmax`.

A call loads an entry only if everything that determines the code is the same: the problem (its
formulas, not only the shapes of its variables), the options, the backend, the class name, the C
compiler (also when it comes from ``CC``) and the versions of Python, pyTensCalc, numpy and SciPy.
These form the *key* of the entry; a change in any of them makes a new entry. Since a change of
pyTensCalc's code changes the key too, an entry is never reused by other code. To generate the code
again anyway, pass ``cache=False`` or remove the entry.

The call of `A first example`_, repeated, loads the class from the cache:

.. code-block:: python

   Projection2 = tc.optimize(
       objective=J,
       variables=[x],
       constraints=[tc.sum(x) == 1, x >= 0],
       parameters=[c],
       outputs={"x": x, "J": J},
       options=tc.OptimizeOptions(verbose_level=0),
       backend="python",
       classname="Projection",
   )  # loaded from the cache, not generated
   print(Projection2.cache_entry == Projection.cache_entry)  # True
   print(Projection.cache_entry.name.startswith("Projection-"))  # True

The cache folder is, in order:

1. the argument ``cache``, when it is a path;
2. the environment variable ``PYTENSCALC_CACHE``;
3. a folder ``.pytenscalc-cache`` next to the virtual environment that runs Python (for a project's
   ``.venv``, in the project's folder; add it to ``.gitignore`` if git should ignore it). Outside a
   virtual environment made by ``venv`` or uv (in a conda environment, for instance), it is instead a
   folder of the user, shared by all projects: ``~/Library/Caches/pytenscalc`` on macOS,
   ``%LOCALAPPDATA%\\pytenscalc`` on Windows, and ``pytenscalc`` in ``$XDG_CACHE_HOME`` or ``~/.cache``
   elsewhere.

With ``cache=False`` the code goes to a new temporary folder, and with ``folder=<path>`` it goes to
that folder; in both cases, the cache is neither looked up nor filled. Each entry is a folder
``<classname>-<hash>`` with the generated code (and, for the C backends, the compiled library) and
a readable ``pedigree.json``, which lists the parameters of the key.

Entries are never removed automatically. The functions
:func:`~pytenscalc.solvers.cache.cache_entries` and :func:`~pytenscalc.solvers.cache.clear_cache`
list and remove them (they take the same argument ``cache``):

.. code-block:: python

   from pytenscalc.solvers.cache import cache_entries, clear_cache

   names = [entry.name for entry in cache_entries()]
   print("Projection" in names)  # True
   removed = clear_cache(select=lambda entry: entry.name == "ProjectionDuals")
   print(removed)  # 1

   # the code goes to the folder "generated", without the cache
   Local = tc.optimize(
       objective=J,
       variables=[x],
       constraints=[tc.sum(x) == 1, x >= 0],
       parameters=[c],
       outputs={"x": x},
       options=tc.OptimizeOptions(verbose_level=0),
       classname="Local",
       folder="generated",
   )
   print(Local.cache_entry)  # None

The cache is managed by the package ``pedigrees``, which is part of the repository
(``packages/pedigrees``) and can cache the outputs of any function (:doc:`../pedigrees/guide`).
