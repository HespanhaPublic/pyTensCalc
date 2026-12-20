Constrained optimization
========================

pyTensCalc generates code to solve constrained optimizations, Nash equilibria and min-max
problems. All three solvers use a primal-dual interior-point method and share most of their
options and methods: a function builds a class from a symbolic description of the problem, and an
instance of that class takes the values of the parameters, solves, and returns the values of
chosen expressions at the solution.

Minimization
------------

pyTensCalc generates code to solve constrained optimizations of the form

.. math::

   x^* \in \arg\min_x \Big\{ f(x) : F(x) \ge 0,\ G(x) = 0 \Big\}

where the variable :math:`x` can include several tensors, and the inequality and equality
constraints can be written with inequalities and equalities between tensors.

A first example
~~~~~~~~~~~~~~~

The function :func:`tc.optimize <pytenscalc.solvers.optimize.optimize>` takes the problem and
returns a class. The example below projects a vector :math:`c` onto the probability simplex, that
is, finds the closest :math:`x` with :math:`\sum_i x_i = 1` and :math:`x \ge 0`:

.. code-block:: python

   import numpy as np

   import pytenscalc as tc

   c = tc.variable("c", 3)
   x = tc.variable("x", 3)
   J = tc.norm2(x - c)  # the squared Euclidean norm ||x - c||^2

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
   solver.set_c(np.array([0.8, 0.6, -0.5]))
   solver.set_x(np.full(3, 1 / 3))  # initial value, strictly inside x > 0
   result = solver.solve(mu0=1.0, max_iter=50)
   print(result.status, result.iterations)  # 0 8
   outputs = solver.get_outputs()
   print(np.round(outputs["x"], 4))  # [0.6 0.4 0. ]
   print(round(float(outputs["J"]), 4))  # 0.33

The generated class is saved in a cache, so the same call later loads it instead of generating it
again (see `The cache of generated solvers`_). The cache lives next to the virtual environment that
runs Python; outside a virtual environment, give it a folder with the argument ``cache``, such as
``cache="solver-cache"``, or the call raises an error.

The arguments of :func:`~pytenscalc.solvers.optimize.optimize` are:

``objective``
   The scalar expression to minimize.

``variables``
   A list of the variables to optimize, created with ``tc.variable``.

``constraints``
   A list of constraints, built with ``==``, ``>=`` and ``<=`` between expressions of the same
   shape (or an expression and a scalar); each holds entry by entry. The strict operators ``>`` and
   ``<`` give the same constraints as ``>=`` and ``<=``. Matrix inequalities
   (:func:`tc.matrix_ge <pytenscalc.symbolic.constraints.matrix_ge>` and ``tc.matrix_le``) require
   a square matrix to be positive definite (its symmetric part, if it is not symmetric); the start
   must satisfy them strictly. For example, the largest eigenvalue of a
   symmetric matrix ``A`` is the smallest ``t`` with
   ``constraints=[tc.matrix_ge(t * tc.eye(n, n), A)]``. The equilibrium and min-max solvers do not
   accept matrix inequalities. More in :ref:`optimization-semidefinite`.

``parameters``
   A list of variables whose values are given to the solver before solving, and not optimized.

``outputs``
   A dictionary of the expressions whose values the solver returns, by name. They may use the
   variables, the parameters and the special variables of `Special variables in the outputs`_.

``options``
   An :class:`~pytenscalc.solvers.options.OptimizeOptions` (see `Options`_).

``backend``
   The type of code to generate: ``"python"`` (the default), ``"python-sparse"``,
   ``"python-scipy"``, ``"jax"``, ``"c"`` or ``"c-blocks"`` (see `Types of code`_). Start with
   ``"python"`` while the problem changes, and switch to ``"c"`` once it works and speed matters.

``classname``
   The name of the class, and of the generated files (default ``"Optimizer"``).

``compiler``
   The C compiler of the backends ``"c"`` and ``"c-blocks"``: by default the environment variable
   ``CC``, else ``cc``.

``folder`` and ``cache``
   Where the generated code goes (see `The cache of generated solvers`_).

Variables and parameters must be created with ``tc.variable``, with distinct names that do not end
in ``_``, since the solver reserves those names.

The initial value of every optimization variable must strictly satisfy the inequality constraints
(here :math:`x > 0`); the equalities need not hold at the start (slack variables remove the first
requirement: see :ref:`optimization-slack-start`). The solver does not change the values given with
``set_x``, so a second call to ``solve`` starts again from them.

.. warning::

   The solver stops at once, without a step, from an initial value that violates an inequality or
   lies on its boundary, such as :math:`x = 0` above: the status is ``VIOLATED_CONSTRAINTS``, and
   the number of iterations 0.

The solver class
~~~~~~~~~~~~~~~~

An instance of the class returned by :func:`~pytenscalc.solvers.optimize.optimize` has these
methods (from :class:`~pytenscalc.solvers.optimize.OptimizerMixin` and the generated code):

``set_<name>(value)``
   One for each parameter, and one for each optimization variable, which sets its initial value.

``set(**values)``
   Sets several at once, by name: ``solver.set(c=c0, x=x0)`` is ``solver.set_c(c0)`` followed by
   ``solver.set_x(x0)``.

``solve(mu0=1.0, max_iter=200, add_eye_to_hessian=1e-9, loop=None)``
   Solves from the values set, starting with the barrier parameter ``mu0`` (the weight of the
   penalty that keeps the iterates strictly inside the inequalities; see `The method`_),
   for at most ``max_iter`` Newton steps. A smaller ``mu0`` suits a start close to the solution
   (see `Repeated solves`_). The argument ``add_eye_to_hessian`` gives the initial multiples of
   the identity added to the Hessian and to the block of the equalities (one number for both, or a
   tuple). On the C backends, ``loop="c"`` (their default) runs the whole loop in one call to the
   library, and ``loop="python"`` runs the loop in Python, calling the generated functions; both
   take the same steps. On the JAX backend, ``loop="jax"`` (its default) runs the whole loop in
   one compiled JAX function; it prints no table at ``verbose_level=3``, which needs
   ``loop="python"``.

``solve_batch(values, mu0=1.0, max_iter=200, add_eye_to_hessian=1e-9, devices=None)``
   JAX backend only: solves a batch of problems at once (see `Batches of problems`_).

``get_outputs()``
   The values of the outputs at the last iterate, as a dictionary by name.

``get_parameters()``
   Everything that defines a run of the solver, as a dictionary of plain values, for logging: the
   generator, backend and version, the options, the sizes, the shapes of the variables and
   parameters, the names of the outputs, the problem's expressions (by their structural hashes),
   how the C code was built, and the arguments of the last ``solve``. The values of the
   parameters are not included.

The method ``solve`` returns a :class:`~pytenscalc.solvers.ipm_solver.SolveResult`, with the
fields ``status``, ``iterations`` (the number of Newton steps) and ``time`` (in seconds), the
property ``message``, and the method ``as_dict``. The status is a
:class:`~pytenscalc.solvers.ipm_solver.Status`, an :class:`enum.IntFlag` with TensCalc's bits:
``Status.SUCCESS`` (0) is a clean exit; otherwise one of ``VIOLATED_CONSTRAINTS`` (1),
``NEGATIVE_DUAL`` (2), ``SINGULAR_HESSIAN`` (4), ``MAX_ITERATIONS`` (8) or ``WRONG_INERTIA``
(4096) tells why the solver stopped. With ``MAX_ITERATIONS``, the other flags tell what was still
above its tolerance: the gradient (``LARGE_GRADIENT``), the equalities (``LARGE_EQUALITIES``), the
duality gap (``LARGE_GAP``), the barrier parameter (``LARGE_BARRIER``), the last steps
(``STEP_BELOW_MIN``, ``STEP_BELOW_TENTH``, ``STEP_BELOW_HALF``) and the multiple of the identity
added to the Hessian (``LARGE_ADD_EYE``); `The method`_ defines these quantities:

.. code-block:: python

   solver = Projection()
   solver.set(c=np.array([0.8, 0.6, -0.5]), x=np.full(3, 1 / 3))
   result = solver.solve(max_iter=3)
   print(tc.Status.MAX_ITERATIONS in result.status)  # True
   print(result.message)  # maximum number of iterations reached

   result = solver.solve()
   print(result.status == tc.Status.SUCCESS)  # True
   print(result.as_dict()["flags"])  # ['SUCCESS']

   parameters = solver.get_parameters()
   print(parameters["backend"], parameters["sizes"])
   # python {'primal': 3, 'equalities': 1, 'inequalities': 3}
   print(parameters["solve"])
   # {'mu0': 1.0, 'max_iter': 200, 'add_eye_to_hessian': 1e-09, 'loop': 'python'}

With ``verbose_level=2`` (the default), each call to ``solve`` also prints a summary, such as::

   ipm_solve (coupled_alphas=1, add_eye_to_hessian=1, adjust=1, use_inertia=0): 3 primal variables, 1 equality constraints, 3 inequality constraints
     -> clean exit
      8 iterations, status 0 (clean exit), cost 3.300017e-01, |grad| ..., ... ms

The class itself has the attributes ``options``, ``backend``, ``sizes`` (the numbers of primal
variables, equalities and inequalities), ``output_names`` and ``cache_entry``, and a docstring that
summarizes the problem.

.. _optimization-when-a-solve-fails:

When a solve fails
~~~~~~~~~~~~~~~~~~

The status says why the solver stopped, and what to try first:

.. list-table::
   :header-rows: 1
   :widths: 3 4 5

   * - Status
     - What happened
     - What to try first
   * - ``VIOLATED_CONSTRAINTS``, 0 iterations
     - The initial value violates an inequality or lies on its boundary.
     - Start strictly inside every inequality, or move the inequality onto a slack variable
       (:ref:`optimization-slack-start`).
   * - ``VIOLATED_CONSTRAINTS``, later
     - An iterate left the inequalities.
     - Watch the iterations with ``verbose_level=3``; try another start.
   * - ``NEGATIVE_DUAL``
     - A dual variable became negative: a step overshot.
     - Watch the iterations with ``verbose_level=3``; try the same solve on ``backend="python"``.
   * - ``SINGULAR_HESSIAN``
     - A NaN appeared in the gradient or the Newton direction.
     - Look for a NaN in the data, or a function undefined at the start (a logarithm or square
       root of a nonpositive number, a division by zero); otherwise, try ``backend="python"``.
   * - ``MAX_ITERATIONS``
     - The limit ``max_iter`` was reached; the other flags say what had not converged.
     - Raise ``max_iter``; watch the iterations with ``verbose_level=3``; start closer to the
       solution.
   * - ``WRONG_INERTIA``
     - The gradient vanishes, but the point is not a local minimum (a saddle point or a maximum).
     - Start from another point (see `Second-order conditions`_).

When the first try does not help:

1. Print ``result.as_dict()``: the status, the names of its flags, the message and the number of
   iterations.
2. Check that the initial value satisfies every inequality strictly.
3. Solve again with ``verbose_level=3``, which prints a line per iteration: the cost, the norms of
   the gradient and of the equalities, the barrier parameter and the step sizes.
4. Solve the same problem with ``backend="python"``: if it succeeds where ``"c"`` fails, the cause
   is the linear algebra of the generated code, not the problem.
5. Solve again from slightly perturbed initial values: different results mean that the problem has
   several local solutions close to each other.

:doc:`debugging` gives the commands that run these experiments, and a guide that an AI coding agent
can follow.

.. _optimization-repeated-solves:

Repeated solves
~~~~~~~~~~~~~~~

The class is generated once and then solves the same problem many times with new values of the
parameters, as in model predictive control, where the problem is solved again at every sampling
time with new measurements. Successive problems are often close, so the last solution is a good
start for the next one (a *warm start*). A warm start sits near the boundary of the inequalities
that are active at the solution, so start it with a small barrier parameter ``mu0``: with the
default ``mu0=1``, the solver first moves away from that boundary, and the warm start can take more
steps than a cold one:

.. code-block:: python

   solver = Projection()
   solver.set_x(np.full(3, 1 / 3))  # the first start
   for k in range(5):
       solver.set_c(np.array([0.8, 0.6, -0.5]) + 0.05 * k * np.array([1.0, -1.0, 0.5]))
       result = solver.solve(mu0=1e-2)
       outputs = solver.get_outputs()
       solver.set_x(outputs["x"])  # warm start: the next solve starts from this solution
   print(result.status, result.iterations, np.round(outputs["x"], 4))  # 0 6 [0.8 0.2 0. ]

Here the warm-started solves take 6 Newton steps, against 8 from the cold start and 10 warm-started
with ``mu0=1``. A solution stays strictly inside the inequalities (by about the final barrier
parameter divided by the dual variable), so it is a valid start. The scripts of ``examples/`` in the
repository (such as ``mpc_dcmotor.py``, ``mpc_unicycle.py`` and ``mpcmhe_dcmotor.py``) run closed
loops of model predictive control and estimation this way.

The method
~~~~~~~~~~

The solver can be used without the details of its method; this section explains what the options
and the special variables below refer to, and can be skipped on a first read.

Intuitively, the solver replaces each inequality :math:`F_i(x) \ge 0` by a penalty
:math:`-\mu \log F_i(x)` added to the cost. The penalty is small far from the boundary and grows
without bound as :math:`F_i(x)` approaches 0, so the iterates never leave the inequalities (which
is why the start must satisfy them strictly). The solver then applies Newton's method, which
repeatedly fits a quadratic to the penalized problem, using its gradient and Hessian, and moves
toward the minimum of that quadratic, while it shrinks the *barrier parameter* :math:`\mu` toward 0,
so that the minimum of the penalized problem approaches the constrained minimum. Along the way it
also computes the *dual variables* (Lagrange multipliers): :math:`\lambda_i`, close to
:math:`\mu / F_i(x)`, for each inequality and :math:`\nu_j` for each equality. At the solution,
:math:`\lambda_i` is the rate at which the optimal cost would decrease if the inequality
:math:`F_i(x) \ge 0` were relaxed to :math:`F_i(x) \ge -\epsilon`; it is zero for an inequality that
is not *active* (does not hold with equality) at the solution.

Formally, the solver stacks all the optimization variables into one vector :math:`u`, all the
equalities into one vector :math:`G(u)` and all the inequalities into one vector :math:`F(u)`, and
finds a point where the gradient of the Lagrangian

.. math::

   L(u, \nu, \lambda) = f(u) + \nu' G(u) - \lambda' F(u)

vanishes, with :math:`G(u) = 0`, :math:`F(u) \ge 0`, :math:`\lambda \ge 0` and
:math:`\lambda_i F_i(u) = \mu` for every :math:`i` (these are the first-order optimality
conditions, the constrained counterpart of :math:`f'(x) = 0`, with :math:`\mu = 0` at the exact
solution; the points that satisfy them for each :math:`\mu > 0` form the *central path*, which the
iterates follow as :math:`\mu` decreases). Each iteration takes a Newton step on these equations, with a *line search* that takes
a fraction of the step, short enough to keep :math:`F(u) > 0` and :math:`\lambda > 0`, and then
decreases the barrier parameter :math:`\mu`. The solver stops when the gradient of the Lagrangian,
the equalities and the *duality gap* (:math:`\lambda' F(u)`, a measure of how far the iterate still
is from the exact solution) are all below their tolerances. The linear system of each Newton step
has a symmetric matrix, the *Newton matrix*, which holds the Hessian of the Lagrangian and the
derivatives of the constraints. It is solved with an LDL factorization (:math:`L D L'`, with
:math:`L` triangular and :math:`D` diagonal), after adding small multiples of the identity to the
Hessian and to the block of the equalities, which the solver adjusts as it goes. The method is that
of the TensCalc paper, with the changes listed in :doc:`../differences`.

.. warning::

   On a nonconvex problem (one whose cost or constraints are not bowl-shaped, so that it can have
   several local minima), the solver seeks a local minimum but does not guarantee one. When the
   Newton direction has zero or negative curvature, it adds a larger multiple of the identity to the
   Hessian, so that its steps go downhill, and it stops only once that multiple is small again
   (``adjust_add_eye_to_hessian``, on by default). The curvature is checked only along the step, so
   the solver can still stop at a saddle point or a maximum; it then reports the status
   ``WRONG_INERTIA`` (see `Second-order conditions`_). A local minimum need not be the global one:
   it is up to the user to start the search in a region where the desired optimum is. On a convex
   problem (a convex cost, linear equalities and concave :math:`F`), every local minimum is global.

.. _optimization-options:

Options
~~~~~~~

The options are the fields of the frozen dataclass
:class:`~pytenscalc.solvers.options.OptimizeOptions`, which takes them as keyword arguments. They
have TensCalc's defaults and names in snake case (``gradTolerance`` is ``grad_tolerance``). The
defaults suit most problems. The options most users change are ``verbose_level`` (3 prints a line
per iteration, useful when a solve fails) and the tolerances (``grad_tolerance``,
``equal_tolerance``, ``desired_duality_gap``), for more or less accuracy; together with the argument
``max_iter`` of ``solve``. The others tune the method and the C code.

.. list-table::
   :header-rows: 1
   :widths: 2 1 5

   * - Option
     - Default
     - Description
   * - ``grad_tolerance``
     - ``1e-4``
     - Largest norm of the gradient of the Lagrangian at which the first-order optimality
       conditions are taken to hold.
   * - ``equal_tolerance``
     - ``1e-4``
     - Largest norm of the equality constraints at which they are taken to hold.
   * - ``desired_duality_gap``
     - ``1e-5``
     - Duality gap below which the optimization ends.
   * - ``verbose_level``
     - ``2``
     - 0 and 1 silent (TensCalc's level 1 only adds the solve time, which pyTensCalc always
       reports), 2 a summary of each solve, 3 a line per iteration.
   * - ``scale_inequalities``
     - ``True``
     - Multiply each inequality by a constant so that it starts at :math:`1 \ge 0`.
   * - ``scale_cost``
     - ``0.0``
     - When nonzero, multiply the cost by a constant so that it starts at this value (the cost
       must not start at zero).
   * - ``mu_factor_aggressive``
     - ``0.2``
     - Factor of the barrier parameter after good progress, with the equalities satisfied and a
       small gradient.
   * - ``mu_factor_conservative``
     - ``0.95``
     - Factor of the barrier parameter after good progress with a large gradient.
   * - ``alpha_min``
     - ``1e-7``
     - Smallest step of the line search, below which the search direction has failed.
   * - ``alpha_max``
     - ``1.0``
     - Largest step of the line search; set it below 1 only for very poorly scaled problems.
   * - ``coupled_alphas``
     - ``True``
     - Take the same step for the primal and the dual variables.
   * - ``skip_affine``
     - ``True``
     - When ``False``, each iteration first takes the *affine step*, along the Newton direction
       with :math:`\mu = 0`, sets :math:`\mu` from the duality gap it would reach, and then steps
       along a corrected direction (Mehrotra's predictor-corrector method): often fewer Newton
       steps, but not with matrix inequalities.
   * - ``add_eye_to_hessian``
     - ``True``
     - Add small multiples of the identity to the Newton matrix (their initial values are an
       argument of ``solve``).
   * - ``adjust_add_eye_to_hessian``
     - ``True``
     - Adjust those multiples while solving.
   * - ``use_inertia``
     - ``False``
     - Adjust them from the inertia of the Newton matrix instead of the curvature.
   * - ``check_inertia``
     - ``True``
     - At the exit, check the second-order conditions from the inertia of the Newton matrix, and
       return ``WRONG_INERTIA`` when they fail (see `Second-order conditions`_; ``False`` for the
       equilibrium solver, which has no such check).
   * - ``add_eye_to_hessian_tolerance``
     - ``1e-6``
     - The solver only stops once the multiple added to the Hessian is below this value.
   * - ``c_max_operands_per_function``, ``c_max_operands_for_o1``, ``c_min_instructions_for_loop``
     - see the class
     - C backends only: how the C code is split into functions, which functions are compiled with
       ``-O1`` rather than ``-O0``, and how long a run of similar instructions must be to become a
       loop (TensCalc's ``maxInstructionsPerFunction`` and ``minInstructions4loop``).
   * - ``c_flags``
     - ``None``
     - C backends only: the compiler's optimization flags, such as ``("-O3",)`` or ``("-Os",)``
       (TensCalc's ``compilerOptimization``); ``None`` gives ``-O1``, or ``-O0`` above
       ``c_max_operands_for_o1`` operands.
   * - ``c_ldl_ordering``
     - ``"stages"``
     - C backends only: the ordering of the LDL factorization of the Newton matrix. ``"stages"``
       orders and factors it stage by stage on ``"c-blocks"`` when the matrix has stages (the repeated blocks, one per time step, of MPC and MHE problems; and so
       the LU of the equilibrium solver), and by minimum degree elsewhere and on ``"c"``;
       ``"minimum_degree"`` (SuperLU's) and ``"grouped"`` (a minimum degree on groups of rows that
       repeats stage by stage) choose an ordering for every case.

By default (``scale_inequalities=True``), the solver multiplies each inequality by a constant so
that it starts at :math:`1 \ge 0`, and with ``scale_cost`` it multiplies the cost by a constant
too. The scaling does not change the outputs: the dual variables, ``mu_`` and the derivatives of the
Lagrangian are those of the problem as written, whose dual variables satisfy
:math:`\nabla f + \nabla G' \nu - \nabla F' \lambda = 0`. Only the Newton system (the special variables ``Hess_``,
``dHess_``, ``lHess_``, ``b_``, ``dx_`` of the next section) is that of the scaled problem the solver works on.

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

``Lambda1_``, ``Lambda2_``, ...
   Dual matrices of the matrix inequalities, in the same way, with the shapes of the matrices
   (symmetric, positive definite, :math:`\mu M^{-1}` on the central path).

``u_``, ``F_``, ``G_``, ``lambda_``, ``nu_``
   The vectors with all the primal variables, all the inequalities, all the equalities, and their
   dual variables, stacked.

``mu_``
   The barrier parameter.

``Hess_``, ``dHess_``, ``lHess_``
   The Newton matrix, and the D and L factors of its LDL factorization (of the scaled problem, see
   `Options`_).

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

The first-order conditions are the constrained counterpart of :math:`f'(x) = 0`, and the
second-order conditions that of :math:`f''(x) > 0`: in every direction in which the variables can
move without breaking the active constraints, the cost curves upward.

The solver stops at a point that satisfies the first-order conditions. On a nonconvex problem such a
point can be a saddle point or a maximum, not a minimum, and the first-order conditions alone do not
tell them apart. The adjustment of the multiples of the identity added to the Hessian steers the
optimization solver toward local minima (see the warning in `The method`_), but it checks the
curvature only along each step, and the min-max solver does not adjust them by default. With
``check_inertia=True``, the default of :func:`~pytenscalc.solvers.optimize.optimize` and
:func:`~pytenscalc.solvers.minmax.minmax`, the solver also checks the second-order conditions when
it exits: the Hessian of the Lagrangian must be positive definite on the directions that keep the
active constraints (for a min-max, also negative definite in the maximizer's variables). It reads
them from the *inertia* of the last factorization of the Newton matrix: the numbers of positive and
negative entries of the diagonal factor :math:`D` of its LDL factorization, which equal the numbers
of positive and negative eigenvalues of the matrix. The solver has already computed them, so the
check costs almost nothing when the solver runs; it adds 2 to 13% to the generated code. Entries of
:math:`D` within :math:`10^{-9}` times the largest count as neither positive nor negative, so the
flat directions of convex problems pass. When the check fails, the status is ``WRONG_INERTIA``
(4096) instead of ``SUCCESS``, and the summary printed by the solver names the function that shows
the directions of wrong curvature, :func:`~pytenscalc.debugging.second_order.second_order_directions`
(an example is in :doc:`debugging`).

The check is local: a point that passes it is a local minimum (for a min-max, a local saddle point),
not necessarily a global one. The example ``examples/disturbance_attenuation.py`` shows both cases:
in one region of its initial states, the min-max solution does not satisfy the first-order
conditions, and the solver stops at points that the check rejects, but also at local saddle points
with the right inertia, which only a global check of the maximizer's problem rejects. Starting the
solver from several points, as that example does, is the usual remedy.

Writing problems for the solver
-------------------------------

.. _optimization-slack-start:

Starting outside the inequalities
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The initial value must satisfy every inequality strictly, but the equalities need not hold at the
start. So an inequality can be moved onto a new variable, a slack variable, tied to the original
expression by an equality: the inequality :math:`F(x) > 0` becomes

.. math::

   s > 0, \qquad F(x) = s,

and only :math:`s` must start inside its inequality. Start :math:`s` at :math:`F(x)`, the value it
will take, wherever that is positive, so that the equality already holds there; elsewhere, where
:math:`x` starts on the boundary or outside, any positive value will do. In the example of the
simplex above, the slack ``s`` takes over the inequality :math:`x \ge 0`, and the solver now starts
from a point with an entry on the boundary, from which the first formulation stops at once:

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
   solver.set_c(np.array([0.8, 0.6, -0.5]))
   x0 = np.array([0.5, 0.5, 0.0])  # the last entry on the boundary of x >= 0
   solver.set_x(x0)
   solver.set_s(np.where(x0 > 0, x0, 0.1))  # s = x where x > 0, else a positive value
   result = solver.solve(mu0=1.0, max_iter=50)
   print(result.status, result.iterations)  # 0 8
   print(np.round(solver.get_outputs()["x"], 4))  # [0.6 0.4 0. ]

The same works for a nonlinear inequality, such as :math:`\|y\|_2^2 \le 1`, written as
``1 - tc.sum(y * y) == t`` and ``t >= 0`` with a scalar slack ``t``. The price is a larger Newton
matrix, with one more variable and one more equality per slack, and the start can be farther from
the solution, so the solver may need more iterations.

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

     \min \bigl\{ v + f(x) : v \in \mathbb{R}, x \in \mathbb{R}^n, v > 0, v^2 \ge \|x\|_2^2,
     F(x) \ge 0, G(x) = 0 \bigr\};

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

When it generates a solver, :func:`~pytenscalc.solvers.optimize.optimize` (as
:func:`~pytenscalc.solvers.equilibrium.equilibrium` and :func:`~pytenscalc.solvers.minmax.minmax`)
looks at which entries of the variables each cost term and each constraint involves, and warns
about two kinds of structure, naming the entries of the variables and of the constraints as you
wrote them (``x1[1, 29]``, ``the equality latent_constraints[0] at [1, 29]``):

- :class:`~pytenscalc.solvers.structure.StructureWarning`: the solve may fail. An entry that
  appears in neither the cost nor any constraint, an equality that depends on no variable,
  equalities that are linearly dependent, or more generally a Newton matrix singular for every
  value: the Newton matrix is then singular. An entry that appears only in the one equality that
  defines it, which nothing else needs, is *removable*: the problem is well posed, but a pivot
  order (the order in which the factorization eliminates the rows, see
  :ref:`operations-linear-systems`) fixed from the sparsity pattern (the C backends' LDL) may meet a zero pivot. The checks
  then go on without the removable entries and their equalities: an entry used only by those
  equalities is not determined by the problem. When the pivot order of the LDL, fixed from the
  sparsity pattern, does meet a pivot that vanishes for random values of the entries, the build
  moves it later and warns with :class:`~pytenscalc.codegen.core.orderings.VanishingPivotWarning`.
- :class:`~pytenscalc.solvers.structure.DecoupledWarning`: harmless to the solver, but often a
  modelling slip. Every cost term and constraint of the entry involves no other entry, so its
  value is set by its own terms and affects nothing else: a control at the end of a horizon whose
  effect no cost sees, for example. A problem whose entries are all decoupled (a separable
  problem) gets no warning.

A removable entry often marks a horizon one step too long. In the DC motor's MPC-MHE
(``examples/mpcmhe_dcmotor.py``), the cost uses only the angle, so the velocity at the end of the
horizon appears only in its own dynamics equality (removable); the last control and the last
disturbance then act only on that velocity, and are decoupled. Such a problem still solves with
the default options; removing the entry and its equality avoids the pivot trouble.

The checks run when the code is generated, not when a solver is loaded from the cache. They are
Python warnings, which ``warnings.filterwarnings`` can silence or turn into errors:

.. code-block:: python

   import warnings

   warnings.filterwarnings("error", category=tc.StructureWarning)  # stop the build
   warnings.filterwarnings("ignore", category=tc.DecoupledWarning)

.. _optimization-mpc:

Model predictive control and moving horizon estimation
------------------------------------------------------

In model predictive control (MPC), a controller solves at every sampling time an optimization over
the next samples of a trajectory, applies the first control, and solves again at the next sample
with the new measurement. In moving horizon estimation (MHE), an estimator solves an optimization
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
   * - ``ts.integral(x, ts)``
     - ``trapezoid``
     - integral by the trapezoidal rule, without the last dimension of ``x``
   * - ``ts.derivative(x, ts)``
     - ``gradient``
     - time derivative, taking the series piecewise quadratic (as numpy's ``gradient`` with
       ``edge_order=2``)
   * - ``ts.derivative2(x, ts)``
     -
     - second time derivative (constant sampling time)
   * - ``ts.integrate(x, x0, ts, method)``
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
   * - ``ts.step(f, method)``, ``ts.ode(x, f, ts, ...)``
     -
     - discretized dynamics, below

``ts.gradient``, the derivative in time, is not ``tc.gradient``, the derivative with respect to a
variable.

Dynamics as equality constraints
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The states over the horizon are variables, and the dynamics :math:`\dot x = f(x, u)` are equality
constraints between consecutive columns. With the controls held constant between samples
(zero-order hold, as a digital controller applies them) and the forward Euler rule, the
constraint is one line:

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

A double integrator (position and velocity) driven to the origin with a bounded force. The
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
   print(result.status, np.round(state, 3))  # 0 [-0.014 -0.002]

The scripts ``examples/mpc_dcmotor.py``, ``mpc_unicycle.py`` and ``mpc_quadcopter.py`` of the
repository are larger MPC controllers (:doc:`examples`).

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
   J = ts.integral((x[0, :] - y_past) ** 2, Ts) + lambda_w * ts.integral(w[0, :] ** 2, Ts)
   # the estimate is x[:, -1]; the warm start shifts x and w by one sample, as in the MPC

Joined in one problem, MPC and MHE make a game: the controller minimizes the cost over its future
controls, while the past and future disturbances and the initial state are chosen against it,
consistently with the measurements (the cost subtracts their weighted sizes). It is solved with
:func:`~pytenscalc.solvers.minmax.minmax` or :func:`~pytenscalc.solvers.equilibrium.equilibrium`
(`Min-max problems`_, `Nash equilibria`_); the DC motor and the unicycle of :doc:`examples` are
written both ways.

Issues met with MPC and MHE
~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **The discretization.** Forward Euler is the default, and the examples write it by hand: on the
  examples it is the most robust. The other methods are more accurate per step, but a more
  accurate model does not make the optimization easier. On the closed loops of the unicycle, the
  trapezoidal rule (with the controls held) works as well as forward Euler for the MPC (1000 steps,
  no failure with either) and for the MPC-MHE solved as an equilibrium (370 solves, no failure),
  but solved with the min-max solver, 28 of its 370 solves fail against none with forward Euler. The
  closed loops follow different paths, though: from 10 random starts, the first min-max solve
  fails 8 times with forward Euler and 6 times with the trapezoidal rule (the equilibrium version,
  which weighs the disturbance less, converges from all of them). Change the method only after
  checking the solves, from several starts.
- **Derivatives as dynamics.** A constraint ``ts.derivative(x, Ts) == f(x, u)`` ignores that the
  controls are held between samples, and often gives controls with high-frequency components and
  a poor closed loop (TensCalc's warning); write the dynamics with ``ts.step`` or ``ts.ode``.
- **The last control.** With :math:`T` states and the controls held, the controls have
  :math:`T - 1` columns. A :math:`T`-th control would affect nothing, and the solver warns that it is
  decoupled (`Warnings about the structure of a problem`_).
- **Warm starts.** Start each solve from the last solution shifted by one sample, computed as an
  output, with a small ``mu0`` (`Repeated solves`_), and move the shifted values strictly inside
  the inequalities, since the start must satisfy them strictly.
- **Speed.** The horizon multiplies the size of the problem. The backend ``"c-blocks"``, whose code
  does not grow with the horizon, and its factorization by stages are meant for long horizons
  (`Types of code`_).

.. _optimization-types-of-code:

Types of code
-------------

The argument ``backend`` selects the code that pyTensCalc generates. The solver class has the same
methods on every backend, and gives the same results up to rounding; the backends differ in the
time to build the class (generate and, for C, compile the code) and the time to solve.

``"python"``
   Dense numpy: each node of the computation is a numpy array operation. The shortest builds, but
   sparse problems become slow, since every matrix is dense.

``"python-sparse"``
   numpy with a fixed sparsity pattern: the code is *scalarized* (every entry of every node is
   traced, so that the entries known to be zero whatever the data, the structural zeros, are
   skipped), and the values are stored as flat arrays of their nonzero entries, computed with index
   operations; the Newton matrix is factored with QDLDL. The build traces every entry, which takes
   seconds on medium problems, but the solve is fast.

``"python-scipy"``
   SciPy sparse matrices, with whole-matrix operations and no scalarization, as TensCalc's MATLAB
   code (``class2optimizeCS``). Builds as fast as the dense format, and can handle problems too
   large to scalarize; each operation costs more, since SciPy works out the sparsity patterns at
   every call.

``"jax"``
   Dense JAX arrays in double precision: the code of ``"python"``, with ``jax.numpy`` operations,
   and each group of operations compiled by XLA (``jax.jit``). The solver loop is a translation of
   the Python loop into JAX's loops and conditionals, so that a whole solve is one compiled
   function, compiled at the first solve of the class (a few seconds); ``solve(loop="python")``
   runs the Python loop on the same class. It takes the same steps as the other backends, up to
   rounding. Batches of problems are solved at once (see `Batches of problems`_). It needs JAX: the
   extra ``pytenscalc[jax]``. Importing the backend switches on JAX's double precision
   (``jax_enable_x64``), a global setting of JAX. Its factorizations are dense LUs with partial
   pivoting, and an LDL without pivoting for the inertia, so it suits dense problems; on sparse
   ones it is slow.

``"c"``
   Scalarized C code, sparse, with the whole solver loop in C, compiled into a shared library that
   the class calls (as TensCalc's ``cmex2optimizeCS``). The fastest solves on small and mid-size
   problems, at the cost of the compilation, and it needs a C compiler (``cc``).

``"c-blocks"``
   C code as loop nests over blocks of entries, with the state, functions and solver loop of
   ``"c"``: the most scalable backend. Its code does not grow with the horizon of a problem (0.04 to
   3 MB of C source on the benchmarks, the same at every horizon), and its LDL is factored stage by
   stage when the Newton matrix has *stages*, the repeated blocks, one per time step, of MPC and MHE
   problems (option ``c_ldl_ordering``). A node with no rule for its blocks is written as scalar
   instructions, as on ``"c"``: the results are right but the code is larger, and the build warns
   with :class:`~pytenscalc.codegen.core.block_instructions.ScalarNodesWarning`.

The same problem on the C backend only needs another ``backend`` (this compiles a small library,
which takes about a second):

.. code-block:: python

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
   print(result.status, np.round(solver.get_outputs()["x"], 4))  # 0 [0.6 0.4 0. ]

Timing and the choice of backend
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In short: start with ``"python"`` or ``"python-scipy"`` while the formulation changes; use
``"python-sparse"`` for small and medium sparse problems without a C compiler; use ``"c"`` for the
fastest solves of small and mid-size problems, and ``"c-blocks"`` for large structured ones (MPC
and MHE over long horizons); use ``"python-scipy"`` for problems too large to scalarize, and
``"jax"`` for dense problems on GPUs and for batches.

The table summarizes the benchmarks of the repository (``benchmarks/README.md``: least squares with
1-norms, MPC and MPC-MHE problems, on one laptop with an Intel Core i7). The build is the code
generation and, for C, the compilation, paid once per problem, since the cache keeps the solver.
The solve times of a few of these problems against TensCalc, CasADi and CVXPY are in the
introduction (:doc:`intro`).

.. list-table::
   :header-rows: 1
   :widths: 2 1 5 4

   * - Backend
     - Build (s)
     - Solve
     - Use it for
   * - ``"c"``
     - 1.2-45
     - up to 2.7 times faster than TensCalc's C solvers
     - repeated solves (MPC, estimation): solves in milliseconds
   * - ``"c-blocks"``
     - 0.74-16
     - 0.78 to 1.3 times the time of ``"c"``; 0.10 to 0.20 times on the largest MPC problems
     - large structured problems, whose code on ``"c"`` takes long to build
   * - ``"python-sparse"``
     - 0.07-5.7
     - about TensCalc's MATLAB code; 27 to 76 times slower than ``"c"`` on TensCalc's examples
     - sparse problems without a C compiler
   * - ``"python-scipy"``
     - 0.03-0.37
     - 3 times slower than TensCalc's MATLAB code on small problems, faster on larger sparse ones
     - quick builds, problems too large to scalarize
   * - ``"python"``
     - 0.03-0.10
     - fine on small dense problems, very slow on sparse ones
     - small dense problems, debugging
   * - ``"jax"``
     - 0.28-1.0
     - fastest Python backend on a dense problem, 10 times slower than ``"c"`` on the CPU
     - GPUs and batches of problems

Some conclusions from the benchmarks:

- The ``c`` backend solves 27 to 76 times faster than ``python-sparse`` on TensCalc's examples,
  and up to 2.7 times faster than TensCalc's C code (about the same on the dense
  ``sls_box_400_32``), which takes 4.8 to 39 times longer to build. Use it when the same problem is
  solved many times with new parameters (model predictive control, estimation).
- The ``python-sparse`` backend is the fastest of the Python backends on sparse problems of small
  and medium size, such as those of ``examples/l1l2estimationCS.py`` and ``examples/mls.py``. Its
  build grows with the number of entries it traces (5.7 s on ``l1l2_1000``).
- The ``python-scipy`` backend builds in under a second and handles large problems with dense
  blocks, such as those of ``examples/slseq.py`` (10000 by 800 least squares, whose Newton matrix
  has a dense 800 by 800 block), where it takes 150-185 ms per Newton step. ``python-sparse`` also
  builds that example, in 4.5 to 7.7 s, since it traces only the patterns of the nodes whose
  entries it does not need, and takes 121-127 ms per Newton step; ``c`` cannot, since it
  scalarizes every node, and scalarizing :math:`2 A'A` alone takes 6.4 billion products. The dense
  ``python`` backend takes 410-450 ms per step, TensCalc's MATLAB code about 100 ms. On small
  problems ``python-scipy`` is slower than ``python-sparse``.
- The dense ``python`` backend has the shortest builds. It is about as fast as ``python-sparse`` on
  the dense ``sls_box_400_32``, but 99 times slower on the sparse ``l1l2_200``. It suits small
  problems, debugging and the first runs of a new formulation.

The tables of every backend on every problem, and how to run the benchmarks, are in
``benchmarks/README.md`` in the repository.

To time a solver, ``solve`` returns the time (``result.time``, in seconds) and the number of
Newton steps (``result.iterations``). When two backends, or two options, can take different paths,
compare the time per Newton step, ``result.time / result.iterations``, not the time per solve: on a
nonconvex problem, or in a closed loop that warm-starts each solve from the last, rounding alone can
lead to another local solution, after more or fewer steps. Compare failures only on the same
problems, solved by both from the same start.

Batches of problems
~~~~~~~~~~~~~~~~~~~

On the ``"jax"`` backend, ``solve_batch`` solves many problems of the same class at once. It takes
the values of some parameters and variables (initial values) with a leading batch dimension; the
others keep the values set in the solver, the same for every problem. The problems run together
under ``jax.vmap``, each with its own steps, status and number of iterations, until the last one
stops. The solver's own values do not change; for a ``"jax"`` build of a least-squares solver with
parameters ``A`` (``N``-by-``n``) and ``b``::

   result = solver.solve_batch({"A": As, "b": bs}, max_iter=50)  # As: (100, N, n), bs: (100, N)
   result["status"]  # one per problem
   result["iterations"]
   result["outputs"]["x"]  # shape (100, n)

The batch is split across JAX's devices (``devices``, default all of ``jax.devices()``), each
solving its share. On the CPU, JAX has a single device, which uses few of the cores for small
problems; to have one device per core, set the environment variable ``XLA_FLAGS`` before JAX is
imported::

   XLA_FLAGS=--xla_force_host_platform_device_count=6 python script.py

The cache of generated solvers
------------------------------

Generating the code of a solver, and compiling it on the C backend, takes from a fraction of a
second to minutes. pyTensCalc therefore keeps the generated code in a cache, in place of TensCalc's
pedigrees: a later call of :func:`~pytenscalc.solvers.optimize.optimize` with the same problem
loads the class from the cache, without generating or compiling anything. The same holds for
:func:`~pytenscalc.solvers.equilibrium.equilibrium` and :func:`~pytenscalc.solvers.minmax.minmax`.

The key of an entry holds the problem (the structural hashes of its expressions, so two problems
with the same shapes but different expressions differ), the options, the backend, the class name,
the C compiler (also when it comes from ``CC``) and the versions of Python, pyTensCalc, numpy,
SciPy and JAX (when installed); anything else that changes makes a new entry. Unlike TensCalc's
pedigrees, the cache is on by default. Since a change of pyTensCalc's code changes the key, an entry
is never reused by other code; to generate the code again anyway, pass ``cache=False`` or remove the
entry.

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
   virtual environment, without one of the first two, the generator raises a ``RuntimeError``.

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

.. _optimization-equilibrium:

Nash equilibria
---------------

The function :func:`tc.equilibrium <pytenscalc.solvers.equilibrium.equilibrium>` generates code to
compute a Nash equilibrium of two players, a pair of decisions from which neither player gains by
changing its own decision alone:

.. math::

   u^* \in \arg\min_u \Big\{ f_1(u, d^*, z) : F_1(u, d^*, z) \ge 0,\ G_1(u, d^*, z) = 0,\
   K(u, d^*, z) = 0 \Big\}

   d^* \in \arg\min_d \Big\{ f_2(u^*, d, z) : F_2(u^*, d, z) \ge 0,\ G_2(u^*, d, z) = 0,\
   K(u^*, d, z) = 0 \Big\}

where the variables :math:`u` of player 1, :math:`d` of player 2 and :math:`z` can include several
tensors. The *latent* variables :math:`z` appear in both minimizations and are defined by the
equalities :math:`K(u, d, z) = 0`, the latent constraints, which must have as many entries as
:math:`z`; they are not free variables of either player.

The arguments are ``objective1``, ``variables1`` and ``constraints1`` for player 1, the same with
``2`` for player 2, ``latent_variables`` and ``latent_constraints`` (equalities only), and
``parameters``, ``outputs``, ``options`` (an
:class:`~pytenscalc.solvers.options.EquilibriumOptions`), ``backend``, ``classname``, ``folder``
and ``cache`` as for :func:`~pytenscalc.solvers.optimize.optimize`. The options have the same
fields, but by default the (nonsymmetric) Newton matrix is factored with LU and no multiple of the
identity is added. The class has the same methods.

A zero-sum matrix game, in which player 1 picks a row with probabilities :math:`u`, player 2 a
column with probabilities :math:`d`, and player 1 pays :math:`u' A d` to player 2:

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
   print(solver.solve().status)  # 0
   outputs = solver.get_outputs()
   print(np.round(outputs["u"], 4), np.round(outputs["d"], 4))  # [0.4 0.6] [0.4 0.6]
   print(round(float(outputs["value"]), 4))  # 0.2

This game is zero-sum (``objective2`` is ``-objective1``), so the call warns with
:class:`~pytenscalc.solvers.equilibrium.ZeroSumWarning` that :func:`~pytenscalc.solvers.minmax.minmax`
solves it faster (see `Min-max problems`_).

A game with latent variables :math:`z = u + d`, where player 1 minimizes
:math:`\|z - 1\|^2 + \|u\|^2` and player 2 minimizes :math:`\|z + 1\|^2 + \|d\|^2`; the
equilibrium is :math:`u = 1`, :math:`d = -1`, :math:`z = 0`:

.. code-block:: python

   u = tc.variable("u", 3)
   d = tc.variable("d", 3)
   z = tc.variable("z", 3)

   LatentGame = tc.equilibrium(
       objective1=tc.norm2(z - 1) + tc.norm2(u),
       objective2=tc.norm2(z + 1) + tc.norm2(d),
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
   print(solver.solve().status)  # 0
   outputs = solver.get_outputs()
   print(np.round(outputs["u"], 4), np.round(outputs["d"], 4))  # [1. 1. 1.] [-1. -1. -1.]

The special variables of the outputs take the prefixes of the players: ``P1lambda1_``,
``P1nu1_``, ``P2lambda1_``, ``P2nu1_``, ... for the dual variables of the constraints of each
player, ``P1xnu1_``, ``P2xnu1_``, ... for those of the latent constraints, and ``mu_``, ``Hess_``,
``Lf_ux_``, ``Lg_dx_`` (the gradients of the two Lagrangians) and others, listed in the
documentation of :func:`~pytenscalc.solvers.equilibrium.equilibrium`.

The Newton matrix of an equilibrium, :math:`W`, is not symmetric, so the solver factors it with LU
by default (SciPy's ``splu`` on ``python-sparse`` and ``python-scipy``, a dense LU on ``python`` and
``jax``). For a game whose matrix is sparse, ``use_ldl=True`` (an LDL factorization of the
symmetric matrix :math:`W^\top W` of the normal equations) solves 1.4 to 4.9 times faster on
``python-sparse`` and as fast on ``python-scipy``; for a dense one, :math:`W^\top W` is dense and
LU is much faster.

Two options are only for the LU. In the C backends, whose pivots (the entries an elimination step
divides by) are fixed when the code is generated, ``lu_pivot_threshold`` (default ``1e-8``)
replaces each pivot smaller than that fraction of the largest entry of its column, keeping its
sign, so that a pivot that cancels near the solution does not stop the solver (on ``c-blocks``,
whose stage LU orders its pivots by the stages, the separate option ``stage_lu_pivot_threshold``
applies, default 0: off); ``lu_refinement_steps`` (default 2) then refines the Newton direction
with the same factors, to recover the accuracy lost. 0 turns either off.

On ``"c"``, the LU's pivot order comes from random values of the entries of :math:`W`, chosen when
the code is generated. On some problems, every such order grows the entries of the factors by many
orders of magnitude on the real matrices, and the solves fail. The argument ``typical_instance`` of
:func:`~pytenscalc.solvers.equilibrium.equilibrium`, the values of the parameters and of a start
by name, as given to the ``set_<name>`` methods, makes the generator compute :math:`W` at the start
of a solve from that instance and order the LU from its values instead. On the min-max MPC-MHE of
the TensCalc paper (``examples/tenscalc_paper/mpcmhe_arx.py``), the random order fails 18 solves of
100 at a horizon of 158 and every solve at 1000; the order from one typical instance fails none of
100, 200 and 30 at horizons 158, 398 and 1000, in about 5 Newton steps.

.. code-block:: python
   :class: no-test

   Solver = tc.equilibrium(
       ...,  # the problem, as above
       backend="c",
       typical_instance={"A": A0, "u": u_start, "d": d_start},
   )

A zero-sum game, whose ``objective2`` is ``-objective1``, is solved faster by
:func:`~pytenscalc.solvers.minmax.minmax`, whose Newton matrix is symmetric and factored with LDL,
with no typical instance to choose. For such a game,
:func:`~pytenscalc.solvers.equilibrium.equilibrium` builds the solver as written but issues a
:class:`~pytenscalc.solvers.equilibrium.ZeroSumWarning`, which gives the call of
:func:`~pytenscalc.solvers.minmax.minmax` that solves the same game. With latent variables, they
and their equalities go to one player, among that player's variables and constraints; a game
qualifies when that player's constraints do not depend on the other player's variables, directly
or through the latent equalities (:func:`~pytenscalc.solvers.equilibrium.is_zero_sum`). On the
min-max MPC-MHE of the TensCalc paper, on ``"c"``, the min-max version takes 87, 270 and 992
microseconds per Newton step at horizons of 158, 398 and 1000, against 140, 607 and 2,041 for LU
with a typical instance; ``use_ldl`` took 1,664 at 158.

Min-max problems
----------------

The function :func:`tc.minmax <pytenscalc.solvers.minmax.minmax>` generates code to solve

.. math::

   \min_u \max_d \Big\{ f(u, d) : F_u(u) \ge 0,\ G_u(u) = 0,\ F_d(u, d) \ge 0,\ G_d(u, d) = 0 \Big\}

where :math:`u` are the variables of the minimizer and :math:`d` those of the maximizer, and the
constraints of the minimizer cannot depend on :math:`d`. The arguments are ``objective``,
``min_variables``, ``max_variables``, ``min_constraints``, ``max_constraints``, and
``parameters``, ``outputs``, ``options`` (a :class:`~pytenscalc.solvers.options.MinmaxOptions`),
``backend``, ``classname``, ``folder`` and ``cache`` as for
:func:`~pytenscalc.solvers.optimize.optimize`. With ``adjust_add_eye_to_hessian=True`` (the default
is ``False`` here), the solver adjusts the multiples of the identity it adds to the Hessian from the
inertia of the Newton matrix, so that the Hessian is positive definite in :math:`u` and negative
definite in :math:`d`. This solver implements the min-max method of Chinchilla, Yang and Hespanha
only in part; :doc:`../differences` lists what is missing.

For :math:`f(u, d) = (u + d)^2 - 2 (d + 2)^2` with :math:`-1 \le d \le 1`, the maximizer picks
:math:`d = -1` for every :math:`u` near the solution, and the saddle point is :math:`u = 1`,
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
       options=tc.MinmaxOptions(verbose_level=0, adjust_add_eye_to_hessian=True),
       classname="Saddle",
   )
   solver = Saddle()
   solver.set(u=0.1, d=0.1)
   print(solver.solve(max_iter=30).status)  # 0
   outputs = solver.get_outputs()
   print(round(float(outputs["u"]), 4), round(float(outputs["d"]), 4))  # 1.0 -1.0
   print(round(float(outputs["f"]), 4))  # -2.0

The special variables of the outputs are ``minimizerlambda1_``, ``minimizernu1_``,
``maximizerlambda1_``, ``maximizernu1_``, ... for the dual variables, and ``mu_``, ``Hess_``,
``HessD_`` (the maximizer's block of the Newton matrix) and others, listed in the documentation of
:func:`~pytenscalc.solvers.minmax.minmax`.

.. _optimization-semidefinite:

Semidefinite constraints
------------------------

A constraint can also require a square matrix to be positive definite:
:func:`tc.matrix_ge(X, Y) <pytenscalc.symbolic.constraints.matrix_ge>` requires :math:`X - Y \succ
0`, and :func:`tc.matrix_le(X, Y) <pytenscalc.symbolic.constraints.matrix_le>` requires :math:`Y -
X \succ 0`. Both sides are expressions of the same square shape, which may depend on the variables
in any way (affinely in a semidefinite program, but not only). Problems with such constraints are
semidefinite programs when everything else is linear, and they appear in control (Lyapunov and
bounded-real inequalities), in relaxations of combinatorial problems and in statistics. Only
:func:`tc.optimize <pytenscalc.solvers.optimize.optimize>` accepts them.

An example
~~~~~~~~~~

The largest eigenvalue of a symmetric matrix :math:`A` is the smallest :math:`t` with
:math:`tI - A \succeq 0`:

.. math::

   \min_t \; t \quad \text{subject to} \quad tI - A \succ 0.

The constraint is written with ``tc.matrix_ge``, and the output ``Lambda1_`` (see `Special variables
in the outputs`_) returns the dual matrix of the constraint, which at the solution is
:math:`vv'` for a unit eigenvector :math:`v` of the largest eigenvalue:

.. code-block:: python

   import numpy as np
   import pytenscalc as tc

   n = 6
   a, A = tc.symmetric("A", n)  # a symmetric parameter: its free entries and the matrix
   t = tc.variable("t")
   Lambda1 = tc.variable("Lambda1_", n, n)
   LargestEigenvalue = tc.optimize(
       objective=t,
       variables=[t],
       constraints=[tc.matrix_ge(t * tc.eye(n, n), A)],
       parameters=[a],
       outputs={"t": t, "Lambda": Lambda1},
       options=tc.OptimizeOptions(verbose_level=0),
   )
   rng = np.random.default_rng(0)
   A0 = rng.standard_normal((n, n))
   A0 = (A0 + A0.T) / 2
   solver = LargestEigenvalue()
   solver.set(A=A0, t=np.abs(A0).sum() + 1)  # t above every eigenvalue: strictly feasible
   result = solver.solve()
   outputs = solver.get_outputs()
   values, vectors = np.linalg.eigh(A0)
   print(result.iterations, outputs["t"] - values[-1])
   print(np.abs(outputs["Lambda"] - np.outer(vectors[:, -1], vectors[:, -1])).max())

The solver takes 10 Newton steps; the error of the eigenvalue is about 1e-6 and that of the dual
matrix 3e-6, of the order of the solver's tolerances.

How the solver handles them
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each matrix inequality :math:`M(u) \succ 0` adds the barrier :math:`-\mu \log\det M(u)` to the
cost, which grows without bound as :math:`M` approaches a singular matrix. As for the other
inequalities, the solver works in primal-dual form: the constraint has a dual matrix
:math:`\Lambda`, symmetric and positive definite, which equals :math:`\mu M^{-1}` on the central
path (the counterpart of :math:`\lambda_i F_i(u) = \mu`), and :math:`\mathrm{tr}(\Lambda M)` adds to
:math:`\lambda' F(u)` in the duality gap.

The step of :math:`\Lambda` is eliminated from the Newton system, as in the HKM direction
(Helmberg, Kojima and Monteiro), a standard choice of Newton direction for semidefinite programs.
This adds :math:`\mathrm{tr}(M_i M^{-1} M_j \Lambda)` to the entry :math:`(i, j)` of the Hessian,
for the derivatives :math:`M_i` and :math:`M_j` of :math:`M` with respect to two entries of the
variables, so that block is dense in the variables that :math:`M` involves.

The line search shortens the step until :math:`M` and :math:`\Lambda` stay positive definite.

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
   affects nothing and the Newton matrix is singular, unless the cost sets that part, for example
   with :math:`\|X - X'\|^2` (``tc.norm2(X - X.T)``). The symmetric matrix is better: the Newton block
   of a matrix inequality, dense in the entries of :math:`X`, has about a quarter of the entries.

A strictly feasible start
   The start must satisfy every matrix inequality strictly, as for the other inequalities, since
   the barrier is infinite on the boundary; equalities need not hold at the start. A start is often
   easy to build from the problem's structure: :math:`X = I` with :math:`\mathrm{diag}(X) = 1`, a
   variable bound :math:`t` above a bound on the eigenvalues, or the solution of a Lyapunov
   equation.

Options
   Matrix inequalities need the default options ``skip_affine=True`` (no affine step, see
   :ref:`optimization-options`) and ``coupled_alphas=True`` (one step size for all the variables and duals):
   ``tc.optimize`` raises an error with others.

Log-determinants
   A cost or constraint with ``tc.logdet(tc.ldl(X))`` (such as the volume of an ellipsoid) is a
   barrier of its own, since :math:`-\log\det X` grows without bound as :math:`X` approaches a
   singular matrix, and needs no matrix inequality to keep :math:`X` positive definite.
   ``tc.ldl`` reads only the lower triangle of its argument, and so do the derivatives: declare
   :math:`X` symmetric, or, for a full :math:`X`, pass ``(X + X.T) / 2`` to use its symmetric
   part. Without a matrix inequality, the affine step (``skip_affine=False``) is allowed, and much
   faster on such problems.

Accuracy
   The solver stops at a duality gap of ``desired_duality_gap`` (default 1e-5). The errors of the
   examples below range from about 1e-8 to 1e-4, the larger ones when the solution has low rank
   (a correlation matrix with several zero eigenvalues), since the matrix's smallest eigenvalues
   are then of the order of the duality gap; lower ``desired_duality_gap`` for more digits.

Examples
~~~~~~~~

The folder ``examples/semidefinite`` has seven problems with matrix inequalities or log-determinants,
each checked against an independent solution: the largest eigenvalue above, a Lyapunov
certificate, the H-infinity norm of a linear system by the bounded-real lemma, a stabilizing state
feedback, the semidefinite relaxation of max-cut, the nearest correlation matrix and the
minimum-volume ellipsoid around points. Each is described, with its results, in
:ref:`examples-semidefinite`.
