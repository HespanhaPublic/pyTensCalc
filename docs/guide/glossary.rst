Glossary
========

The terms of optimization and of pyTensCalc that the guide uses, each in a few plain words. The
guide links each term to its entry here where the term first appears on a page; the link to this
page in the menu leads here from anywhere.

.. glossary::
   :sorted:

   active
      An inequality is active at a point when it holds with equality there (the point is on its
      boundary). Only active inequalities can have nonzero :term:`dual variables <dual variable>`
      at the solution.

   affine step
      A first step in each iteration, computed but not taken (option ``affine_step``, by default on
      where the problem is known to be convex): the Newton step that
      aims straight at the exact solution, with the :term:`barrier parameter` set to 0. How far it
      gets sets how much the barrier parameter decreases, and it corrects the step actually taken
      (Mehrotra's predictor-corrector method). It usually saves iterations but fails on some
      nonconvex problems.

   backend
      The kind of code pyTensCalc generates for a solver: numpy (``"python"``, ``"python-sparse"``,
      ``"python-scipy"``) or C (``"c"``, ``"c-blocks"``). All give the same
      results up to rounding; they differ in build time and solve time.

   barrier parameter
      The number :math:`\mu` that sets how strongly the solver keeps away from the boundary of the
      inequalities. The solver replaces each inequality :math:`F_i(x) \ge 0` by a penalty
      :math:`-\mu \log F_i(x)` added to the cost, and shrinks :math:`\mu` toward 0 as it goes, so
      the solution of the penalized problem approaches the true one. Its starting value is the
      argument ``mu0`` of ``solve``.

   block
      In the backend ``"c-blocks"``, a rectangular group of entries of a tensor that the code
      handles with one loop, rather than entry by entry.

   central path
      The points that solve the penalized problem for each value of the :term:`barrier parameter`.
      The solver follows them approximately, from the start toward the solution, as the barrier
      parameter shrinks.

   convex
      A problem is convex when its cost is bowl-shaped, its equalities are linear and its
      inequalities :math:`F(x) \ge 0` have a concave :math:`F` (a region without dents). Every
      :term:`local minimum` of a convex problem is a global minimum. A problem that is not convex is
      nonconvex.

   dual variable
      A number the solver computes for each constraint (also called a Lagrange multiplier):
      :math:`\lambda_i` for an inequality, :math:`\nu_j` for an equality. At the solution, it is the
      rate at which the optimal cost would decrease if the constraint were relaxed a little. The
      optimization variables are the *primal* variables.

   duality gap
      The sum, over the inequalities, of each inequality's value times its :term:`dual variable`: a
      measure of how far the iterate still is from the exact solution. The solver stops once it is
      below the option ``gap_tolerance`` (and the other tolerances hold).

   e-graph
      A structure that holds several equivalent forms of the same expressions at once, sharing their
      common parts, so that the code generator can pick the cheapest. Its rules are the option
      ``rewrite_rules``.

   factorization
      Writing a matrix as a product of triangular matrices (and possibly a diagonal one), after
      which linear systems with that matrix are cheap to solve. LDL (:math:`L D L'`) is for symmetric
      matrices, and LU for any square matrix. The solvers factor the :term:`Newton matrix` at each
      :term:`Newton step`: with LDL when it is symmetric, or with LU, as in an
      :term:`equilibrium <Nash equilibrium>`.

   first-order optimality conditions
      The equations a solution satisfies: the gradient of the :term:`Lagrangian` is zero, the
      constraints hold, and each inequality's :term:`dual variable` is nonnegative and zero unless
      the inequality is :term:`active`. They are the constrained counterpart of "the derivative is
      zero"; the solver stops when they hold within its tolerances.

   gradient
      The vector of first derivatives of a scalar function with respect to its variables: the
      direction in which the function increases fastest.

   Hessian
      The matrix of second derivatives of a scalar function: it describes the function's curvature.

   horizon
      In :term:`MPC` and :term:`MHE`, the number of time steps the problem covers.

   inertia
      The numbers of positive, negative and zero eigenvalues of a symmetric matrix. The inertia of
      the :term:`Newton matrix` tells whether a solution is a minimum (and not a saddle point or a
      maximum); the solvers read it from the LDL :term:`factorization`.

   interior-point method
      The method of the solvers: it keeps every iterate strictly inside the inequalities (hence the
      start must satisfy them strictly), replacing them by a penalty set by the
      :term:`barrier parameter`, and takes :term:`Newton steps <Newton step>` toward the solution.

   Lagrangian
      The cost plus each constraint times its :term:`dual variable`. Its gradient is zero at a
      solution, which is the first of the :term:`first-order optimality conditions`.

   latent variable
      In a game (:term:`Nash equilibrium`, :term:`min-max problem`), a variable that no player
      chooses directly but that equality constraints tie to the players' variables, such as the
      states of a dynamical system fixed by the controls and disturbances.

   line search
      The choice of what fraction of the :term:`Newton step` to take, short enough to keep the
      iterate strictly inside the inequalities and the :term:`dual variables <dual variable>`
      positive.

   local minimum
      A point whose cost is lowest among the nearby points that satisfy the constraints, though
      perhaps not among all of them (the global minimum). On a :term:`convex` problem, every local
      minimum is global.

   matrix inequality
      A constraint that one square matrix minus another be positive definite (all the
      eigenvalues of its symmetric part positive), written with ``tc.matrix_ge`` or
      ``tc.matrix_le``. Problems with such constraints are semidefinite programs.

   MHE
      Moving horizon estimation: estimating the recent states of a system from its last
      measurements, by solving an optimization over a window of past time steps, again at each
      step.

   min-max problem
      A :term:`zero-sum game`: one player minimizes a cost that the other maximizes. Its solution
      is a :term:`saddle point`. pyTensCalc's ``tc.minmax`` solves it.

   MPC
      Model predictive control: choosing a system's next control by solving, at each time step, an
      optimization of its future behavior over a :term:`horizon`, and applying only the first
      control.

   multiples of the identity
      Small numbers added to the diagonal of the :term:`Newton matrix` (option
      ``regularization``), which ``tc.optimize`` and ``tc.minmax`` adjust
      as they go. They make the matrix safe to
      factor, and steer the steps downhill on :term:`nonconvex <convex>` problems.

   Nash equilibrium
      A solution of a game: a choice of each player's variables such that no player can lower
      their own cost by changing only their own variables. pyTensCalc's ``tc.equilibrium`` solves
      two-player games.

   Newton matrix
      The matrix of the linear system the solver solves at each :term:`Newton step`. It holds the
      :term:`Hessian` of the :term:`Lagrangian` and the derivatives of the constraints, and its
      :term:`factorization` takes most of the time of a step.

   Newton step
      One iteration of the solver: it approximates the equations of the
      :term:`first-order optimality conditions` by linear ones at the current point, solves them,
      and moves toward that solution. The number of Newton steps measures the work of a solve.

   parameter
      An input of a problem that the solver does not change: the data, set before each solve with
      the method ``set``. The variables, instead, are what the solver optimizes.

   pivot
      The entry a :term:`factorization` divides by at each of its steps. A pivot near zero makes
      the factorization inaccurate. The C backends fix the order of the pivots when they generate
      the code, so they cannot reorder them for the values of a particular solve.

   saddle point
      A point where the gradient is zero but that is neither a minimum nor a maximum: the cost
      rises in some directions and falls in others. It is the solution of a :term:`min-max problem`,
      but a wrong answer for a minimization.

   scalarized
      Code in which every entry of every tensor is computed separately, so that the entries known to
      be zero (the :term:`structural zeros <structural zero>`) are skipped. The backend ``"c"`` generates scalarized code; ``"python-sparse"``
      finds in the same way which entries it stores.

   second-order conditions
      The test that a point satisfying the :term:`first-order optimality conditions` is a minimum,
      not a :term:`saddle point` or a maximum: the cost curves upward in every direction the
      constraints allow. ``tc.optimize`` (unless the problem was proved
      convex) and ``tc.minmax`` check it with the :term:`inertia` of the Newton matrix.

   sparsity pattern
      The positions of the entries of a matrix that can be nonzero. pyTensCalc finds it when it
      builds a solver and generates code that skips the other entries.

   stage
      In problems over time such as :term:`MPC` and :term:`MHE`, the variables and constraints of
      one time step. The Newton matrix then has a repeated block per time step, which the backend
      ``"c-blocks"`` factors stage by stage.

   structural zero
      An entry of a matrix that is zero whatever the data (such as the off-diagonal entries of a
      diagonal matrix). pyTensCalc finds them symbolically and skips them in the generated code.

   typical instance
      The values of the parameters and of a start for one representative problem, given when a
      solver is built (argument ``typical_instance``). The backend ``"c"`` uses them to choose the
      order of the :term:`pivots <pivot>` of the LU, instead of random values.

   warm start
      Starting a solve from the solution of a previous, similar one (the last time step of
      :term:`MPC`, for instance), which usually saves :term:`Newton steps <Newton step>`.

   zero-sum game
      A game in which one player's cost is the negative of the other's, so one player's gain is the
      other's loss. It is a :term:`min-max problem`.

   clean exit
      What the solver prints when it succeeds: ``result.success`` is true, and the point found
      meets every :term:`tolerance`.

   feasible
      A point is feasible when it satisfies every constraint, and infeasible otherwise. A problem is
      infeasible when no point satisfies all its constraints.

   iterate
      One of the successive points that the solver tries: it starts at the initial values, and each
      iteration replaces it by a better one.

   multiplier
      Another name for :term:`dual variable`.

   regularization
      Small changes that the solver makes to its equations to keep each step computable and heading
      to a minimum; here, the :term:`multiples of the identity`.

   singular
      A square matrix is singular when it has no inverse: the linear equations it defines have no
      solution or infinitely many. It often means that something in the problem is missing or
      written twice.

   slack variable
      An extra variable that takes the place of an expression that the solver cannot handle well. Set
      equal to the expression of an inequality, and required to be nonnegative in its place, it lets
      a solve start where the original inequality does not hold. Required to be at least an absolute
      value or a norm, and minimized in its place, it keeps the problem :term:`smooth`.

   smooth
      A function without corners or jumps, whose first and second derivatives exist and vary
      continuously: ``x**2`` is smooth, ``abs(x)`` is not at 0.

   stationary point
      A point that satisfies the :term:`first-order optimality conditions`: to first order, no small
      allowed move changes the cost. It can be a minimum, a maximum or a :term:`saddle point`.

   tolerance
      How close to exact a condition must be for the solver to accept it. Smaller tolerances give more
      accurate solutions and take more steps.
