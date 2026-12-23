.. _examples-games:

Games
=====

In a game, two players choose their variables, each to lower its own cost, which depends on the choices of
both. Two solvers find a solution, and most problems need only one of them.

.. _examples-which-game-solver:

Which solver to use
-------------------

.. list-table::
   :header-rows: 1
   :widths: 4 5 5

   * -
     - ``tc.minmax``
     - ``tc.equilibrium``
   * - The costs
     - One cost, which one player minimizes and the other maximizes (a zero-sum game)
     - A cost for each player, any two
   * - The constraints
     - The maximizer's may depend on both players' variables, the minimizer's only on its own
     - Each player's may depend on all the variables
   * - Variables that both players share
     - Written as the maximizer's, with equality constraints
     - As :term:`latent variables <latent variable>`
   * - What it finds
     - A local min-max; it reports another stationary point as ``WRONG_INERTIA``
     - A point where neither player can improve to first order; it does not check more
   * - Speed on the same zero-sum game
     - 1.6 to 2.2 times faster for each :term:`Newton step`
     -
   * - From a poor first guess
     - More fragile on nonconvex games: try a larger ``mu0`` (10)
     - Converges from more starts; on the C backends, give it a :term:`typical instance` or
       ``factorization="normal_equations"``

So use ``tc.minmax`` when one player's gain is the other's loss, and ``tc.equilibrium`` when each player has a
cost of its own. When ``tc.minmax`` ends with ``WRONG_INERTIA``, first try other starts and a larger ``mu0``.
Switching to ``tc.equilibrium`` can return the same point with ``success`` true, because it does not check
that the point is best for each player; check that yourself: fix one player's variables and solve the other
player's problem with ``tc.optimize``. The solver ``tc.equilibrium`` says so when a
game could go to the other one. The games of model predictive control in :doc:`mpc` and
:ref:`example-mpcmhe-arx` are written for both. All these games are zero-sum; for two players with
costs of their own, see the example in :ref:`optimization-equilibrium`.

Both examples of this page compute :term:`saddle points <saddle point>` of zero-sum games, ported from
TensCalc: the first with the equilibrium solver,
:func:`tc.equilibrium <pytenscalc.solvers.equilibrium_solver.equilibrium>`, on a matrix game and a
quadratic game of hundreds of variables (one written with a latent variable); the second with the min-max
solver, :func:`tc.minmax <pytenscalc.solvers.minmax_solver.minmax>`, on small games whose saddle points
are known in closed form.

.. _example-zero-sum:

Saddle points of zero-sum games
-------------------------------

In a :term:`zero-sum game`, what one player gains the other loses, and a :term:`saddle point` is a
pair of choices that neither player can improve alone. The script computes the saddle points of
three such games with the equilibrium solver: a matrix game, where each player picks one of
finitely many actions at random and chooses the probabilities, and a quadratic game written in two
ways.

.. math::

   \min_{u} \max_{d} u^\top A_1 d
   \quad \text{subject to} \quad
   \sum_i u_i = 1, \ u \ge 0, \quad \sum_j d_j = 1, \ d \ge 0

   \min_{u} \max_{d} \|u + d - 2\|^2 - 10 \|d\|^2
   \quad \text{subject to} \quad
   -1 \le u \le 1, \quad -1 \le d \le 1

In the matrix game, :math:`u` (50 entries) and :math:`d` (20 entries) are the players' probabilities
(their mixed policies) and :math:`A_1` is a random 50 by 20 matrix. The quadratic game has 200
variables per player, and the subtraction of 2 holds entry by entry. The third game is the quadratic
one with a :term:`latent variable` :math:`x = u + d` in the cost :math:`\|x - 2\|^2 - 10\|d\|^2`.

Each game is solved as a :term:`Nash equilibrium` in which player 1 minimizes the cost and player 2
minimizes its negative. The excerpt is the matrix game:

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
       backend="c",
       classname="tmp_matrixsaddle",
       folder=folder,
   )

The game with the latent variable adds ``latent_variables=[x]`` and
``latent_constraints=[x == u + d]``.

**Run it.** The script is ``examples/TCgames.py``:

.. code-block:: sh

   uv run python examples/TCgames.py

**Results.** For each game, the script prints the value (the cost at the saddle point), the exit
reason, the :term:`Newton steps <Newton step>` and the solve time. The solutions are compared with
independent ones:

* For the matrix game, it prints the value computed by SciPy's ``linprog`` with
  :math:`\max_j (A_1^\top u)_j` and :math:`\min_i (A_1 d)_i` at the solution, which bracket the
  value.
* For the quadratic games, it prints the distance to the closed form :math:`u = 1`,
  :math:`d = -1/9`, of value :math:`200 \cdot 10/9`, and, with the latent variable,
  :math:`\max |x - u - d|`.

**Notes.** This is a port of TensCalc's ``examples/TCgames.m``, with the same random matrix. The
repository's solver tests check these games, at smaller sizes, against the same references.

.. _example-small-minmax:

Small min-max problems
----------------------

In a :term:`min-max problem`, one player minimizes a cost against the worst choice of the other. The
script solves one of eight small ones, on scalar variables, with the min-max solver: they are small
enough to look at the matrices that the solver works with. The default case, 5.5, is

.. math::

   \min_{u} \max_{d,\, x} x^2 - 2 (d + 2)^2
   \quad \text{subject to} \quad
   -2 < u < 2, \quad -1 < d < 1, \quad x = u + d

whose :term:`saddle point` is :math:`u = 1`, :math:`d = -1`, with value :math:`-2`. The other cases
differ in the objective and the constraints, from no constraint and a diagonal :term:`Hessian`
(case 1) to bounds on both players. In cases 2.5, 3.5 and 5.5, the maximizer also has the variable
:math:`x`, tied to :math:`u + d` by an equality constraint.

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
           regularization="inertia_refinement",
           scale_inequalities=False,
           verbose_level=3,
       ),
       backend="python",
       classname="tmp_minmax",
   )
   solver = Minmax()
   solver.set(a=3.0, u=0.1, d=0.1)
   result = solver.solve(mu0=1.0, max_iter=30, initial_regularization=(1e-9, 1e-9, 1e-9))

Besides :math:`u`, :math:`d` and the cost, the outputs include the solver's internal
:term:`Newton matrix` (``Hess_``), its maximizer's block (``HessD_``) and the
:term:`multiples of the identity` added to the Hessians. The parameter ``a`` is declared and set,
but no case uses it.

**Options.** Both options that differ from the defaults are those of the original example. With
``regularization="inertia_refinement"``, the solver adjusts the multiples of the identity at each
step, where the default (``"fixed"``) keeps their initial values. The three values of
``initial_regularization`` are the initial multiples for the minimizer's Hessian, the maximizer's
Hessian and the equalities. With
``scale_inequalities=False``, the inequalities are not rescaled. The :term:`backend` is the dense
``"python"``, since the original example generates MATLAB code, not C.

**Run it.** The script is ``examples/minmaxTest.py``:

.. code-block:: sh

   uv run python examples/minmaxTest.py [case]

The argument ``case`` is one of ``1``, ``2``, ``2.5``, ``3``, ``3.5``, ``4``, ``5`` and ``5.5``
(the default).

**Results.** The script prints the exit reason and the :term:`Newton steps <Newton step>`, the
values of :math:`u`, :math:`d`, the added multiples of the identity and the cost, the Newton matrix, its
maximizer's block and the eigenvalues of the Newton matrix. In case 5.5, it checks the saddle point
and its value; the solver stops with success at iteration 9. To check a run, look at the exit reason and
at :math:`u` and :math:`d`; the matrices and their eigenvalues are for readers who study the method.

**Notes.** This is a port of TensCalc's ``examples/minmaxTest.m``, with the same default case and
outputs. In case 5.5, TensCalc's MATLAB backend (``class2minmaxCS``) reads the :term:`inertia` from
the diagonal of MATLAB's ``ldl``, ignoring its 2 by 2 blocks: it raises the regularization to about
10 and ends at the iteration limit (:doc:`/changes`).
