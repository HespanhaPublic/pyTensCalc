.. _examples-games:

Games
=====

In a game, two players choose their variables, each to lower its own cost, which depends on the choices of
both. The solver ``tc.minmax`` is for games in which one
player's gain is the other's loss, and ``tc.equilibrium`` for two players with costs of their own.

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

So use ``tc.minmax`` when one player's gain is the other's loss, and ``tc.equilibrium`` when each
player has a cost of its own. If you give ``tc.equilibrium`` a game that ``tc.minmax`` can solve, it
warns when it builds the solver, and the warning gives the call of ``tc.minmax`` to use instead. When ``tc.minmax`` ends with ``WRONG_INERTIA``, first try other starts and a larger ``mu0``.
Switching to ``tc.equilibrium`` can return the same point with ``success`` true, because it does not check
that the point is best for each player; check that yourself: fix one player's variables and solve the other
player's problem with ``tc.optimize``.  The games of model predictive control in :doc:`mpc` and
:ref:`example-mpcmhe-arx` are written for both. All these games are zero-sum; in
:ref:`example-cournot`, each player has a cost of its own.

The first example of this page is a game in which each player has its own cost, for
:func:`tc.equilibrium <pytenscalc.solvers.equilibrium_solver.equilibrium>`. The other two, ported from
TensCalc, compute :term:`saddle points <saddle point>` of zero-sum games: one with ``tc.equilibrium``, on
a matrix game and a quadratic game of hundreds of variables, whose solutions can be checked (for
these, ``tc.minmax`` would be faster, as the warning printed by ``tc.equilibrium`` says); the last with
:func:`tc.minmax <pytenscalc.solvers.minmax_solver.minmax>`, on small games whose saddle points are
known in closed form.

.. _example-cournot:

Two competing firms
-------------------

Two firms sell the same product in 3 markets, and each chooses how much to sell in each. The more
they sell in a market, the lower its price. Firm :math:`i` wants the largest profit of its own, given
what the other sells:

.. math::

   \max_{q_i} \sum_j \big(a_j - b_j (q_{1j} + q_{2j}) - c_{ij}\big) \, q_{ij}
   \quad \text{subject to} \quad
   q_{ij} \ge 0, \quad \sum_j q_{ij} \le K_i

In market :math:`j`, :math:`a_j` is the price when nothing is sold and :math:`b_j` how much each unit
sold lowers it; a unit costs firm :math:`i` the amount :math:`c_{ij}`, and the firm can make at most
:math:`K_i` units. We look for a :term:`Nash equilibrium`: quantities from which neither firm gains by
changing only its own. Economists call this Cournot's model. What one firm gains is not what the other
loses, so the game is not zero-sum.

.. code-block:: python
   :class: no-test

   price = a - b * (q1 + q2)
   profit1 = tc.sum((price - c1) * q1)
   profit2 = tc.sum((price - c2) * q2)
   Cournot = tc.equilibrium(
       objective1=-profit1,  # each player minimizes its objective
       objective2=-profit2,
       variables1=[q1],
       variables2=[q2],
       constraints1=[q1 >= 0, tc.sum(q1) <= capacity1],
       constraints2=[q2 >= 0, tc.sum(q2) <= capacity2],
       parameters=[a, b, c1, c2, capacity1, capacity2],
       outputs={"q1": q1, "q2": q2, "price": price, "profit1": profit1, "profit2": profit2},
       backend="python",
       classname="Cournot",
   )

**Run it.** The script is ``examples/cournot.py``:

.. code-block:: sh

   uv run python examples/cournot.py

**Results.** The script solves the game twice, with the same solver:

- With capacities that do not limit the firms, the solution is known,
  :math:`q_{1j} = (a_j - 2 c_{1j} + c_{2j}) / (3 b_j)` and the same for firm 2 with the costs exchanged.
  The solver's quantities match it within :math:`10^{-6}`.
- When firm 1 can make only 3 units instead of the 8.2 that it sold, its profit falls from 21.2 to 11.3,
  the prices rise, and firm 2 sells more (11.8 units instead of 9.2) and earns more (39.6 instead of
  24.2).

The solver does not check that each firm's quantities are its best ones, so the script does: with the
other firm's quantities fixed, SciPy's ``minimize`` finds no profit larger by more than
:math:`10^{-4}`.

**Notes.** Written for pyTensCalc. A test checks both cases on every :term:`backend`.

.. _example-zero-sum:

Saddle points of zero-sum games
-------------------------------

In a :term:`zero-sum game`, what one player gains the other loses, and a :term:`saddle point` is a
pair of choices that neither player can improve alone. The script computes the saddle points of
three such games with the equilibrium solver: a matrix game, where each player picks one of
finitely many actions at random and chooses the probabilities, and a quadratic game written in two
ways.

.. math::

   \min_{u} \max_{d} u^\top A d
   \quad \text{subject to} \quad
   \sum_i u_i = 1, \ u \ge 0, \quad \sum_j d_j = 1, \ d \ge 0

   \min_{u} \max_{d} \|u + d - 2\|^2 - 10 \|d\|^2
   \quad \text{subject to} \quad
   -1 \le u \le 1, \quad -1 \le d \le 1

In the matrix game, :math:`u` (50 entries) and :math:`d` (20 entries) are the players' probabilities
(their mixed policies) and :math:`A` is a random 50 by 20 matrix. The quadratic game has 200
variables per player, and the subtraction of 2 holds entry by entry. The third game is the quadratic
one with a :term:`latent variable` :math:`x = u + d` in the cost :math:`\|x - 2\|^2 - 10\|d\|^2`.

Each game is solved as a :term:`Nash equilibrium` in which player 1 minimizes the cost and player 2
minimizes its negative. The excerpt is the matrix game:

.. code-block:: python
   :class: no-test

   J = u @ A @ d

   MatrixSaddle = tc.equilibrium(
       objective1=J,
       objective2=-J,
       variables1=[u],
       variables2=[d],
       constraints1=[tc.sum(u) == 1, u >= 0],
       constraints2=[tc.sum(d) == 1, d >= 0],
       parameters=[A],
       outputs={"u": u, "d": d, "J": J},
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
  :math:`\max_j (A^\top u)_j` and :math:`\min_i (A d)_i` at the solution, which bracket the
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
       objective=x**2 - 2 * (d + 2) ** 2,
       min_variables=[u],
       max_variables=[d, x],
       min_constraints=[u > -2, u < 2],
       max_constraints=[d > -1, d < 1, x == u + d],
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
   solver.set(u=0.1, d=0.1, x=0.1)
   result = solver.solve(mu0=1.0, max_iter=30, initial_regularization=(1e-9, 1e-9, 1e-9))

Besides :math:`u`, :math:`d` and the cost, the outputs include the solver's internal
:term:`Newton matrix` (``Hess_``), its maximizer's block (``HessD_``) and the
:term:`multiples of the identity` added to the Hessians.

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

Timings
-------

The table gives the time of one solve, in ms, from the start of each script, and that of one
:term:`Newton step` of the backend ``"c"``: medians of repeated solves, in December 2026, on a
MacBook Pro with an Intel Core i7-8850H (those of ``"python-sparse"`` vary by up to a factor of 2). The script of the last example
uses the backend ``"python"``; here it is built with the others.

.. list-table::
   :header-rows: 1
   :widths: 8 2 2 3 2 3

   * - Problem and size
     - Newton steps
     - ``"c"``
     - ``"c"``, per Newton step
     - ``"c-blocks"``
     - ``"python-sparse"``
   * - :ref:`example-cournot`: 3 markets
     - 12
     - 0.0079
     - 0.00066
     - 0.0070
     - 14.0
   * - :ref:`example-zero-sum`: matrix game, 50 by 20
     - 20
     - 0.59
     - 0.030
     - 0.41
     - 49.8
   * - :ref:`example-zero-sum`: quadratic game, 200 variables per player
     - 10
     - 0.28
     - 0.028
     - 0.20
     - 27.4
   * - :ref:`example-zero-sum`: the same, with a latent variable
     - 10
     - 0.33
     - 0.033
     - 0.29
     - 34.5
   * - :ref:`example-small-minmax`: case 5.5
     - 9
     - 0.0062
     - 0.00069
     - 0.0075
     - 14.6
