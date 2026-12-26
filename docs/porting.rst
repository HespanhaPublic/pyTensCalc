Guide for CasADi and CVXPY users
================================

This page is for readers who know `CasADi <https://web.casadi.org>`_ or `CVXPY
<https://www.cvxpy.org>`_ and want to write the same optimization in pytenscalc. It explains the
ideas that differ, then translates each tool's names, with a worked example per tool. The
repository's ``benchmarks/`` folder holds more pairs: the same problems in pyTensCalc
(``bench_pytenscalc.py``) and in CVXPY (``bench_cvxpy.py``), written by hand, and in CasADi
(``bench_casadi.py``), built from pyTensCalc's expressions.

The pyTensCalc examples on this page use:

.. code-block:: python

   import numpy as np

   import pytenscalc as tc

What changes
------------

**A solver per problem family.** pyTensCalc generates the code of a solver for one problem, with
symbols for all the data, and returns it as a class: generating the code (and, with
``backend="c"``, compiling it) takes from a fraction of a second to minutes, once; each solve then
only sets values and runs the generated code. CasADi's ``nlpsol`` with parameters ``p`` and CVXPY's
parametrized problems (disciplined parametrized programming, DPP) work the same way, but in pyTensCalc everything that may change between
solves must be a parameter, since the problem's expressions are fixed when the code is generated.
The generated solvers are cached (see :doc:`guide/optimization`, "The cache of generated
solvers"), so building the same problem again in a later session loads it.

**Variables and parameters are the same kind of symbol.** Both are created with ``tc.variable``;
the call to :func:`tc.optimize <pytenscalc.solvers.optimize_solver.optimize>` says which are optimized
(``variables``) and which are given (``parameters``). Their values, and the initial values of the
optimization variables, are set on the solver instance by name.

**Tensors, as numpy.** A variable has any number of dimensions (``tc.variable("x", 3)`` is a vector
of shape ``(3,)``, not a 3 by 1 matrix), and indexing, slicing and ``reshape`` follow numpy
(row-major order); there is no broadcasting, except of scalars. ``*`` multiplies entry by entry,
``@`` is the matrix product.

**Constraints are comparisons.** ``==``, ``>=`` and ``<=`` between expressions build the
constraints, entry by entry; bounds on a variable are constraints too (``x >= 0``).

**A primal-dual interior-point method, with exact derivatives.** pyTensCalc computes the gradient
and the Hessian symbolically and solves with an interior-point method (described in
:doc:`guide/optimization`), as IPOPT in CasADi or Clarabel in CVXPY. Two consequences:

- the initial value must satisfy every inequality strictly (equalities need not hold at the start);
  the solver stops at once from a point that violates an inequality or lies on its boundary, unless
  the inequality is moved onto a slack variable (see :ref:`optimization-slack-start`);
- the cost and constraints must be smooth where the solution lies, so absolute values, 1-norms,
  infinity norms and maxima are written with slack variables and inequalities (see
  :ref:`optimization-smoothness`).

**Convexity is not required.** pyTensCalc accepts nonconvex problems, as CasADi. It tries to prove a
minimization convex, with CVXPY's rules, to leave out checks that a convex problem does not need
and to take the affine step, which usually saves Newton steps (:doc:`guide/optimization`, "Convex
problems"). With its default options,
the optimization solver seeks a local minimum, a point that satisfies the second-order conditions:
whenever the Hessian has zero or negative curvature in a direction that the constraints allow, it
adds a larger multiple of the identity to it (the option ``regularization``), so that its steps go
downhill, and it stops only once that multiple is small again. If it still stops at a point that is
not a local minimum, it reports the reason
``WRONG_INERTIA`` (the option ``check_inertia``, on by default).

**Beyond minimization.** :func:`tc.equilibrium <pytenscalc.solvers.equilibrium_solver.equilibrium>` and
:func:`tc.minmax <pytenscalc.solvers.minmax_solver.minmax>` compute Nash equilibria and min-max solutions
with the same kind of solver; neither CasADi's ``nlpsol`` nor CVXPY poses them.

**Familiar names.** ``tc.quad_form``, ``tc.sumsqr``, ``tc.dot``, ``tc.multiply``,
``tc.fmax``, ``tc.fmin``, ``tc.vertcat`` and ``tc.horzcat`` take CVXPY's and CasADi's names; each
returns the same expression as the pyTensCalc operation the tables below give.

From CasADi
-----------

CasADi builds a graph of symbolic matrices (``SX``, ``MX``) and hands it to a solver, usually IPOPT,
through ``Opti`` or ``nlpsol``. The table translates the ``Opti`` stack; ``nlpsol``'s ``x``, ``p``,
``f`` and ``g`` map to the same arguments.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - CasADi
     - pyTensCalc
   * - ``opti = ca.Opti()``
     - nothing: the problem is the arguments of ``tc.optimize``
   * - ``x = opti.variable(n, m)``
     - ``x = tc.variable("x", n, m)``, listed in ``variables=[...]``
   * - ``p = opti.parameter(n)``
     - ``p = tc.variable("p", n)``, listed in ``parameters=[...]``
   * - ``opti.minimize(f)``
     - ``objective=f``
   * - ``opti.subject_to(g == 0)``, ``opti.subject_to(h <= 0)``
     - ``constraints=[g == 0, h <= 0, ...]``
   * - ``opti.subject_to(opti.bounded(lb, x, ub))``; ``nlpsol``'s ``lbx``, ``ubx``
     - ``x >= lb, x <= ub`` among the constraints
   * - ``nlpsol``'s ``g`` with ``lbg``, ``ubg``
     - an equality where ``lbg == ubg``, otherwise one inequality per finite bound
   * - ``opti.solver("ipopt", options)``
     - ``tc.optimize(..., options=tc.OptimizeOptions(...), backend="c")``, which returns a class;
       ``solver = TheClass()``
   * - ``opti.set_value(p, value)``
     - ``solver.set(p=value)``
   * - ``opti.set_initial(x, value)``
     - ``solver.set(x=value)`` (required: there is no default initial value)
   * - ``sol = opti.solve()``
     - ``result = solver.solve()``; ``result.success`` tells whether it succeeded (it raises no error)
   * - ``sol.value(x)``, ``sol.value(f)``
     - ``solver.get_outputs()["x"]``, for the expressions given as ``outputs={"x": x, ...}``
       when the class is built
   * - ``sol.value(opti.dual(constraint))``
     - an output: create ``lambda1_ = tc.variable("lambda1_", shape)``, with the shape of the first
       inequality, and list it in ``outputs``; ``lambda2_``, ... are those of the next inequalities, and
       ``nu1_``, ``nu2_``, ... those of the equalities, counted separately (see
       :doc:`guide/optimization`, "Special variables in the outputs")
   * - ``ca.mtimes(A, x)``, ``A @ x``; ``A * x``
     - ``A @ x``; ``A * x`` (entry by entry, as in CasADi)
   * - ``ca.sumsqr(e)``, ``ca.dot(a, b)``
     - ``tc.sumsqr(e)`` (or ``tc.sum_squares(e)``: the sum of squares, without a square root), ``tc.dot(a, b)`` (``tc.sum(a * b)``)
   * - ``ca.sum1``, ``ca.sum2``
     - ``tc.sum(e, 0)``, ``tc.sum(e, 1)``
   * - ``ca.vertcat(a, b)``, ``ca.horzcat(a, b)``
     - ``tc.vertcat(a, b)``, ``tc.horzcat(a, b)`` (``tc.concatenate([a, b], axis=0)``, ``axis=1``:
       vectors, CasADi's columns, stack into a longer vector or become a matrix's columns)
   * - ``ca.reshape(e, n, m)`` (column-major)
     - ``tc.reshape(e, (n, m))`` (row-major)
   * - ``ca.sin``, ``ca.exp``, ``ca.sqrt``, ...
     - ``tc.sin``, ``tc.exp``, ``tc.sqrt``, ...
   * - ``ca.fmax``, ``ca.fmin``
     - ``tc.fmax``, ``tc.fmin`` (``tc.maximum``, ``tc.minimum``), but not smooth: better slack
       variables and inequalities
   * - ``ca.fabs``, ``ca.norm_1``
     - not smooth: slack variables and inequalities, where the cost pushes the slack down
       (:ref:`optimization-smoothness`)
   * - ``ca.if_else(c > 0, a, b)``
     - no direct counterpart; a smooth approximation is ``w * a + (1 - w) * b`` with
       ``w = tc.sigmoid(k * c)`` and a large number ``k``

What CasADi has and pyTensCalc does not: functions and integrators inside the graph (``Function``,
``integrator``), callbacks, quasi-Newton Hessians, and solvers other than its own (the Hessian is
always exact). Dynamics are written explicitly, as equalities between consecutive states.

The example below is a model predictive control (MPC) of a double integrator, with position
:math:`p`, velocity :math:`v` and a bounded acceleration :math:`u`: over :math:`T` steps of
duration :math:`\delta`, minimize :math:`\sum_k p_k^2 + 0.1 \sum_k u_k^2` from the measured state
:math:`x_0`, with :math:`|u_k| \le 1`. In CasADi:

.. code-block:: python
   :class: no-test

   import casadi as ca
   import numpy as np

   T, dt = 20, 0.1
   opti = ca.Opti()
   x = opti.variable(2, T + 1)  # states: position and velocity
   u = opti.variable(1, T)  # accelerations
   x0 = opti.parameter(2)  # measured state
   opti.minimize(ca.sumsqr(x[0, :]) + 0.1 * ca.sumsqr(u))
   opti.subject_to(x[:, 0] == x0)
   opti.subject_to(x[0, 1:] == x[0, :-1] + dt * x[1, :-1])
   opti.subject_to(x[1, 1:] == x[1, :-1] + dt * u)
   opti.subject_to(opti.bounded(-1, u, 1))
   opti.solver("ipopt")

   opti.set_value(x0, [1.0, 0.0])
   sol = opti.solve()
   print(np.round(sol.value(u)[:3], 4))  # [-1. -1. -1.]

In pyTensCalc, the controls are a vector (shape ``(T,)``, not 1 by :math:`T`), the bounds two
inequalities, and the initial values of ``x`` and ``u`` are given. The build warns that the last velocity
and the last control affect nothing in the cost; this is harmless here:

.. code-block:: python

   T, dt = 20, 0.1
   x = tc.variable("x", 2, T + 1)  # states: position and velocity
   u = tc.variable("u", T)  # accelerations
   x0 = tc.variable("x0", 2)  # measured state
   J = tc.sum_squares(x[0, :]) + 0.1 * tc.sum_squares(u)

   DoubleIntegratorMPC = tc.optimize(
       objective=J,
       variables=[x, u],
       constraints=[
           x[:, 0] == x0,
           x[0, 1:] == x[0, :-1] + dt * x[1, :-1],
           x[1, 1:] == x[1, :-1] + dt * u,
           u >= -1,
           u <= 1,
       ],
       parameters=[x0],
       outputs={"x": x, "u": u, "J": J},
       options=tc.OptimizeOptions(verbose_level=0),
       classname="DoubleIntegratorMPC",
   )

   solver = DoubleIntegratorMPC()
   solver.set(x0=np.array([1.0, 0.0]), x=np.zeros((2, T + 1)), u=np.zeros(T))
   result = solver.solve()
   print(result.success)  # True
   outputs = solver.get_outputs()
   print(np.round(outputs["u"][:3], 4))  # [-1. -1. -1.]

The class takes ``backend="c-blocks"`` (or ``"c"``, for small problems) for compiled code, the choice
for repeated solves (see
:doc:`guide/optimization`, "Types of code"); the default, ``"python"``, needs no compiler.

**Warm starts.** The solver never changes the values it was given, so each ``solve`` starts from
the values last set. A warm start sets them from the last solution, as ``opti.set_initial(x,
sol.value(x))`` does, but must move the start strictly inside the inequalities: here the controls
at the bounds :math:`\pm 1` are pulled back to :math:`\pm 0.9`. It also needs a small ``mu0``, or the solver
first moves away from the start (see :ref:`optimization-repeated-solves`).

.. code-block:: python

   new_state = outputs["x"][:, 1]  # the state after the first control is applied
   solver.set(
       x0=new_state,
       x=np.hstack([outputs["x"][:, 1:], outputs["x"][:, -1:]]),  # shifted
       u=np.clip(np.append(outputs["u"][1:], 0.0), -0.9, 0.9),  # shifted, inside the bounds
   )
   result = solver.solve(mu0=1e-2)
   print(result.success)  # True

The examples ``examples/mpc_*.py`` compute such warm starts as outputs of the solver itself.

From CVXPY
----------

CVXPY checks that a problem is convex by its rules (disciplined convex programming, DCP), rewrites
it into a conic program and passes that to a solver such as Clarabel, OSQP or SCS. pyTensCalc does
none of this rewriting: the problem is solved as written, with its derivatives.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - CVXPY
     - pyTensCalc
   * - ``x = cp.Variable(n)``, ``cp.Variable((n, m))``
     - ``x = tc.variable("x", n)``, ``tc.variable("x", n, m)``, listed in ``variables=[...]``
   * - ``p = cp.Parameter(n)``; ``p.value = value``
     - ``p = tc.variable("p", n)``, listed in ``parameters=[...]``; ``solver.set(p=value)``
   * - ``cp.Parameter(n, nonneg=True)``
     - ``tc.variable("p", n, nonneg=True)``
   * - ``cp.Minimize(f)``, ``cp.Maximize(f)``
     - ``objective=f``, ``objective=-f``
   * - ``constraints = [A @ x == b, x >= 0]``
     - the same list, as ``constraints=[...]``
   * - ``X >> Y``, ``X << Y``
     - ``tc.matrix_ge(X, Y)``, ``tc.matrix_le(X, Y)`` (:ref:`optimization-semidefinite`); ``X >= Y``
       is entry by entry, as in CVXPY
   * - ``problem = cp.Problem(objective, constraints)``
     - ``TheClass = tc.optimize(...)``; ``solver = TheClass()``
   * - ``problem.solve(solver=cp.CLARABEL)``
     - ``result = solver.solve()`` (after ``solver.set(...)`` with the parameters and an initial
       value of the variables)
   * - ``problem.status``
     - ``result.reason`` (and ``result.success``)
   * - ``x.value``, ``problem.value``
     - ``solver.get_outputs()["x"]``, ``solver.get_outputs()["J"]``, for ``outputs={"x": x, "J":
       J}``
   * - ``constraint.dual_value``
     - an output made with ``tc.variable("lambda1_", shape)`` or ``"nu1_"``, ... (see
       :doc:`guide/optimization`, "Special variables in the outputs")
   * - ``cp.sum_squares(e)``, ``cp.quad_form(x, P)``
     - ``tc.sum_squares(e)``, ``tc.quad_form(x, P)`` (``tc.sum_squares(x, P)``)
   * - ``cp.quad_over_lin(e, t)``
     - ``tc.quad_over_lin(e, t)``, with the constraint ``t >= 0``, which CVXPY adds by itself
   * - ``cp.multiply(a, b)``, ``cp.square(e)``, ``a @ b``, ``cp.sum(e)``
     - ``tc.multiply(a, b)`` (``a * b``), ``tc.square(e)``, ``a @ b``, ``tc.sum(e)``
   * - ``cp.hstack``, ``cp.vstack``
     - ``tc.hstack``, ``tc.vstack`` (as numpy: ``tc.hstack`` of vectors is a longer vector)
   * - ``cp.exp``, ``cp.log``, ``cp.sqrt``, ...
     - ``tc.exp``, ``tc.log``, ``tc.sqrt``, ...
   * - ``cp.norm1(e)``, ``cp.abs(e)``, ``cp.norm_inf(e)``, ``cp.maximum``, ``cp.pos``
     - not smooth: slack variables and inequalities, as CVXPY's own rewriting does

**Parameters anywhere.** DPP lets a parameter multiply only an expression without parameters, so a
CVXPY model often precomputes products of data as parameters of their own (a weight times a
matrix, the square root of a weight in a sum of squares). In pyTensCalc a parameter can appear
anywhere, in products with other parameters or inside nonlinear functions: ``tc.sum(w * (A @ x -
b) ** 2)`` with parameters ``w``, ``A`` and ``b`` is fine.

**An initial value.** CVXPY needs none; pyTensCalc needs one strictly inside the inequalities. For
the slack variables of a 1-norm, a large value does it (below, :math:`v = 1` with :math:`x = 0`).

The example below is a lasso with a box, :math:`\min_x \|A x - b\|_2^2 + \gamma \|x\|_1` with
:math:`x \le 1`. In CVXPY:

.. code-block:: python
   :class: no-test

   import cvxpy as cp
   import numpy as np

   m, n = 30, 10
   rng = np.random.default_rng(0)
   A0, b0 = rng.standard_normal((m, n)), rng.standard_normal(m)

   A = cp.Parameter((m, n))
   b = cp.Parameter(m)
   gamma = cp.Parameter(nonneg=True)
   x = cp.Variable(n)
   problem = cp.Problem(cp.Minimize(cp.sum_squares(A @ x - b) + gamma * cp.norm1(x)), [x <= 1])

   A.value, b.value, gamma.value = A0, b0, 2.0
   problem.solve(solver=cp.CLARABEL)
   print(round(problem.value, 4))  # 22.0343

In pyTensCalc the 1-norm becomes the sum of slack variables :math:`v` with :math:`-v \le x \le v`:

.. code-block:: python

   def build_solver(m, n):
       A = tc.variable("A", m, n)
       b = tc.variable("b", m)
       gamma = tc.variable("gamma", nonneg=True)
       x = tc.variable("x", n)
       v = tc.variable("v", n)  # slack variables of the 1-norm
       J = tc.sum_squares(A @ x - b) + gamma * tc.sum(v)

       return tc.optimize(
           objective=J,
           variables=[x, v],
           constraints=[x <= v, -v <= x, x <= 1],
           parameters=[A, b, gamma],
           outputs={"x": x, "J": J},
           options=tc.OptimizeOptions(verbose_level=0),
           classname="Lasso",
       )


   m, n = 30, 10
   rng = np.random.default_rng(0)
   A, b = rng.standard_normal((m, n)), rng.standard_normal(m)

   Lasso = build_solver(m, n)
   solver = Lasso()
   solver.set(A=A, b=b, gamma=np.array(2.0), x=np.zeros(n), v=np.ones(n))
   result = solver.solve()
   print(result.success)  # True
   print(round(float(solver.get_outputs()["J"]), 4))  # 22.0343

The cost agrees with CVXPY's to the solvers' tolerances: pyTensCalc stops when its duality gap is
below ``gap_tolerance`` (default ``1e-5``), so its cost may exceed the optimum by about as
much; tighten that option, and ``gradient_tolerance`` and ``equalities_tolerance``, for more digits.
