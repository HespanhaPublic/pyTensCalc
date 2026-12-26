.. _examples-mpc:

Model predictive control and estimation
=======================================

These examples control a system over time. In model predictive control (:term:`MPC`), the controller
plans its next moves by solving an optimization problem over a :term:`horizon`, applies the first
move, and solves again at the next sampling time from the new state. The two MPC-MHE examples do not
measure the whole state, and estimate it in the same problem (moving-horizon estimation,
:term:`MHE`). The last example studies the worst disturbance of a linear system. More problems over
time are on other pages: :ref:`example-mpc-arx`, :ref:`example-mpcmhe-arx`, :ref:`example-lqr` (when to
keep the states as variables) and :ref:`example-covariance-steering`.

**What the MPC and MPC-MHE scripts do.** Each runs a closed loop. A solver, generated once, computes
the control (and, for MPC-MHE, the state estimate) from new data at each sampling time. The control
then drives the continuous-time model for one sampling time, integrated by
``scipy.integrate.solve_ivp`` with the method ``RK23``. Each solve starts from the solution of the
previous one, shifted by one sample (a :term:`warm start`), except in the quadcopter's MPC, which
builds a new start each time. The costs are integrals over the horizon, computed by the trapezoidal
rule. The :term:`backend` is ``"c"``, whose C code solves problems of this size in milliseconds.
The optional argument ``<example>_tenscalc.mat`` only compares the results with those of TensCalc, the
MATLAB toolbox; leave it out otherwise (`Notes on the ports and the tests`_).

**What they print and plot.** Each prints a summary of the closed loop: the cost and
:term:`Newton steps <Newton step>` of the first solve, the range of Newton steps of the later ones,
the median and maximum solve times, and quantities of the trajectory. With ``--plot``, a script also
saves figures (the last solution, the closed loop, the solver's statistics) in ``plots/<example>``, or
in the folder given, and ``--show`` displays them as well. The figures need matplotlib, in the
dependency group ``examples``.

.. _example-mpc-dcmotor:

MPC of a DC motor
-----------------

A DC motor turns its shaft so that the angle tracks a square wave, while its state and its voltage
stay within bounds. This is the simplest MPC of the page (linear dynamics, quadratic cost), and a good
one to start from.

.. math::

   \min_{u,\,x} \int_0^{(T-1)T_s} (x_1 - r)^2 \, dt + \lambda_u \int u^2 \, dt

   \text{subject to} \quad
   x_{i+1} = x_i + T_s \begin{bmatrix} x_{2,i} \\ p\, x_{2,i} + k\, u_i \end{bmatrix},
   \quad x(0) = x_\text{init},
   \quad x_\text{min} \le x_i \le x_\text{max}\ (i \ge 2),
   \quad u_\text{min} \le u_i \le u_\text{max}

The state :math:`x = (x_1, x_2)` holds the shaft's angle and angular velocity at the :math:`T = 30`
samples of the horizon, :math:`u` the input voltages at the first :math:`T - 1`, and :math:`r` the
reference angle :math:`-0.35\,\mathrm{sign}(\sin(0.5 t))`. The index :math:`i` counts the samples:
:math:`x_i` is the whole state at sample :math:`i`, :math:`x_{2,i}` its second entry, and
:math:`x(0)` the state at the first sample, at time 0. The motor has the pole :math:`p = -2`
and the gain :math:`k = 1`; the dynamics are discretized by forward Euler with
:math:`T_s = 0.1`, and :math:`\lambda_u = 1/50`. The bounds are :math:`\pm 0.4` on the angle,
:math:`\pm 0.3` on the velocity and :math:`\pm 1` on the voltage, and the loop starts at
:math:`(0.2, 0.2)`. The :term:`Newton matrix` is block banded, the structure of MPC problems.

.. code-block:: python
   :class: no-test

   dynamics = [
       x[:, 1:] == x[:, :-1] + Ts * tc.vstack([x[1, :-1], p * x[1, :-1] + k * u[0, :]]),
       x[:, 0] == xinit,
   ]
   constraints = [
       x[:, 1:] >= tc.repmat(min_x, [1, T - 1]),  # constraints only on future states
       x[:, 1:] <= tc.repmat(max_x, [1, T - 1]),
       u >= tc.repmat(min_u, [1, T - 1]),  # constraints on all controls
       u <= tc.repmat(max_u, [1, T - 1]),
   ]
   J = ts.integral((x[0, :] - ref) ** 2, Ts) + lambda_u * ts.integral(tc.sum(u**2, axis=0), Ts)

   tc.optimize(
       objective=J,
       variables=[u, x],
       constraints=dynamics + constraints,
       parameters=[Ts, p, k, xinit, ref, min_x, max_x, min_u, max_u, lambda_u],
       outputs={"J": J, "u": u, "x": x, "xWarm": x_warm, "uWarm": u_warm, ...},
       backend="c",
       classname=classname,
       folder=folder,
   )

The outputs ``xWarm`` and ``uWarm`` are the solution shifted by one sample and moved away from the
bounds: the starting point of the next solve, computed by the generated code. The script solves with
a small initial :term:`barrier parameter`, ``mu0=1e-3``, as suits a warm start
(:ref:`optimization-repeated-solves`).

**Run it.** The script is ``examples/mpc_dcmotor.py``:

.. code-block:: sh

   uv run python examples/mpc_dcmotor.py [mpc_dcmotor_tenscalc.mat] [--plot [FOLDER]] [--show]

**Results.** The closed loop runs 150 steps, and stops with an error if a solve fails. The first
solve, from a random start, takes 9 Newton steps (see `Timings`_). The summary ends with the cost at
the last step and the range of the angle.

.. figure:: figures/mpc_dcmotor_closed_loop.png
   :width: 80%
   :alt: Closed loop of the MPC of the DC motor

   The closed loop of the MPC of the DC motor: the angle follows the square wave of the reference,
   while the velocity and the voltage stay within their bounds.

**Notes.** The script ports ``examples/mpcmhe/mpc_dcmotor.m``, with as many steps and MATLAB's random
numbers for the first start. Given TensCalc's results, it compares the first solve's cost, Newton
steps and solution, and along the loop the costs, the first controls, the states and the Newton
steps. The tests check the first solve, at horizon 8, against SciPy's SLSQP on the controls alone.
The benchmark is ``mpc_dcmotor_30``.

.. _example-mpc-quadcopter:

MPC of a quadcopter
-------------------

A quadcopter flies to a desired position, with bounds on its thrust and a minimum altitude. The
example shows nonlinear constraints (the bounds are on the length of the thrust vector) and a problem
written with positions only, whose velocities and accelerations follow by differentiation.

.. math::

   \min_{p,\,u,\,s} \int \|p - p_d\|^2 \, dt + \lambda_v \int \|v - v_d\|^2 \, dt
       + \lambda_\text{thrust} \int \|u\| \, dt

   \text{subject to} \quad
   a_i = -b_\text{drag}\, v_i + g + u_i,
   \quad p(0) = p_\text{init}, \quad v(0) = v_\text{init},
   \quad \|u_i\| \ge m_\text{min},
   \quad m_\text{max} - \|u_i\| = s_i, \quad s_i > 0,
   \quad p_{3,i} < -h_\text{min}

The positions :math:`p_i \in \mathbb{R}^3`, in North-East-Down coordinates (:math:`p_3 < 0` is
above the ground), and the thrusts :math:`u_i \in \mathbb{R}^3` in the inertial frame are the
variables at the :math:`T = 100` samples of the horizon (:math:`T_s = 0.02`). The velocities
:math:`v_i` and the accelerations :math:`a_i` are the derivatives of the piecewise-quadratic
interpolation of :math:`p`. The thrust's magnitude :math:`\|u_i\|` lies between
:math:`m_\text{min} = 5` and :math:`m_\text{max} = 20`, and makes the problem nonlinear. The other
values are :math:`g = (0, 0, 9.8)`, :math:`b_\text{drag} = 0.1`, :math:`h_\text{min} = -0.1`,
:math:`p_d = (0, 5, -2.5)`, :math:`v_d = 0` and :math:`\lambda_v = \lambda_\text{thrust} = 0.05`.
The quadcopter starts at rest at the origin; the minimum altitude is slightly below the ground, so that this
start is strictly inside the constraint.

The upper bound on the thrust goes through the :term:`slack variable` :math:`s` (``positive2`` in the
code). The solver must start strictly inside the inequalities, and with the slack it only needs
:math:`s_i > 0`: the first thrusts may exceed the bound (:ref:`optimization-slack-start`).

.. code-block:: python
   :class: no-test

   v = ts.derivative(p, Ts)  # velocity, shape: (3, T)
   a = ts.derivative2(p, Ts)  # acceleration, shape: (3, T)
   dynamics = [a == -b_drag * v + g + u, p[:, 0] == pinit, v[:, 0] == vinit]
   m_thrust = tc.sqrt(tc.sum(u**2, axis=0))  # |u|, shape: (T,)
   constraints = [
       m_thrust >= min_thrust,
       max_thrust - m_thrust == positive2,  # works even if the initial values violate it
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
       backend="c",
       classname=classname,
       folder=folder,
   )

Each solve starts from a cubic through the initial position, its continuation at the initial velocity
and a point a tenth of the way to the desired position, with the thrusts that the dynamics need along
it.

**Run it.** The script is ``examples/mpc_quadcopter.py``:

.. code-block:: sh

   uv run python examples/mpc_quadcopter.py [mpc_quadcopter_tenscalc.mat] [--plot [FOLDER]] \
       [--show]

**Results.** The closed loop runs 150 steps. A failed solve is reported and the loop goes on. The
first solve takes 22 :term:`Newton steps <Newton step>` (27 with ``line_search="distance"``, see `Timings`_). The summary gives the number
of failures, the cost at the last step and the final position.

.. figure:: figures/mpc_quadcopter_closed_loop_3d.png
   :width: 75%
   :alt: Trajectory of the quadcopter in space

   The trajectory of the quadcopter in space, in closed loop, from the start at rest to the desired
   position, with its shadow on the ground. The arrows are the thrusts, along the axis of the rotors: the
   quadcopter tilts to accelerate toward its goal, then the other way to brake. The goal is due East
   of the start and above it, so the motion stays in a vertical plane.

.. figure:: figures/mpc_quadcopter_closed_loop.png
   :width: 100%
   :alt: Closed loop of the MPC of the quadcopter

   The closed loop of the MPC of the quadcopter, from rest to the desired position: the path seen
   from above (top left) and, against time, the thrusts and their magnitude, the positions, the
   velocities and, in the last column (R_ib), the direction of the thrust, a vector of length 1.

**Notes.** The script ports ``examples/mpcmhe/mpc_quadcopter.m``, with as many steps and the same
starts; the functions ``ts.derivative`` and ``ts.derivative2`` are TensCalc's ``tsDerivative`` and
``tsDerivative2``. The tests check the first solve, at horizon 12, against SciPy's SLSQP on the
positions alone. The benchmark is ``mpc_quadcopter_100``.

.. _example-mpc-unicycle:

MPC of a unicycle pursuing a target
-----------------------------------

A unicycle, a vehicle that moves at constant speed and only chooses how fast it turns, chases a target
that moves at a known constant velocity. The example shows :term:`nonconvex <convex>` dynamics, where
a solver can stop at a point that is not a minimum.

.. math::

   \min_{u,\,x} \int \big\|(x_1, x_2) - (x_4, x_5)\big\|^2 \, dt

   \text{subject to} \quad
   x_{i+1} = x_i + T_s \begin{bmatrix}
       v\, (\cos x_{3,i} + \cos x_{3,i+1})/2 \\
       v\, (\sin x_{3,i} + \sin x_{3,i+1})/2 \\
       u_i \\ d
   \end{bmatrix},
   \quad x(0) = x_\text{init},
   \quad -u_\text{max} \le u_i \le u_\text{max}

The state holds the pursuer's position :math:`(x_1, x_2)` and heading :math:`x_3`, and the
target's position :math:`(x_4, x_5)`, at the :math:`T = 200` samples of the horizon; :math:`u` is
the pursuer's turning rate, :math:`v = 2` its speed, :math:`u_\text{max} = 2`, and :math:`d = (1,
0)` the target's velocity. The pursuer starts at :math:`(-1, -1)` with heading 0, the target at the
origin. The dynamics are discretized by the trapezoidal rule with :math:`T_s = 0.01`. The cosine and
sine make the problem nonlinear.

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
   constraints = [u >= -max_u, u <= max_u]
   J = ts.integral(tc.sum((x[0:2, :] - x[3:5, :]) ** 2, axis=0), Ts)  # integral of distance^2

   tc.optimize(
       objective=J,
       variables=[u, x],
       constraints=dynamics + constraints,
       parameters=[Ts, v, d, xinit, max_u],
       outputs={"J": J, "u": u, "x": x, "xWarm": x_warm, "uWarm": u_warm},
       backend="c",
       classname=classname,
       folder=folder,
   )

**Options.** The options are the defaults, and one of them matters here: ``regularization="inertia_refinement"``,
which steers the solver to a minimum. With ``"inertia"``, the closed loop stops at step 33, at a
:term:`stationary point` that is not a :term:`local minimum`.

**Run it.** The script is ``examples/mpc_unicycle.py``:

.. code-block:: sh

   uv run python examples/mpc_unicycle.py [mpc_unicycle_tenscalc.mat] [--plot [FOLDER]] [--show]

**Results.** The closed loop runs 100 steps, from a random start, and stops with an error if a solve
fails. The first solve takes 17 :term:`Newton steps <Newton step>` (22 with ``line_search="distance"``,
with either value of ``regularization``, see `Timings`_). The summary ends with the cost at the last step and the final
distance to the target.

.. figure:: figures/mpc_unicycle_closed_loop.png
   :width: 70%
   :alt: Paths of the unicycle and the target

   The paths of the unicycle (black) and of the target (blue) over the 100 steps that the script
   runs (the MATLAB example runs 1000).

**Notes.** The script ports ``examples/mpcmhe/mpc_unicycle.m``, which runs 1000 steps and uses the
rule ``"inertia"``. The first start uses MATLAB's random numbers. The benchmark is
``mpc_unicycle_200``.

.. _example-mpcmhe-dcmotor:

MPC-MHE of a DC motor
---------------------

The DC motor again, now with only noisy measurements of its angle, and a disturbance on its voltage.
The controller estimates the state over a past horizon (:term:`MHE`) while it plans the control over a
future horizon (:term:`MPC`). One problem does both: a game in which an adversary chooses the state
and the disturbances that are worst for the controller, among those that the measurements make
plausible.

.. math::

   \min_{u_0, \dots, u_{T-1}} \ \max_{x_{-L},\, d_{-L}, \dots, d_{T-1}} \
   \int_0^T (x_1 - r)^2 \, dt + \lambda_u \int_0^T u^2 \, dt
   - \lambda_d \int_{-L}^T d^2 \, dt - \lambda_n \int_{-L}^0 n^2 \, dt

   \text{subject to} \quad
   |u_i| \le u_\text{max}, \quad |d_i| \le d_\text{max},
   \quad x_{i+1} = x_i + T_s \begin{bmatrix} x_{2,i} \\ p\, x_{2,i} + k\, (u_i + d_i) \end{bmatrix},
   \quad n_i = x_{1,i} - y_i

The last two terms bring in the measurements. The adversary maximizes, and they are subtracted, so it
pays for large disturbances :math:`d` and for a large difference :math:`n` between the angle and its
measurements. The states that it chooses therefore nearly explain the measurements, and the one at
time 0 is the estimate of the current state.

The controller chooses the future inputs :math:`u_0, \dots, u_{T-1}`; the adversary chooses the
initial state :math:`x_{-L}` and the input disturbances :math:`d`. The past inputs
:math:`u_{-L}, \dots, u_{-1}` and measurements :math:`y_{-L}, \dots, y_{-1}` are parameters, the
noise :math:`n_i` is defined over the past, and the states :math:`x_{-L+1}, \dots, x_T` follow from
the dynamics (forward Euler, :math:`T_s = 0.05`, :math:`p = -2`, :math:`k = 1`). The horizons are
:math:`T = 60` and :math:`L = 40`; :math:`u_\text{max} = 5`, :math:`d_\text{max} = 10`,
:math:`\lambda_u = 1/50`, :math:`\lambda_d = 50`, :math:`\lambda_n = 5`, and the reference is
:math:`r = \mathrm{sign}(\sin(0.5 t))`.

The game is zero-sum (what one player gains, the other loses), so :func:`tc.minmax
<pytenscalc.solvers.minmax_solver.minmax>` solves it, with the states among the maximizer's variables
and the dynamics among its equality constraints. Its :term:`Newton matrix` is symmetric and factored
by LDL:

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
       options=tc.MinmaxOptions(scale_inequalities=False),
       backend="c",
       classname=classname,
       folder=folder,
   )

**Options.** The inequalities are not scaled (``scale_inequalities=False``) because the original
example does not scale them.

With ``--equilibrium``, the script instead solves the game with
:func:`tc.equilibrium <pytenscalc.solvers.equilibrium_solver.equilibrium>`, the costs :math:`J` and
:math:`-J`, and the states as :term:`latent variables <latent variable>` (``latent_variables=[x1]``,
``latent_constraints=dynamics``); that solver warns that the game is zero-sum. Both formulations must
reach the same :term:`saddle point`, a check of each other.

**Run it.** The script is ``examples/mpcmhe_dcmotor.py``:

.. code-block:: sh

   uv run python examples/mpcmhe_dcmotor.py [--equilibrium] [mpcmhe_dcmotor_tenscalc.mat] \
       [--plot [FOLDER]] [--show]

The file of TensCalc's results implies ``--equilibrium``. The figure below is from the default.

**Results.** The closed loop runs 500 steps. The first :math:`L` apply a zero control and only collect
measurements; the other 460 solve the problem, and a solve that fails stops the script with an error.
The applied control plus a random disturbance drives the motor, and the measurement is the angle plus
a random noise. The first solve takes 9 :term:`Newton steps <Newton step>` with either solver (see `Timings`_). The
summary ends with the cost at the last step, the range of the angle and the largest error of the state
estimate over the last half of the loop.

.. figure:: figures/mpcmhe_dcmotor_closed_loop.png
   :width: 80%
   :alt: Closed loop of the MPC-MHE of the DC motor

   The closed loop of the MPC-MHE of the DC motor, with tc.minmax: the true angle, its noisy
   measurements and its estimate against the reference (top), the true and estimated velocity,
   and the voltage. During the first L = 40 steps (2 s), the controller only collects
   measurements.

**Notes.** The script ports ``examples/mpcmhe/mpcmhe_dcmotor.m``, with as many steps; the original's
formulation (``cmex2equilibriumLatentCS``) is the one of ``--equilibrium``. Given TensCalc's results, the closed
loop uses its disturbances and noises, and the C solver then takes the same Newton steps as TensCalc
in all 460 solves. The tests check the first solve, with horizons :math:`T = 10` and :math:`L = 20`,
by each player's best response to the other's equilibrium values, with both formulations. The
benchmark is ``mpcmhe_dcmotor_60_40``.

.. _example-mpcmhe-unicycle:

MPC-MHE of a unicycle pursuing an evader
----------------------------------------

A unicycle tries to catch an evader that chooses its own velocity, from noisy measurements of both
positions. As for the DC motor, one game combines control (:term:`MPC`) and estimation (:term:`MHE`),
but here it is nonconvex: a first solution is harder to find, and the weights decide whether a true
solution exists.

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
:math:`d_\text{max} = 0.5`, :math:`\lambda_u = 1`, :math:`\lambda_d = 50` (1 with
``--equilibrium``, see below) and :math:`\lambda_n = 1000`. The cosine and sine make the problem nonlinear.

.. code-block:: python
   :class: no-test

   heading = x[2, :-1]  # shape: (L + T,)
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
           gradient_tolerance=1e-7,
           equalities_tolerance=1e-8,
           mu_factor_slow=0.99,
       ),
       backend="c",
       classname=classname,
       folder=folder,
   )

**Options.** The three values are those of the original example. The tolerances ask for more accuracy
than the defaults (``1e-4`` for both), and ``mu_factor_slow=0.99`` (0.95 by default) lowers the
:term:`barrier parameter` more slowly while the gradient is large.

As for the DC motor, with ``--equilibrium`` the script solves the game with :func:`tc.equilibrium <pytenscalc.solvers.equilibrium_solver.equilibrium>`, with the states
as :term:`latent variables <latent variable>`. That version has the same options and one more,
``factorization="normal_equations"``, which factors the normal equations of the Newton system by LDL,
instead of the :term:`Newton matrix` by LU: with LU :term:`pivots <pivot>` fixed from random values
when the code is generated, the Newton directions are too inaccurate to converge on this problem.

The two versions solve different games, and their costs differ, because the min-max version
weighs the disturbance by :math:`\lambda_d = 50`, not 1. With :math:`\lambda_d = 1`, the evader's problem over
the 8 s horizon is not concave in the disturbance (it is for :math:`\lambda_d` above about 26). The
equilibrium solver, with no second-order condition, then finds stationary points where the
evader could still do better; the min-max solver moves away from them.

**Run it.** The script is ``examples/mpcmhe_unicycle.py``:

.. code-block:: sh

   uv run python examples/mpcmhe_unicycle.py [--equilibrium] [mpcmhe_unicycle_tenscalc.mat] \
       [--plot [FOLDER]] [--show]

The file of TensCalc's results implies ``--equilibrium``. The figure below is from the default.

**Results.** The closed loop runs 400 steps (40 s). During the first :math:`L` the pursuer does not
turn and the evader moves at :math:`(d_\text{max}, 0)`; in the other 370, each with a solve, the
evader moves with the velocity that the maximizer chose for time 0. When a solve fails, the script
applies the last solution shifted by one sample and goes on. The summary gives the number of failed
solves and the pursuer-evader distance at the first solve and its minimum.

- With the min-max solver, the first solve takes 21 :term:`Newton steps <Newton step>`; with the
  equilibrium solver, 40, and the backend ``"c-blocks"`` is 5 times faster than ``"c"`` (see `Timings`_).
- With the min-max solver, all 370 solves succeed. The game is nonconvex, though, and differences as small
  as rounding can lead the closed loop along another path, with other problems to solve. A few failures
  would not stop the controller, since the script then applies the last solution, shifted. In your own loop, also test
  ``result.success`` and keep such a fallback.
- From cold starts, the min-max solver is more fragile than the equilibrium solver (:ref:`the
  measurements <measurements-discretization>`). The script therefore starts its
  first solve with ``mu0 = 10`` (``MU0_COLD``), which converged from all 40 random cold starts tried,
  where 0.1 converged from 12 and 1 from 3. The later, warm-started solves keep ``mu0 = 0.1``.

.. figure:: figures/mpcmhe_unicycle_closed_loop.png
   :width: 70%
   :alt: Paths of the pursuer and the evader

   The closed loop of the MPC-MHE of the unicycle, with tc.minmax: the paths of the pursuer (black)
   and of the evader (blue), and, below, the turning rate u of the pursuer and the speed of the
   evader against time. The pursuer circles the evader, which, with the weight lambda_d = 50 on
   its disturbance, nearly stops.

**Notes.** The script ports ``examples/mpcmhe/mpcmhe_unicycle.m``, with as many steps; the
original's formulation is the one of ``--equilibrium``. TensCalc's example also fails with the pivots of its LU fixed when the
code is generated, and asks to regenerate its solver with pivots chosen from a saved Newton matrix.
Given TensCalc's results, the closed loop uses its first starting point and noises. The tests check
the first solve, with horizons :math:`T = 12` and :math:`L = 8` and :math:`\lambda_d = 1`, from two
random starts, with both formulations: the min-max solver finds another point, a local min-max. The
benchmark is ``mpcmhe_unicycle_80_30``.

.. _example-disturbance-attenuation:

Disturbance attenuation for linear systems
------------------------------------------

How should a controller act when the disturbance, of bounded size, is the worst possible one? For a
linear system, the usual answer is a linear control :math:`u = K x`, with the H-infinity gain: the :math:`K` that
makes the worst ratio of the cost to the energy of the disturbance (the sum of its squares) as small
as possible. The example computes the optimal control, which is nonlinear, and compares the two. It reproduces the numerical examples of
section VII of D. Mannini, J. P. Hespanha and J. B. Rawlings, "Disturbance Attenuation for Linear
Systems: Optimal Solutions and Nonlinear Control", IEEE Transactions on Automatic Control, 2025 (DOI
10.1109/TAC.2025.3584708), with the min-max solver.

.. math::

   \min_{v} \max_{w,\, x} \frac{1}{\alpha} V_N(x_0; v, w)
   \quad \text{subject to} \quad
   \|w\|^2 = \alpha, \quad
   x_{i+1} = A x_i + B u_i + w_i, \quad u_i = K x_i + v_i

   V_N(x_0; v, w) = \frac{1}{2} \sum_{i=0}^{N-1} \big(Q x_i^2 + R u_i^2\big)
       + \frac{1}{2} P_f x_N^2

The paper's two systems, (13) and (14), are scalar: :math:`x_i` is the state and :math:`u_i` the
control. The gain :math:`K` is the H-infinity gain (fixed), :math:`v = (v_0, \dots, v_{N-1})` is the
controller's correction to :math:`K x`, chosen first, and :math:`w = (w_0, \dots, w_{N-1})` the
disturbance, chosen next, whose energy
:math:`\|w\|^2` is :math:`\alpha` (1 unless stated). System (13) has :math:`A = B = Q = R = 1`,
:math:`P_f = 2` and the horizon :math:`N = 2`; system (14) has :math:`A = 0.5`, :math:`B = R = 1`,
:math:`Q = 0.4`, :math:`P_f = 0.65` and :math:`N = 10`.

The states :math:`x_1, \dots, x_N` are the maximizer's variables, and the dynamics its equality
constraints, which depend on :math:`v`. The equality :math:`\|w\|^2 = \alpha` replaces the bound
:math:`\|w\|^2 \le \alpha`, which is :term:`active` at the solution (the paper's Proposition 8), and
gives the same solutions in about a third of the :term:`Newton steps <Newton step>`.

.. code-block:: python
   :class: no-test

   previous = tc.concatenate([x0.reshape(1), x[:-1]], axis=0)  # x(0), ..., x(N-1)
   u = K * previous + v
   cost = (
       system.Q * (x0 * x0 + tc.sum_squares(x[:-1]))
       + system.R * tc.sum_squares(u)
       + system.Pf * x[-1] * x[-1]
   ) / 2
   dynamics = x == system.A * previous + system.B * u + w
   bound = tc.sum_squares(w) == alpha

   tc.minmax(
       cost / alpha,
       [v],
       [w, x],
       max_constraints=[dynamics, bound],
       parameters=[x0, alpha],
       outputs={"v": v, "w": w, "x": x, "cost": cost},
       options=tc.MinmaxOptions(check_inertia=True),
       backend=backend,
       classname=name,
   )

**Options.** The value ``check_inertia=True`` is the default, written out because the script relies on
it: the :term:`inertia` check tells a min-max solution from another stationary point.

**When a solution exists.** The space of initial states has two regions:

- In one, the optimal :math:`v` is a nonlinear function of :math:`x_0` and the min-max solution is a
  :term:`saddle point`, which the solver finds.
- Around 0, the optimal control is :math:`u = K x_0` (:math:`v = 0`), but the solution is not a
  :term:`stationary point`, so no solver of the first-order conditions can find it. There the solver
  ends at a stationary point that is not a local min-max (a minimum in :math:`v` and a maximum in
  :math:`w`), reported as ``WRONG_INERTIA`` (see :ref:`optimization-second-order`), or does not
  converge.

The inertia check is local, so the script also computes the global maximum against the solver's
controls (a trust-region subproblem). It tries several starts, and applies :math:`v = 0` where none
gives a min-max solution.

**Run it.** The script is ``examples/disturbance_attenuation.py``:

.. code-block:: sh

   uv run python examples/disturbance_attenuation.py [alpha] [gap] [gain] [closed-loop] \
       [--steps STEPS] [--backend BACKEND] [--plot [FOLDER]] [--show]

With the defaults, it takes about 10 minutes. The arguments are:

- the parts to compute, ``alpha``, ``gap``, ``gain`` and ``closed-loop`` (all by default), described
  below;
- the length of the closed loops, ``--steps`` (2000 by default, 12000 in the paper);
- the :term:`backend`, ``--backend`` (``c`` by default);
- the figures: ``--plot`` saves the paper's Figs. 3 to 6, 8 and 9, and ``--show`` displays them as
  well.

**Results.** The script prints:

- for ``alpha``, the control at :math:`x_0 = 4` as a function of :math:`\alpha` (Fig. 4);
- for ``gap``, the min-max gap (:math:`\min_v \max_w` minus :math:`\max_w \min_v`) and the cost of
  :math:`u = K x_0` minus the optimal cost (Figs. 3 and 6);
- for ``gain``, the gain :math:`u / x_0` (Fig. 5), for a third system: :math:`A = 0.5`,
  :math:`Q = 0.2`, :math:`P_f = 0.4` and the horizon :math:`N = 1500`;
- for ``closed-loop``, the decrease of the time-averaged :term:`stage` cost of the receding-horizon
  closed loops against :math:`u = K x` (Figs. 8 and 9).

The solver's controls match the paper's Algorithm 1 to about :math:`10^{-6}`. The computed region
around 0 is :math:`|x_0| \le 4/\sqrt{5} = 1.789` for system (13), as the paper's Fig. 3 shows (its
text gives :math:`\sqrt{3}`), and :math:`|x_0| \le 0.8329` for system (14). The paper's figures show twice
the costs computed here (a min-max gap of about 1.15 at :math:`x_0 = 0` in Fig. 3, 0.59 here), likely
costs without the factor 1/2.

.. figure:: figures/disturbance_attenuation_fig5_gain.png
   :width: 70%
   :alt: Min-max control and gain against the initial state

   The paper's Fig. 5: the first control of the min-max solution (top) and its gain -u(0)/x0
   (bottom) against the initial state, for a horizon of 1500, with the linear gains K_inf
   (H-infinity) and K_LQR (the best one without disturbances). Near 0, the min-max control follows the linear gain K_inf; farther away, its gain
   decreases.

**Notes.** The script is not a port of a TensCalc example. The tests check both regions of system
(13).

Timings
-------

The table gives the time of the first solve of each example, at its horizon and from its starting
point: the median of repeated solves, in milliseconds, on a MacBook Pro with an Intel Core i7-8850H
(from ``benchmarks/README.md``). The MPC-MHE rows are for ``tc.equilibrium`` (the scripts'
``--equilibrium``), not for the scripts' default, ``tc.minmax``, which takes 9 and 21 Newton steps on these
first solves. The MPC
problems use other values of ``regularization`` than the scripts, ``"inertia"`` for the unicycle and
``"curvature"`` for the other two, and so the line search ``"distance"``; with the default
``regularization`` and that line search, a :term:`Newton step` takes 1.0 to 1.4 times as long. The
default line search of the two nonconvex problems, those of the quadcopter and of the unicycle, is
the filter (:ref:`its effect <optimization-filter>`).

.. list-table::
   :header-rows: 1
   :widths: 5 3 2 2 3 2 3

   * - Problem
     - Horizon
     - Newton steps
     - ``"c"``
     - ``"c"``, per Newton step
     - ``"c-blocks"``
     - ``"python-sparse"``
   * - :ref:`MPC of a DC motor <example-mpc-dcmotor>`
     - 30
     - 9
     - 0.15
     - 0.017
     - 0.15
     - 19.7
   * - :ref:`MPC of a quadcopter <example-mpc-quadcopter>`
     - 100
     - 27
     - 2.30
     - 0.085
     - 1.94
     - 143
   * - :ref:`MPC of a unicycle <example-mpc-unicycle>`
     - 200
     - 22
     - 1.89
     - 0.086
     - 1.98
     - 133
   * - :ref:`MPC-MHE of a DC motor <example-mpcmhe-dcmotor>`
     - 60 future, 40 past
     - 9
     - 0.32
     - 0.036
     - 0.41
     - 51.3
   * - :ref:`MPC-MHE of a unicycle <example-mpcmhe-unicycle>`
     - 80 future, 30 past
     - 40
     - 29.3
     - 0.73
     - 5.91
     - 285

TensCalc's solvers were not timed on these first solves. On the closed loop of the MPC-MHE of the DC
motor, the median time per solve of ``tc.equilibrium`` is 0.155 ms on ``"c"`` against TensCalc's 0.35 ms, with the same
Newton steps (:doc:`/changes`).

Notes on the ports and the tests
--------------------------------

The MPC and MPC-MHE scripts are ports of examples of TensCalc, the MATLAB toolbox, and
save the figures of those examples; ``RK23`` is MATLAB's ``ode23``. Each takes, as an optional
argument, a file ``<example>_tenscalc.mat`` with TensCalc's results, and then compares its own with
them; without it, the script runs alone. The file is written by ``benchmarks/<example>_tenscalc.m``,
which needs MATLAB with TensCalc. The repository's tests check the first solve of four of the five,
at shorter horizons, as the notes of each entry say.
