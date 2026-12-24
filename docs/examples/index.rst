Find an example
===============

This table goes from the kind of problem you have to an example that solves one like it. To learn step by
step, read in this order: :ref:`example-sls`, then :ref:`example-smoothing`, whose trick (a slack variable) serves
in many problems, then the examples of your own kind. They use what :doc:`/guide/optimization` explains; the
lessons without a solver need only :doc:`/guide/basics` and :doc:`/guide/operations`.

.. list-table::
   :header-rows: 1
   :widths: 4 5 3 5

   * - Your problem
     - Example
     - Solver
     - What it shows
   * - **Fit data**
     - :ref:`example-sls`
     - ``tc.optimize``
     - bounds on the variables; the same problem written four ways
   * -
     - :ref:`example-slseq`
     - ``tc.optimize``
     - linear equalities and bounds together; a large dense problem
   * -
     - :ref:`example-mls`
     - ``tc.optimize``
     - an unknown that is a matrix
   * -
     - :ref:`example-smoothing`
     - ``tc.optimize``
     - a smooth curve through data with outliers (absolute values in the cost, through slack
       variables)
   * -
     - :ref:`example-square-root-lasso`
     - ``tc.optimize``
     - regression with few nonzero coefficients, with the norm of the error in the cost
   * -
     - :ref:`example-convex-hull`
     - ``tc.optimize``
     - the weighted average nearest to a target: weights that are positive and add up to 1
   * -
     - :ref:`example-lasso`
     - ``tc.optimize``
     - regression with few nonzero coefficients, with a bound on their absolute values
   * -
     - :ref:`example-svm`
     - ``tc.optimize``
     - classification
   * -
     - :ref:`example-hougen-watson`
     - ``tc.optimize``
     - the parameters of a nonlinear model (nonconvex)
   * -
     - :ref:`example-localization`
     - ``tc.optimize``
     - positions from distances (nonconvex)
   * - **Share a total under limits**
     - :ref:`example-portfolio`
     - ``tc.optimize``
     - money among investments, a return against a risk; one solver for many values of a parameter
   * - **Control or estimate a system over time**
     - :ref:`example-mpc-dcmotor`
     - ``tc.optimize``
     - a closed loop; starting each solve from the last
   * -
     - :ref:`example-mpc-quadcopter`
     - ``tc.optimize``
     - nonlinear dynamics in space; bounds on a norm
   * -
     - :ref:`example-mpc-unicycle`
     - ``tc.optimize``
     - nonconvex dynamics
   * -
     - :ref:`example-mpcmhe-dcmotor`
     - ``tc.minmax`` or ``tc.equilibrium``
     - control and estimation at once, against disturbances
   * -
     - :ref:`example-mpcmhe-unicycle`
     - ``tc.minmax`` or ``tc.equilibrium``
     - the same, nonconvex; finding a first solution
   * -
     - :ref:`example-disturbance-attenuation`
     - ``tc.minmax``
     - the worst disturbance for a linear system
   * -
     - :ref:`example-mpc-arx`
     - ``tc.optimize``
     - a model from inputs to outputs
   * -
     - :ref:`example-mpcmhe-arx`
     - ``tc.minmax`` or ``tc.equilibrium``
     - the same game written for each of the two solvers
   * -
     - :ref:`example-lqr`
     - ``tc.optimize``
     - when to keep the states as variables
   * - **Two players**
     - :ref:`example-cournot`
     - ``tc.equilibrium``
     - each player with a cost and limits of its own: two competing firms
   * -
     - :ref:`example-zero-sum`
     - ``tc.equilibrium``
     - matrix games; a variable that both players share
   * -
     - :ref:`example-small-minmax`
     - ``tc.minmax``
     - constraints of each player; solutions known in closed form
   * - **Require a matrix to be positive definite**
     - :ref:`example-largest-eigenvalue`
     - ``tc.optimize``
     - the simplest one: start here
   * -
     - :ref:`example-lyapunov`
     - ``tc.optimize``
     - a proof that a linear system is stable
   * -
     - :ref:`example-hinf`
     - ``tc.optimize``
     - the largest gain of a linear system
   * -
     - :ref:`example-state-feedback`
     - ``tc.optimize``
     - the design of a controller
   * -
     - :ref:`example-max-cut`
     - ``tc.optimize``
     - a bound for a combinatorial problem
   * -
     - :ref:`example-nearest-correlation`
     - ``tc.optimize``
     - repairing a matrix of correlations
   * -
     - :ref:`example-ellipsoid`
     - ``tc.optimize``
     - a logarithm of a determinant in the cost
   * -
     - :ref:`example-covariance-steering`
     - ``tc.optimize``
     - the uncertainty of a system over time
   * -
     - :ref:`example-information-trajectory`
     - ``tc.optimize``
     - a trajectory that makes measurements informative
   * - **Evaluate formulas many times, without a solver**
     - :ref:`example-newton-step`
     - none (``Computation``)
     - the best controls of a linear system, in one step; how to turn formulas into a class
   * -
     - :ref:`example-fisher`
     - none (``Computation``)
     - how well many pictures determine a motion; computing again only what changed
   * -
     - :ref:`example-network`
     - none (``Computation``)
     - training a small neural network; an iteration that runs inside the generated code

Four of the examples with matrices also analyze or control linear systems: :ref:`example-lyapunov`,
:ref:`example-hinf`, :ref:`example-state-feedback` and :ref:`example-covariance-steering`.

:ref:`examples-which-game-solver` compares the two solvers for games. How the solve times
grow with the size of the problem, and a comparison with Ipopt, are in :ref:`measurements-scaling`.

How the entries are written
---------------------------

Each entry gives the problem in words and in mathematics, the essential lines of the script, the
options that differ from the defaults (**Options**; when absent, all are the defaults), how to run it,
its results, and notes on its origin and its tests. An option explained
only by "the original example" is kept to match the TensCalc example that the script ports: start your
own problem from the defaults instead. The lessons of :doc:`code-generator` are instead
read in order. The scripts run from the repository's root folder, in its environment (``uv run``,
see :doc:`/guide/install`), and print what they check. The figures that some save (``--plot``) or display
(``--show``) need matplotlib, from the dependency group ``examples``: run those with
``uv run --group examples python ...``. Two modules are helpers of the scripts, not examples:
``examples/plotting.py`` saves and shows the figures, and ``examples/semidefinite/sdp_common.py``
holds the command line, the solve and the summary of the semidefinite examples. The code shown in
each entry is an excerpt: names such as ``N``, ``folder`` or ``x0`` are defined in the full
script. The MPC examples use the module
:mod:`pytenscalc.timeseries`, imported as ``ts`` (``from pytenscalc import timeseries as ts``), for
integrals and derivatives of time series (see :ref:`optimization-mpc`). Timings were measured on a MacBook Pro with an
Intel Core i7-8850H, in December 2026; the :term:`backends <backend>` (``--backend``, ``"c"``, ``"c-blocks"``,
``"python-sparse"``, ...) are described in :ref:`optimization-types-of-code`.
