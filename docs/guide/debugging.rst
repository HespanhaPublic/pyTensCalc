Debugging a solver that fails
=============================

When a generated solver stops without success, does not converge, or returns a solution that
looks wrong, the cause is one of three kinds, and each needs a different fix:

- **the problem or its parameters**: no solution near the start, a point where the solver stopped that
  is not a minimum (or not a saddle, for a min-max), several solutions close to each other, a start that
  violates a constraint, or options unsuited to the problem;
- **the linear algebra of the generated code**: the way the generated code solves the linear
  equations of each iteration can fail for some data although the problem is fine; the same solve
  succeeding on ``backend="python"`` points to this;
- **a bug in pyTensCalc**.

Start with the table of reasons and the checklist of :ref:`optimization-when-a-solve-fails`. When
they do not settle it, use the guide that pyTensCalc installs, which tells how to find which of the
three is the cause (it is written for an AI coding agent, but anyone can read it), and the commands
that run its experiments.

For experts, more on the second cause: solving linear equations by elimination divides by one number
per unknown, the :term:`pivot`, and fails when a pivot is zero or nearly zero. The C
:term:`backends <backend>` choose the order of the elimination when the code is generated, and the LDL
of ``python-sparse`` does not change its order to avoid a small pivot, though it solves again in
another order when the error is large, so some data can lead to one.
On ``c-blocks``, a dense constant that contains zeros can also hide them from the choice of the
order.

The guide
---------

The guide gives the method: read the reason and the final values, watch the iterations (``verbose_level=3``), then
run the experiments that tell the kinds of cause apart (the same solve on several :term:`backends <backend>`, from
slightly perturbed starts, step by step), check the :term:`second-order conditions` or the factorizations,
and report what was found. It ends with the failures diagnosed so far, with the experiments that
located each cause. It is installed with the package;

.. code-block:: bash

   python -m pytenscalc.debugging guide

prints its path.

With an AI coding agent
~~~~~~~~~~~~~~~~~~~~~~~

- **Agents that read skills** (Claude Code, Codex, GitHub Copilot, Cursor, Gemini CLI, OpenCode
  and others that read the Agent Skills format, ``SKILL.md``): install the skill once, in the
  project where you use pyTensCalc,

  .. code-block:: bash

     python -m pytenscalc.debugging install-skill          # in this project
     python -m pytenscalc.debugging install-skill --user   # for every project, in the home folder

  It goes into ``.claude/skills/`` (read by Claude Code) and ``.agents/skills/`` (the folder the
  other agents share); ``--agents claude`` or ``--agents shared`` installs only one of the two, and
  ``--project DIR`` names another project. Then describe the failure (the declaration of the
  solver, the data or how to get it, the result and what you expected); the agent picks the skill
  from its description, or you can name it (in Claude Code, type ``/pytenscalc-debug-solver``
  followed by the description). The skill loads the guide and runs the commands below. Run
  ``install-skill`` again after upgrading pyTensCalc, to update the copies.
- **Other agents**: give them the guide (the path printed by ``python -m pytenscalc.debugging
  guide``) with the description of the failure, and ask them to follow it.

What helps the agent most:

- a script that reproduces the failure (the solver's declaration, its data and start, the call to
  ``solve``), or the problem in the form the commands take (below);
- what you expected, and whether the problem is :term:`convex`;
- leave changes to the problem itself to yourself: the guide asks the agent to report the evidence
  and the options when the cause is the formulation or a parameter, not to change them.

The commands
------------

The commands have the form ``python -m pytenscalc.debugging COMMAND PROBLEM`` (``--help`` lists the
options), where
``PROBLEM`` is ``path/to/module.py:function``, a function that returns the problem: ``name``,
``data`` (the values to set, by variable name), ``build(backend, folder)`` (returns the solver
class), ``mu0`` and ``max_iter``. For the simplex projection of :doc:`optimization`:

.. code-block:: python
   :class: no-test

   # my_problem.py; run: python -m pytenscalc.debugging backends my_problem.py:problem
   from types import SimpleNamespace

   import numpy as np

   import pytenscalc as tc


   def build(backend, folder):
       c = tc.variable("c", 3)
       x = tc.variable("x", 3)
       return tc.optimize(
           objective=tc.sum_squares(x - c),
           variables=[x],
           constraints=[tc.sum(x) == 1, x >= 0],
           parameters=[c],
           outputs={"x": x},
           options=tc.OptimizeOptions(verbose_level=0),
           backend=backend,
           classname="Projection",
           folder=folder,
       )


   def problem():
       data = {"c": np.array([0.8, 0.6, -0.5]), "x": np.full(3, 1 / 3)}
       return SimpleNamespace(name="projection", data=data, build=build, mu0=1.0, max_iter=50)

The template ``example_problem.py`` sits next to the guide (and in the installed skill's folder).
In pyTensCalc's repository, ``PROBLEM`` can also be a benchmark name (``mpc_unicycle_200``, ...).

Start with ``backends``. If every backend fails in the same way, the problem or its data is the cause:
go back to :ref:`optimization-when-a-solve-fails`. If only some fail, run ``starts``: when small changes
of the start change the result, the problem has several nearby solutions. Otherwise, the generated code
is the suspect, and ``trace`` and ``factors``, for experts, locate the cause. The commands are:

- ``backends``: one solve per :term:`backend` from the same values; the exit reason, the :term:`Newton steps <Newton step>` and how
  far the outputs of each backend are from those of the first. It runs ``python``, ``c`` and
  ``c-blocks``; without a C compiler, add ``--backends python,python-sparse,python-scipy``.
- ``starts``: solves on one backend, from values perturbed by about :math:`10^{-14}`; different solutions mean that
  rounding alone decides the path of the solver (a :term:`nonconvex <convex>` problem with nearby
  local solutions), not a bug. It runs on ``c``: name the backend that fails with ``--backend``, for
  example ``--backend c-blocks``.
- ``trace``: two backends after 1, 2, ... Newton steps, with the difference of their outputs after
  each, which shows the step where they part. It compares ``python`` and ``c``;
  ``--backends python,c-blocks`` compares others.
- ``factors``: for each :term:`factorization` of the solver, the structure of the matrix, the :term:`stage` LDL of
  ``c-blocks`` against a dense LDL on random values (with the first wrong :term:`pivot` when it is wrong),
  and the zero and small pivots of its fixed pivot order.

Checking the second-order conditions
------------------------------------

This section can be skipped until a solve returns ``WRONG_INERTIA``, or has ``"regularization"`` in ``unmet``. After such a
solve, or to check that a point is a local solution, the
function :func:`~pytenscalc.debugging.second_order.second_order_directions` gives, for each player,
the curvatures of its :term:`Hessian` on the directions that keep its constraints, the wrong ones first,
and those directions in the player's variables. It needs the :term:`Newton matrix` among the solver's
outputs, as the special variable ``Hess_``, whose size is the number of variables, equality
constraints and inequality constraints (entries, not declarations; for an equilibrium, add the
:term:`latent variables <latent variable>` once more). The attribute ``sizes`` of a solver class gives these numbers, so a
first build without ``Hess_`` tells its size: ``sum(Solver.sizes)`` for a minimization. The
function :func:`~pytenscalc.debugging.second_order.describe_second_order` returns a summary of
the same results, as text:

.. code-block:: python

   import numpy as np

   import pytenscalc as tc
   from pytenscalc.debugging import describe_second_order

   x = tc.variable("x", 2)
   Saddle = tc.optimize(
       objective=x[0] ** 2 - x[1] ** 2,
       variables=[x],
       outputs={"Hess": tc.variable("Hess_", 2, 2)},  # the Newton matrix: size of x here
       options=tc.OptimizeOptions(verbose_level=0),
   )
   print(sum(Saddle.sizes))  # 2
   solver = Saddle()
   solver.set(x=np.array([0.5, 0.0]))
   print(solver.solve(max_iter=50).unmet)  # ('regularization',): held at a saddle
   print(describe_second_order(solver))
   # minimizer: 1 of 2 curvatures not positive
   #   curvature -2.0000e+00: x[1] +1.000, x[0] +0.000

The output says that the cost curves downward (the curvature is negative) when ``x[1]`` moves and
``x[0]`` does not, so the point is not a minimum. The usual next step is to start again from a point
moved a little in that direction, here with ``x[1]`` different from 0. In this example the cost then
decreases forever, since :math:`-x_1^2` has no lower bound: the problem itself needs a bound on
``x[1]`` or another cost.
