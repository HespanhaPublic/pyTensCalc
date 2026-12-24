pyTensCalc
==========

pyTensCalc generates fast code for computations with arrays that run many times with new data:
fitting a model to measurements, controlling a system in real time, finding the best decision under
limits or against an opponent, or evaluating a long formula and its derivatives. You write the
formulas in Python, much as in numpy; pyTensCalc finds the derivatives and writes the code, in Python
(numpy or SciPy) or in C.

New here? Read :doc:`guide/intro`. Have a problem to solve? Find one like it in
:doc:`examples/index`.

For example, fitting a linear model means finding the ``x`` that makes ``A @ x`` as close as possible
to the measurements ``b``. The code below writes the cost ``J`` of this problem and its first and
second derivatives (its :term:`gradient` and :term:`Hessian`); the first solver is in
:doc:`guide/optimization`.

.. code-block:: python

   import pytenscalc as tc

   A = tc.variable("A", 5, 3)
   b = tc.variable("b", 5)
   x = tc.variable("x", 3)
   J = tc.sum_squares(A @ x - b)  # the squared Euclidean norm ||Ax - b||^2
   g = tc.gradient(J, x)  # shape (3,)
   H = tc.hessian(J, x)  # shape (3, 3)

pyTensCalc is a Python port of `TensCalc <https://github.com/hespanha/tenscalc>`_, a MATLAB toolbox
for nonlinear constrained optimization over tensors, solved by a primal-dual interior-point method.

.. toctree::
   :maxdepth: 2
   :numbered:
   :caption: User guide

   guide/intro
   guide/install
   guide/basics
   guide/operations
   guide/computation
   guide/optimization
   guide/debugging
   guide/glossary

.. toctree::
   :maxdepth: 2
   :caption: Examples

   examples/index
   examples/least-squares
   examples/allocation
   examples/games
   examples/mpc
   examples/semidefinite
   examples/tenscalc-paper
   examples/code-generator

.. toctree::
   :maxdepth: 2
   :caption: Coming from other tools

   tenscalc-users
   porting

.. toctree::
   :maxdepth: 2
   :caption: pedigrees

   pedigrees/guide

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api/index
   measurements
   differences
   changes
   developer
