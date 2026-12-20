pyTensCalc
==========

pyTensCalc is a Python port of `TensCalc <https://github.com/hespanha/tenscalc>`_, a toolbox for
nonlinear constrained optimization over tensors. Expressions are built with Python operators on
symbolic tensors; pyTensCalc computes their derivatives symbolically and generates the code of a
primal-dual interior-point solver, in numpy (dense, sparse with a fixed pattern, or SciPy sparse),
in JAX or in C.

.. code-block:: python

   import pytenscalc as tc

   A = tc.variable("A", 5, 3)
   b = tc.variable("b", 5)
   x = tc.variable("x", 3)
   J = tc.norm2(A @ x - b)  # the squared Euclidean norm ||Ax - b||^2
   g = tc.gradient(J, x)  # shape (3,)
   H = tc.hessian(J, x)  # shape (3, 3)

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
   guide/examples
   guide/debugging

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
   differences
   changes
   developer
