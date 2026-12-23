Tensors and symbolic expressions
================================

Computations and optimizations in pyTensCalc are defined with symbolic expressions: objects of the
class :class:`~pytenscalc.symbolic.node.Expression`, each of which stands for a tensor whose value
is only known when the generated code runs.

What are tensors?
-----------------

In pyTensCalc, tensors are multi-dimensional arrays of real numbers, as numpy arrays. The *shape* of
a tensor is a tuple with the number of entries along each dimension. The following table shows
common tensors and their shapes:

.. list-table:: Common tensors
   :header-rows: 1

   * - name
     - number of dimensions
     - shape
     - mathematical set
   * - scalar
     - 0
     - ``()``
     - :math:`\mathbb{R}`
   * - :math:`n`-vector
     - 1
     - ``(n,)``
     - :math:`\mathbb{R}^n`
   * - :math:`n`-by-:math:`m` matrix
     - 2
     - ``(n, m)``
     - :math:`\mathbb{R}^{n\times m}`
   * - tensor with :math:`d` dimensions
     - ``d``
     - ``(n1, n2, ..., nd)``
     - :math:`\mathbb{R}^{n_1\times n_2\times \cdots\times n_d}`

.. _basics-no-broadcasting:

.. warning::

   pyTensCalc distinguishes a scalar, a 1-vector and a 1-by-1 matrix, and also an :math:`n`-vector
   and an :math:`n`-by-1 matrix. Adding a 2-vector to a 2-by-1 matrix is an error; an explicit
   reshape must make the shapes equal first.

The one exception is a scalar: it can be combined with a tensor of any shape, with the
understanding that the operation applies to *every entry* of the tensor (``x + 1`` adds 1 to each
entry of ``x``). Unlike numpy, pyTensCalc does not broadcast other shapes: a 3-by-4 matrix plus a
4-vector is an error.

Building symbolic expressions
-----------------------------

Symbolic expressions are built like numpy expressions, with Python's operators (``+ - * / **``,
``@`` for the matrix product, ``.T`` for the transpose, ``[]`` for indexing) and with the functions
of the package, which is usually imported as ``tc``:

.. code-block:: python

   import numpy as np
   import pytenscalc as tc

   x = tc.variable("x", 3)
   A = tc.variable("A", 2, 3)
   y = A @ x + 1
   print(y.shape)  # (2,)

The operators and functions available are described in :doc:`operations`.

An expression is immutable: an operation never changes its operands, it builds a new expression
that refers to them. Printing an expression shows its graph, with the shape of each node in
brackets:

.. code-block:: python

   print(x)  # x[3]
   print(x * x + 1)  # (tprod[3](x[3],[1],x[3],[1])+ones([3]))

The node ``tprod`` is the tensor product that pyTensCalc uses for all products (see
:ref:`operations-tprod`; here it is the entry-by-entry product), and the constant 1
was expanded to a vector of ones of the shape of ``x``. Constants with up to 4 entries are printed
with their values, larger ones only with their shape (``constant[3,4]``). Printing shows the graph
up to a depth of 3; the function :func:`~pytenscalc.symbolic.display.to_string` takes another depth.

To check what an expression computes, the function :func:`~pytenscalc.symbolic.evaluate.evaluate`
computes its value with numpy, given a value for each variable, keyed by the variable or by its
name:

.. code-block:: python

   value = tc.evaluate(y, {"A": [[1, 0, 0], [0, 1, 1]], "x": [1, 2, 3]})
   print(value)  # [2. 6.]

Given a list of expressions, it returns a list of values. This is meant for checking results; the
code that pyTensCalc generates (see :doc:`computation`) is much faster for repeated evaluations.

There is nothing to clear before defining a new computation. Expressions are compared by their
structure, with the method :meth:`~pytenscalc.symbolic.node.Expression.same_as`. Since the operator
``==`` builds an equality constraint for optimization problems, it cannot compare expressions, and
an expression used as a truth value (as in ``if x == y:``) raises an error:

.. code-block:: python

   print((x + 1).same_as(x + 1))  # True
   print((x + x).same_as(2 * x))  # False: same value, different graph

   try:
       if x == x:
           pass
   except TypeError as error:
       print(error)  # the truth value of a symbolic Expression is undefined (...)

To use expressions as keys of a dictionary, use their attribute
:attr:`~pytenscalc.symbolic.node.Expression.key`, under which structurally identical expressions
coincide.

.. _basics-constants:

Constant tensors
----------------

The following functions create constant tensors directly (the TensCalc names ``tc.Tzeros``,
``tc.Tones``, ``tc.Teye`` and ``tc.Tconstant`` are aliases):

.. list-table::
   :header-rows: 1
   :widths: 2 5

   * - usage
     - description
   * - ``tc.zeros(n1, ..., nd)``, ``tc.zeros(shape)``
     - Tensor with all entries 0.
   * - ``tc.ones(n1, ..., nd)``, ``tc.ones(shape)``
     - Tensor with all entries 1.
   * - ``tc.eye(n)``, ``tc.eye(n1, ..., nk, n1, ..., nk)``
     - The :math:`n`-by-:math:`n` identity matrix, or the "identity" tensor whose entries are 1
       where the indices ``(i1, ..., ik)`` of the first half equal those of the second half, and 0
       elsewhere.
   * - ``tc.constant(value, shape)``
     - Tensor with the entries of ``value``, reshaped to ``shape``.

.. code-block:: python

   print(tc.zeros(3), tc.ones(2, 3), tc.eye(3))  # zeros([3]) ones([2,3]) eye([3,3])
   print(tc.eye(2, 3, 2, 3).shape)  # (2, 3, 2, 3)

As in numpy, ``tc.zeros(3)`` and ``tc.ones(3)`` are vectors, not 3-by-3 matrices as in MATLAB.
Unlike TensCalc's ``Teye``, which rejects a single argument, ``tc.eye(n)`` is the identity matrix.

.. _basics-variables:

Symbolic variables
------------------

Most symbolic expressions start with symbolic variables, which represent tensors that are given
numeric values only when the generated code runs. They are created with the function
:func:`~pytenscalc.symbolic.constructors.variable` (also available under TensCalc's name,
``tc.Tvariable``):

.. code-block:: python

   a = tc.variable("a", 3, 4)  # a 3-by-4 matrix
   b = tc.variable("b", (3, 4))  # the shape can also be given as a tuple
   t = tc.variable("t")  # a scalar
   print(a, t)  # a[3,4] t[]

The first argument is the variable's name, which must be a valid Python identifier; the rest give
its shape, with nothing for a scalar. The name is what identifies the variable, not the Python name
it is stored in: in ``y = tc.variable("a", 3, 4)``, the variable is called ``a``, and that is the
name to use in :func:`~pytenscalc.symbolic.evaluate.evaluate` and in the generated code. Two
variables with the same name and shape are the same variable:

.. code-block:: python

   print(tc.variable("a", 3, 4).same_as(a))  # True
   print(a.name)  # a

A :term:`parameter` of an optimization (an input that the solver does not change) that is never negative,
such as the weight of a cost, can be declared so, with
``tc.variable("weight", nonneg=True)``: it helps prove that an optimization is :term:`convex`
(:doc:`optimization`, "Convex problems").

Unlike TensCalc's ``Tvariable a [3,4]``, the function does not create a Python variable in the
caller's namespace; its result must be assigned.

Using numpy arrays in expressions
---------------------------------

Numbers, numpy arrays and lists can be mixed with symbolic expressions in operations; they become
constant tensors with the shape that numpy gives them:

.. code-block:: python

   B = np.array([[1.0, 2.0], [3.0, 4.0]])
   z = tc.variable("z", 2, 2)
   w = z + B
   print(w)  # (z[2,2]+constant([[1.0, 2.0], [3.0, 4.0]]))
   print(B @ tc.variable("u", 2))
   # tprod[2](constant([[1.0, 2.0], [3.0, 4.0]]),[1, -1],u[2],[-1])

Since numpy shapes are kept as they are, the conversion rules of TensCalc (a MATLAB 1-by-1 matrix
becomes a scalar, an :math:`n`-by-1 matrix an :math:`n`-vector) do not apply: an array of shape
``(3, 1)`` is a 3-by-1 matrix, and ``np.ones(3)`` is a 3-vector.

The functions :func:`~pytenscalc.symbolic.constructors.as_expression` and
:func:`~pytenscalc.symbolic.constructors.constant` turn a value into a constant expression
explicitly; the second one also takes a shape, to which the value is reshaped (in row-major order):

.. code-block:: python

   c = tc.constant([1, 2, 3, 4], (2, 2))
   print(c.shape)  # (2, 2)
   print(tc.as_expression(5).shape)  # ()

Constants whose entries are all 0 or all 1, and identity matrices, become the special nodes
``zeros``, ``ones`` and ``eye`` (see `Constant tensors`_), which pyTensCalc simplifies in later operations
(``tc.as_expression(np.eye(3))`` prints as ``eye([3,3])``). A 2-D SciPy sparse matrix or array stays
sparse in a constant.

Information about the shape of expressions
------------------------------------------

Every expression has the following attributes, with the same meaning as for numpy arrays:

.. list-table::
   :header-rows: 1
   :widths: 1 4

   * - attribute
     - description
   * - ``x.shape``
     - shape of the tensor, as a tuple of integers (``()`` for a scalar)
   * - ``x.ndim``
     - number of dimensions (0 for a scalar)
   * - ``x.size``
     - number of entries (1 for a scalar)

.. code-block:: python

   print(a.shape, a.ndim, a.size)  # (3, 4) 2 12
   print(t.shape, t.ndim, t.size)  # () 0 1

Expressions have no length: ``len(x)`` raises an error; use ``x.shape[0]`` instead. A loop
``for row in a:`` still works, as in numpy: it goes over the subtensors ``a[0]``, ``a[1]``, ...
