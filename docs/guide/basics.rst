Basics
======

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

There is no global state: pyTensCalc keeps no table of expressions, so there is nothing to clear
before defining a new computation (TensCalc needs ``clear all``). Expressions are compared by their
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

Symbolic variables
~~~~~~~~~~~~~~~~~~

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

Unlike TensCalc's ``Tvariable a [3,4]``, the function does not create a Python variable in the
caller's namespace; its result must be assigned.

Using numpy arrays in expressions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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
``zeros``, ``ones`` and ``eye`` described below, which pyTensCalc simplifies in later operations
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

Indexing and reshaping
----------------------

Expressions are indexed as numpy arrays, with 0-based indices:

- An integer selects one entry of a dimension and drops the dimension: ``a[0]`` is the first row of
  ``a``, a 4-vector.
- A slice ``start:stop:step`` keeps the dimension: ``a[0:2]`` is a 2-by-4 matrix. Negative indices
  count from the end, as in numpy, so ``a[:, -1]`` is the last column.
- A list or 1-D array of integers, or a boolean mask, selects several entries and keeps the
  dimension. Unlike numpy, each dimension is indexed separately: ``a[[0, 2], [1, 3]]`` is the
  2-by-2 matrix of the entries of rows 0 and 2 in columns 1 and 3 (numpy's ``np.ix_``), not two
  entries.
- Missing trailing indices select whole dimensions, and ``...`` stands for as many whole dimensions
  as needed.

.. code-block:: python

   print(a[0].shape, a[0:2].shape, a[:, -1].shape)  # (4,) (2, 4) (3,)
   print(a[[0, 2], [1, 3]].shape)  # (2, 2)

   values = {"a": np.arange(12).reshape(3, 4)}
   print(tc.evaluate(a[[0, 2], [1, 3]], values))
   # [[ 1.  3.]
   #  [ 9. 11.]]

The following functions and methods change the shape of a tensor or combine tensors:

.. list-table::
   :header-rows: 1
   :widths: 2 5

   * - usage
     - description
   * - ``x.reshape(n1, ..., nd)``, ``tc.reshape(x, shape)``
     - Reshape, keeping the number of entries. The entries are taken in row-major (C) order, as in
       numpy (TensCalc and MATLAB use column-major order); ``-1`` is not accepted as a dimension.
   * - ``x.T``, ``tc.transpose(x, axes)``
     - Transpose of a matrix (no effect on scalars and vectors), or permutation of the dimensions
       as numpy's ``transpose``.
   * - ``tc.repmat(x, repetitions)``
     - Copies of ``x`` along each dimension, with one count per dimension of ``x`` (TensCalc's
       ``repmat``). As an exception, a vector with two counts is taken as a column:
       ``tc.repmat(x, (1, 2))`` for a 3-vector ``x`` is a 3-by-2 matrix with ``x`` in each column.
   * - ``tc.tile(x, repetitions)``
     - Copies of ``x`` as numpy's ``tile``: the shorter of the shape and the counts gets leading
       1s, so ``tc.tile(x, (2, 1))`` for a 3-vector ``x`` is a 2-by-3 matrix with ``x`` in each
       row.
   * - ``tc.concatenate(tensors, axis=0)`` (alias ``tc.cat``)
     - Concatenation along a dimension. Tensors with fewer dimensions get trailing dimensions of
       length 1 first, so scalars and vectors can be concatenated into matrices.
   * - ``tc.vstack(tensors)``, ``tc.hstack(tensors)``
     - Stacking as numpy's: ``vstack`` takes scalars and vectors as matrices with one row;
       ``hstack`` joins vectors into a longer vector, and other tensors along dimension 1.
   * - ``tc.subsasgn(x, index, value)``
     - A new tensor equal to ``x`` except for the entries ``x[index]``, which take ``value``.
   * - ``tc.vec2tensor(x, shape, subscripts, axis=0)``
     - Sparse tensor of the given shape with the entries of the vector ``x`` at the given subscripts
       (a matrix with one row of 0-based subscripts per entry of ``x``, or
       :class:`~pytenscalc.symbolic.affine.AffineBlock` objects) and zeros elsewhere. For a
       tensor ``x``, the dimension ``axis`` is expanded this way.

The order of the entries matters when a reshape is combined with values: in pyTensCalc, a 2-by-3
matrix reshaped to a 6-vector lists its first row, then its second row:

.. code-block:: python

   M = tc.variable("M", 2, 3)
   print(tc.evaluate(M.reshape(6), {"M": [[1, 2, 3], [4, 5, 6]]}))  # [1. 2. 3. 4. 5. 6.]

When concatenating, the dimensions added to make the shapes agree let scalars and vectors be
stacked into matrices, as in TensCalc; ``hstack`` and ``vstack`` follow numpy instead:

.. code-block:: python

   row = tc.concatenate([t, t, t], axis=1)  # the scalars become 1-by-1 matrices
   print(row.shape)  # (1, 3)
   print(tc.concatenate([x, x], axis=1).shape)  # (3, 2): the 3-vectors become 3-by-1 matrices
   print(tc.concatenate([x, x]).shape)  # (6,)
   print(tc.hstack([x, x]).shape)  # (6,), as numpy
   print(tc.vstack([x, x]).shape)  # (2, 3), as numpy

Since expressions are immutable, an assignment such as ``x[1] = 5`` is not possible. The function
:func:`~pytenscalc.symbolic.shaping.subsasgn` builds the modified tensor instead:

.. code-block:: python

   x5 = tc.subsasgn(x, 1, 5.0)
   print(tc.evaluate(x5, {"x": [1, 2, 3]}))  # [1. 5. 3.]

Creating structured matrices
----------------------------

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

The function :func:`~pytenscalc.symbolic.shaping.diag` builds a diagonal matrix from a vector (or
extracts the diagonal of a square matrix), and the function
:func:`~pytenscalc.symbolic.shaping.vec2tensor` builds other structured matrices from the entries of
a vector. With ``v`` an optimization variable, these matrices are optimization variables with a
structure: the solver only works with the entries of ``v``.

- Diagonal matrix:

  .. code-block:: python

     N = 4
     d = tc.variable("d", N)
     D = tc.diag(d)  # N-by-N, with d on the diagonal

- Lower-triangular matrix:

  .. code-block:: python

     i, j = np.tril_indices(N)  # subscripts of the lower triangle
     v = tc.variable("v", len(i))
     L = tc.vec2tensor(v, (N, N), np.stack([i, j], axis=1))
     print(tc.evaluate(L, {"v": np.arange(1, 11)}))
     # [[ 1.  0.  0.  0.]
     #  [ 2.  3.  0.  0.]
     #  [ 4.  5.  6.  0.]
     #  [ 7.  8.  9. 10.]]

- Symmetric matrix, from the same entries of the lower triangle, copied above the diagonal:

  .. code-block:: python

     below = np.flatnonzero(i > j)  # entries of v strictly below the diagonal
     subscripts = np.concatenate([np.stack([i, j], axis=1), np.stack([j[below], i[below]], axis=1)])
     S = tc.vec2tensor(tc.concatenate([v, v[below]]), (N, N), subscripts)
     print(tc.evaluate(S, {"v": np.arange(1, 11)}))
     # [[ 1.  2.  4.  7.]
     #  [ 2.  3.  5.  8.]
     #  [ 4.  5.  6.  9.]
     #  [ 7.  8.  9. 10.]]

- Matrix with the sparsity pattern of a known matrix ``P``:

  .. code-block:: python

     P = np.array([[1, 0, 2], [0, 3, 0]])
     rows, columns = np.nonzero(P)
     p = tc.variable("p", len(rows))
     Q = tc.vec2tensor(p, P.shape, np.stack([rows, columns], axis=1))
     print(Q.shape)  # (2, 3)

The rest of this section matters mainly for large problems on the ``"c-blocks"`` backend, and can be
skipped on a first read. Subscripts that follow a regular pattern (a slice, a diagonal, a sub-block)
are stored as an :class:`~pytenscalc.symbolic.affine.AffineBlock`: the subscripts ``start + k_0
steps[0] + k_1 steps[1] + ...`` for ``0 <= k_i < counts[i]``, the first coordinate the fastest. A
block can also be given directly, which avoids listing the subscripts of a large tensor:

.. code-block:: python

   u = tc.variable("u", N - 1)
   # the entries of u on the first diagonal above the main one: (k, k + 1), k = 0, ..., N - 2
   U = tc.vec2tensor(u, (N, N), tc.AffineBlock((0, 1), ((1, 1),), (N - 1,)))
   print(U.same_as(tc.diag(u, 1)))  # True
