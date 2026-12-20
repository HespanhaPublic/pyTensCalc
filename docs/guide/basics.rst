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

.. _basics-structured:

Structured matrices
-------------------

This section matters for problems whose variables are structured matrices (symmetric, diagonal,
Toeplitz, ...), and can be skipped on a first read.

A structured matrix (symmetric, diagonal, Toeplitz, Hankel, ...) is built from a vector variable
that holds its free entries. :func:`tc.symmetric <pytenscalc.symbolic.structured.symmetric>`
returns both: the variable, of the :math:`n(n+1)/2` entries of the lower triangle in row-major
order, and the symmetric matrix, an expression of it, in which entry ``(i, j)`` above the diagonal
is entry ``(j, i)``. The matrix is the one to use in the cost and the constraints; the variable is
the one to pass to the solvers (as a variable to optimize or as a parameter) and to differentiate
with respect to. A value of the variable is either its free entries or the full matrix: a matrix
must have the structure (here, differ from its transpose by no more than rounding), and its free
entries are then read from its lower triangle:

.. code-block:: python

   s, S = tc.symmetric("S", 3)
   print(s, S.shape)  # S[6] (structure (3, 3)) (3, 3)
   S0 = np.array([[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]])
   print(tc.evaluate(tc.trace(S @ S), {"S": S0}))  # 33.0
   print(tc.evaluate(tc.trace(S @ S), {"S": [2.0, 1.0, 3.0, 0.0, 1.0, 4.0]}))  # 33.0

The functions :func:`tc.diagonal <pytenscalc.symbolic.structured.diagonal>`,
:func:`tc.toeplitz <pytenscalc.symbolic.structured.toeplitz>` and
:func:`tc.hankel <pytenscalc.symbolic.structured.hankel>` build the other usual structures, and
:func:`tc.structured <pytenscalc.symbolic.structured.structured>` any other from a pattern: an
integer matrix that gives, for each entry, the number of the free entry it holds, or -1 for a
structural zero (kept sparse in the generated code):

.. code-block:: python

   diagonals, T = tc.toeplitz("T", 3)  # free entry k is the diagonal i - j = k - 2
   print(tc.evaluate(T, {"T": [1.0, 2.0, 3.0, 4.0, 5.0]}))
   # [[3. 2. 1.]
   #  [4. 3. 2.]
   #  [5. 4. 3.]]
   b, Band = tc.structured("Band", [[0, 1, -1], [1, 2, 3], [-1, 3, 4]])  # symmetric tridiagonal
   print(tc.evaluate(Band, {"Band": np.arange(1.0, 6.0)}))
   # [[1. 2. 0.]
   #  [2. 3. 4.]
   #  [0. 4. 5.]]

The variable of a structured matrix carries its structure, under the matrix's name: the solvers'
messages name its entries as entries of the matrix (``S[2, 1]``), and a variable with the same name
and another structure is a different expression, which cannot be used with it in one problem or
one derivative.

A structured matrix can also be built from given pieces, each a variable, a parameter, a constant
or any expression: :func:`tc.symmetric_from <pytenscalc.symbolic.structured.symmetric_from>` takes
the diagonal and the entries below it, and
:func:`tc.structured_from <pytenscalc.symbolic.structured.structured_from>` any pattern, whose
numbers index the entries of the pieces joined in order. A constant piece removes unknowns and
constraints, for example a unit diagonal:

.. code-block:: python

   o = tc.variable("o", 3)  # the entries below the diagonal
   C = tc.symmetric_from(tc.ones(3), o)  # a 3 x 3 symmetric matrix with unit diagonal
   diagonals = tc.variable("diagonals", 2)  # the entries above and below the diagonal
   T = tc.structured_from([[0, 1, -1], [2, 0, 1], [-1, 2, 0]], [tc.ones(1), diagonals])  # tridiagonal Toeplitz

The pieces are plain expressions: they are set and passed to the solvers as any other, and the
solvers' messages name their own entries, not the matrix's.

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

- Symmetric matrix, from the same entries of the lower triangle, copied above the diagonal (a
  symmetric matrix built by ``tc.symmetric("S", N)``, above, is simpler):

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
