Operations on symbolic expressions
==================================

This chapter lists the operations that build new expressions from old ones: indexing, reshaping
and concatenation, arithmetic, tensor products, comparisons and constraints, entry-by-entry
functions, linear systems, inverses and determinants, derivatives and substitution. The last section
builds structured matrices, such as symmetric ones. Most are Python operators on :class:`~pytenscalc.symbolic.node.Expression` objects,
the others are functions of the package (``import pytenscalc as tc``).

The examples check their results against numpy with :func:`tc.evaluate
<pytenscalc.symbolic.evaluate.evaluate>`, which computes the value of an expression for given values
of its variables. They share the variables below.

.. code-block:: python

   import numpy as np
   import pytenscalc as tc

   rng = np.random.default_rng(0)
   A = tc.variable("A", 3, 2)
   x = tc.variable("x", 2)
   y = tc.variable("y", 3)
   A0 = rng.standard_normal((3, 2))
   x0 = rng.standard_normal(2)
   y0 = rng.standard_normal(3)
   values = {"A": A0, "x": x0, "y": y0}

Indexing, reshaping and concatenation
-------------------------------------

Expressions are indexed as numpy arrays, with 0-based indices. The examples of this section use
variables of their own:

.. code-block:: python

   a = tc.variable("a", 3, 4)  # a 3-by-4 matrix
   v = tc.variable("v", 3)  # a 3-vector
   t = tc.variable("t")  # a scalar

The rules of indexing:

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

   print(tc.evaluate(a[[0, 2], [1, 3]], {"a": np.arange(12).reshape(3, 4)}))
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
   * - ``tc.diag(v, k)``, ``tc.diag(x)``
     - For a vector ``v`` of length ``n``, the square matrix of size ``n + abs(k)`` with ``v`` on
       its ``k``-th diagonal (0 the main diagonal, the default; ``k > 0`` above it, ``k < 0``
       below). For a square matrix ``x``, the vector of its main diagonal; other diagonals of a
       matrix cannot be extracted.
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
   * - ``tc.as_dense(X)``
     - The same values as ``X``, stored as a full array: computations that use the result do not
       take advantage of the entries of ``X`` known to be zero.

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
   print(tc.concatenate([v, v], axis=1).shape)  # (3, 2): the 3-vectors become 3-by-1 matrices
   print(tc.concatenate([v, v]).shape)  # (6,)
   print(tc.hstack([v, v]).shape)  # (6,), as numpy
   print(tc.vstack([v, v]).shape)  # (2, 3), as numpy

Since expressions are immutable, an assignment such as ``v[1] = 5`` is not possible. The function
:func:`~pytenscalc.symbolic.shaping.subsasgn` builds the modified tensor instead:

.. code-block:: python

   v5 = tc.subsasgn(v, 1, 5.0)
   print(tc.evaluate(v5, {"v": [1, 2, 3]}))  # [1. 5. 3.]

Arithmetic operations
---------------------

The arithmetic operators of Python build expressions. Numbers and numpy arrays may appear on either
side of an operator; they become constants.

.. code-block:: python

   z = 2 * A @ x - y / 4 + 1
   np.testing.assert_allclose(tc.evaluate(z, values), 2 * A0 @ x0 - y0 / 4 + 1)

.. list-table:: Arithmetic operations
   :header-rows: 1
   :widths: 3 7

   * - Usage
     - Description
   * - ``X + Y``, ``X - Y``, ``-X``
     - Entry-by-entry sum and difference (:func:`tc.plus <pytenscalc.symbolic.arithmetic.plus>`,
       :func:`tc.minus <pytenscalc.symbolic.arithmetic.minus>`).
   * - ``X * Y``
     - Entry-by-entry product (:func:`tc.times <pytenscalc.symbolic.arithmetic.times>`, MATLAB's
       ``.*``), not the matrix product.
   * - ``X / Y``
     - Entry-by-entry division (:func:`tc.rdivide <pytenscalc.symbolic.arithmetic.rdivide>`,
       MATLAB's ``./``). MATLAB's left division ``X .\ Y`` is ``Y / X``.
   * - ``X @ Y``
     - Matrix product (:func:`tc.mtimes <pytenscalc.symbolic.arithmetic.mtimes>`, MATLAB's ``*``),
       which adapts to the shapes of the operands as described below.
   * - ``X ** p``
     - Entry-by-entry power (:func:`tc.power <pytenscalc.symbolic.arithmetic.power>`, MATLAB's
       ``.^``). The exponent ``p`` must be a number, not an array or an expression.
   * - ``tc.matrix_power(X, p)``
     - Matrix power (MATLAB's ``X^p``), only for ``p`` equal to 1, 2 or 3.
   * - ``tc.sum(X, axis)``
     - Sum of the entries along the dimension ``axis``, or the dimensions in the sequence ``axis``,
       which disappear from the result; ``axis=None`` (the default) sums all the entries. The
       method ``X.sum(axis)`` does the same.
   * - ``tc.max(X, axis)``, ``tc.min(X, axis)``
     - Largest and smallest entries along some dimensions, with the same ``axis`` argument as
       ``tc.sum``. Unlike MATLAB's ``max(X)``, which reduces the first dimension, the default
       reduces all of them. There is no second output with the indices.
   * - ``tc.trace(X)``
     - Trace of a square matrix. For a tensor with more dimensions, the sum over the diagonal of
       the first two.
   * - ``tc.norm(x, order)``
     - Norm of a vector: ``order`` 2 (the default), 1, ``np.inf`` or another number ``p``; for a
       matrix, ``order`` 1, ``np.inf`` or ``"fro"`` (Frobenius). The 1- and infinity norms of a
       matrix and the infinity norm of a vector have no derivative. Norms are not smooth, which
       is a problem in optimizations (see :ref:`optimization-smoothness`).
   * - ``tc.sum_squares(x)``, ``tc.sum_squares(x, W)``
     - Sum of the squares of the entries of a tensor, the square of the Euclidean (or Frobenius)
       norm; with a square matrix ``W`` and a vector ``x``, the quadratic form ``x @ W @ x``. It
       has the value of ``tc.norm(x)**2`` but simpler derivatives, and no square root.
   * - ``tc.quad_over_lin(x, t, axis)``
     - Sum of the squares of the entries of ``x`` (along some dimensions, with the same ``axis``
       argument as ``tc.sum``), divided by ``t``. In an optimization with the constraint ``t >= 0``,
       it is recognized as convex, and ``tc.quad_over_lin(x, t) <= t`` is a smooth way to write
       ``tc.norm(x) <= t`` (see :ref:`optimization-smoothness`).
   * - ``tc.norm1(x)``
     - Sum of the absolute values of the entries; not smooth where an entry is 0 (see
       :ref:`optimization-smoothness`).
   * - ``tc.norminf(x)``
     - Largest absolute value of the entries; it has no derivative.
   * - ``tc.maximum(X, Y)``, ``tc.minimum(X, Y)``
     - Entry-by-entry largest and smallest of two tensors (MATLAB's ``max(X,Y)`` and
       ``min(X,Y)``).
   * - ``tc.where(c, X, Y)``
     - ``X`` when the scalar ``c`` is not zero, else ``Y`` (0 when omitted): turns a term on or off
       with a parameter. The one not chosen is computed but has no effect, even when it is NaN or
       infinite; ``c`` counts as a constant in the derivatives.
   * - ``tc.largest_step(x, dx)``
     - Largest step :math:`\alpha > 0` with ``x + alpha * dx >= 0``, for ``x >= 0`` (the step of an
       :term:`interior-point <interior-point method>` method).
   * - ``tc.tprod(...)``, ``tc.einsum(...)``
     - Tensor product (see :ref:`operations-tprod`).

The functions ``tc.sum``, ``tc.max`` and ``tc.min`` are also available as ``tc.tensor_sum``,
``tc.tensor_max`` and ``tc.tensor_min``, names that do not hide Python's built-in functions after a
``from pytenscalc import *``. The functions ``tc.max``, ``tc.min``, ``tc.maximum`` and
``tc.minimum`` have no derivative: an expression that uses them can be evaluated and turned into
code, but not differentiated. So they cannot be used in the cost or the constraints of a solver, only in its
outputs. To minimize a maximum, minimize a new variable that is at least each of the terms
(:ref:`optimization-smoothness`).

Operations that cost much more than those of this table, such as solving linear systems, inverting
a matrix and computing its determinant, come later, in :ref:`operations-linear-systems`.

.. code-block:: python

   np.testing.assert_allclose(tc.evaluate(tc.sum(A, 0), values), A0.sum(axis=0))
   np.testing.assert_allclose(tc.evaluate(A.sum(), values), A0.sum())
   np.testing.assert_allclose(tc.evaluate(tc.max(A, 1), values), A0.max(axis=1))
   np.testing.assert_allclose(tc.evaluate(tc.maximum(x, 0), values), np.maximum(x0, 0))
   np.testing.assert_allclose(tc.evaluate(x**3, values), x0**3)

No broadcasting
~~~~~~~~~~~~~~~

The entry-by-entry operations (``+``, ``-``, ``*``, ``/``, ``tc.maximum``, ``tc.minimum``) need
operands of the same shape, except for scalars (see :ref:`no broadcasting
<basics-no-broadcasting>`):

.. code-block:: python

   try:
       A + x
   except ValueError as error:
       print(error)  # operands of different shapes: (3, 2) and (2,)

To combine tensors of different shapes, repeat the smaller one explicitly with :func:`tc.repmat
<pytenscalc.symbolic.shaping.repmat>`, or write the product with :ref:`tc.tprod <operations-tprod>`.

The matrix product
~~~~~~~~~~~~~~~~~~

What the operator ``@`` computes depends on the number of dimensions of the operands:

- matrix ``@`` matrix: the matrix product, ``X.shape[1] == Y.shape[0]``;
- matrix ``@`` vector: the product of a matrix and a column vector, ``X.shape[1] == Y.shape[0]``;
- vector ``@`` matrix: the product of a row vector and a matrix, ``X'Y``, with
  ``X.shape[0] == Y.shape[0]``; when instead ``Y`` has a single row (shape ``(1, m)``), ``X`` is
  taken as a column (shape ``(n, 1)``) and the result is the ``n``-by-``m`` matrix ``X Y``;
- vector ``@`` vector: the inner product, a scalar;
- scalar ``@`` tensor or tensor ``@`` scalar: the product of every entry by the scalar.

Other combinations, such as a tensor with 3 dimensions, raise a ``ValueError``; use
:ref:`tc.tprod <operations-tprod>` for them.

.. code-block:: python

   np.testing.assert_allclose(tc.evaluate(y @ A, values), y0 @ A0)
   np.testing.assert_allclose(tc.evaluate(x @ x, values), x0 @ x0)
   np.testing.assert_allclose(tc.evaluate(A.T @ A, values), A0.T @ A0)

.. _operations-tprod:

Tensor product
--------------

Some products cannot be written with ``*`` and ``@``: those of tensors with 3 or more dimensions, or
an outer product. The function :func:`tc.tprod <pytenscalc.symbolic.tprod.tprod>` writes them all;
readers who know numpy's ``einsum`` can use ``tc.einsum``, at the end of this section, instead. It
includes as special cases the matrix product ``@``, the sums ``tc.sum``, the transpose, the trace and
the main diagonal of a matrix, and the squared Euclidean norm of a vector. It is called with operands,
each followed by its labels:

.. code-block:: python
   :class: no-test

   tc.tprod(X1, labels1, X2, labels2, ...)

The labels of an operand are a tuple of integers with one entry per dimension (a single integer for
a vector). They define the result :math:`Y` as a sum of products:

.. math::

   Y[y_1, y_2, \dots] = \sum_{s_1} \sum_{s_2} \cdots
   X_1[\dots] \, X_2[\dots] \cdots

where the subscripts of the operands are matched to :math:`y_1, y_2, \dots` and
:math:`s_1, s_2, \dots` by the labels:

- a positive label ``k`` makes that dimension the ``k``-th dimension of the result, subscript
  :math:`y_k` (labels count from 1, as in TensCalc, not from 0);
- a negative label ``-k`` makes that dimension's subscript :math:`s_k`, summed over;
- dimensions with the same label, in one operand or in several, have the same subscript, so they
  must have the same length; a label repeated within an operand takes its diagonal.

The positive labels used must be ``1, 2, ..., n`` with none missing, and the result has ``n``
dimensions (a scalar when there is no positive label); the negative labels used must likewise be
``-1, -2, ..., -m``. 

For example, ``tc.tprod(A, (1, -1), x, -1)`` is the product of the matrix ``A`` and the vector ``x``:
the rows of ``A`` have the label 1, so they are the only dimension of the result, and the columns of
``A`` and the entries of ``x`` share the label -1, so they are multiplied together and summed,
:math:`Y[y_1] = \sum_{s_1} A[y_1, s_1] \, x[s_1]`. The examples below compare this product and others
with their numpy forms:

.. code-block:: python

   B = tc.variable("B", 2, 4)
   C = tc.variable("C", 2, 2)
   B0 = rng.standard_normal((2, 4))
   C0 = rng.standard_normal((2, 2))
   values.update(B=B0, C=C0)

   checks = [
       (tc.tprod(A, (1, -1), x, -1), A0 @ x0),  # A @ x
       (tc.tprod(A, (1, -1), B, (-1, 2)), A0 @ B0),  # A @ B
       (tc.tprod(A, (2, 1)), A0.T),  # transpose
       (tc.tprod(A, (1, -1)), A0.sum(axis=1)),  # sum of each row
       (tc.tprod(x, -1, x, -1), x0 @ x0),  # squared Euclidean norm
       (tc.tprod(A, (-1, -2), A, (-1, -2)), np.sum(A0**2)),  # squared Frobenius norm
       (tc.tprod(C, (1, 1)), np.diag(C0)),  # main diagonal
       (tc.tprod(C, (-1, -1)), np.trace(C0)),  # trace
       (tc.tprod(A, (1, 2), x, 3), np.einsum("ij,k->ijk", A0, x0)),  # outer product
   ]
   for product, expected in checks:
       np.testing.assert_allclose(tc.evaluate(product, values), expected)

The function :func:`tc.einsum <pytenscalc.symbolic.tprod.einsum>` writes the same products in
numpy's notation, which it translates into a ``tprod``. The output subscripts must be given
explicitly, after ``->``; indices missing from the output are summed.

.. code-block:: python

   product = tc.einsum("ij,jk->ik", A, B)
   np.testing.assert_allclose(tc.evaluate(product, values), A0 @ B0)

Products are simplified when they are built: a product whose operand is itself a product is merged
into a single ``tprod``, and products with identity matrices, tensors of ones or zeros are
simplified, so the form displayed for an expression may differ from the one written.

Comparisons and constraints
---------------------------

The constraints of an optimization are written with Python's comparison operators: ``X == Y``,
``X >= Y`` and ``X <= Y`` build constraints, which are passed to the solvers (see
:doc:`optimization`). They do not compare values: the result is not true or false.

.. list-table:: Constraints
   :header-rows: 1
   :widths: 3 7

   * - Usage
     - Description
   * - ``X == Y``
     - Every entry of ``X - Y`` is zero.
   * - ``X >= Y``, ``X > Y``
     - Every entry of ``X - Y`` is nonnegative. For a numerical solver, with its finite precision,
       ``>`` and ``>=`` are the same constraint.
   * - ``X <= Y``, ``X < Y``
     - Every entry of ``Y - X`` is nonnegative.
   * - ``tc.matrix_ge(X, Y)``, ``tc.matrix_le(X, Y)``
     - The matrix ``X - Y`` (``Y - X`` for ``matrix_le``) is positive definite; for a nonsymmetric
       matrix, its symmetric part is (TensCalc's ``mge`` and ``mle``). ``tc.optimize``,
       ``tc.equilibrium`` and ``tc.minmax`` accept them (:ref:`optimization-semidefinite`).

The operands follow the rules of the entry-by-entry operations: the same shape, or a scalar with a
tensor. The operator ``!=`` raises a ``TypeError``, and so does the truth value of an expression,
so ``if x >= 0:`` cannot test the value of ``x``. Python's chained form ``0 <= x <= 1`` raises this error
too: write two constraints, ``x >= 0`` and ``x <= 1``. Evaluated with ``tc.evaluate``, a constraint gives the difference in the table above (``X - Y`` for
``X >= Y``, ``Y - X`` for ``X <= Y``), not true or false. This checks a starting point: an inequality
holds where its value is nonnegative, and an equality where its value is zero.

The functions :func:`tc.all <pytenscalc.symbolic.arithmetic.tensor_all>` and :func:`tc.any
<pytenscalc.symbolic.arithmetic.tensor_any>` (also ``tc.tensor_all`` and ``tc.tensor_any``) reduce
a tensor along some dimensions, with the ``axis`` argument of ``tc.sum``: their entries are 1 when
all (or some) of the reduced entries are nonzero, and 0 otherwise. Since a constraint evaluates to a
difference, ``tc.all(x >= 0)`` tests whether no entry of ``x`` is zero, not whether all are
nonnegative.

.. code-block:: python

   np.testing.assert_allclose(tc.evaluate(tc.all(A, 0), values), np.all(A0 != 0, axis=0))
   np.testing.assert_allclose(tc.evaluate(y >= A @ x, values), y0 - A0 @ x0)

Entry-wise functions
--------------------

The functions below apply to each entry of a tensor and return a tensor of the same shape.

.. list-table:: Entry-wise functions
   :header-rows: 1
   :widths: 3 7

   * - Usage
     - Description
   * - ``tc.exp(X)``, ``tc.log(X)``
     - Exponential and natural logarithm.
   * - ``tc.sin(X)``, ``tc.cos(X)``, ``tc.tan(X)``
     - Sine, cosine and tangent, in radians.
   * - ``tc.atan(X)``
     - Inverse tangent, in radians.
   * - ``tc.square(X)``, ``tc.cube(X)``, ``tc.sqrt(X)``
     - Square, cube and square root. The powers ``X**2``, ``X**3`` and ``X**0.5`` give these
       functions.
   * - ``X ** p``
     - Power, with a number ``p``.
   * - ``tc.round(X)``, ``tc.ceil(X)``, ``tc.floor(X)``
     - Rounding to the nearest integer, toward :math:`+\infty` and toward :math:`-\infty`; their
       derivative is zero. There is no argument for a number of digits. The generated C code rounds
       halves away from zero, numpy rounds them to even.
   * - ``tc.abs(X)``, ``tc.sign(X)``
     - Absolute value; sign (1, 0 or -1 for a positive, zero or negative entry).
   * - ``tc.heaviside(X)``
     - Step function: 1, 0.5 or 0 for a positive, zero or negative entry.
   * - ``tc.relu(X)``
     - Rectified linear unit, ``max(X, 0)``.
   * - ``tc.softplus(X)``
     - Smooth rectified linear unit, :math:`\log(1 + e^x)`.
   * - ``tc.sigmoid(X)``
     - Smooth step function, :math:`1 / (1 + e^{-x})`, the derivative of ``softplus``.
   * - ``tc.normpdf(X)``
     - Probability density of the standard normal distribution, :math:`e^{-x^2/2} / \sqrt{2\pi}`;
       there are no arguments for another mean or standard deviation.
   * - ``tc.lngamma(X)``
     - Natural logarithm of the gamma function; it has no derivative.

In the cost or the constraints of a solver, avoid the functions with corners or jumps. ``tc.abs`` and
``tc.relu`` have a corner at 0, where the solver may fail to converge (:ref:`optimization-smoothness`
gives the remedy for absolute values), and the derivative of ``tc.round``, ``tc.ceil``, ``tc.floor``,
``tc.sign`` and ``tc.heaviside`` is zero, so the solver does not see that they change. ``tc.softplus``
and ``tc.sigmoid`` are smooth versions of ``tc.relu`` and ``tc.heaviside``.

Each of these functions is a shorthand for :func:`tc.componentwise
<pytenscalc.symbolic.componentwise.componentwise>` with the function's name, so ``tc.exp(X)`` is
``tc.componentwise(X, "exp")``.

.. code-block:: python

   np.testing.assert_allclose(tc.evaluate(tc.exp(A) * tc.sin(A), values), np.exp(A0) * np.sin(A0))
   np.testing.assert_allclose(tc.evaluate(tc.softplus(x), values), np.log(1 + np.exp(x0)))

New entry-wise functions
~~~~~~~~~~~~~~~~~~~~~~~~

A function that is not in the table can be added. It is registered once under a name, with :func:`tc.register <pytenscalc.symbolic.componentwise.register>`,
and expressions refer to it by that name. The registration gives:

- the name;
- a numpy function, which computes the values of the entries of an array;
- the C expression of one entry, used by the C :term:`backend`: a string where ``{x}`` stands for the
  argument (pyTensCalc puts it in parentheses, so a template such as ``{x}*{x}`` is safe);
- optionally, the derivative: a function that takes the argument, an Expression, and returns the
  Expression of the derivative at each entry. Without it, the new function cannot be
  differentiated.

For example, the function :math:`x / (1 + |x|)`, whose derivative is :math:`1 / (1 + |x|)^2` (the
example checks it with ``tc.gradient``, described in :ref:`operations-derivatives`):

.. code-block:: python

   tc.register(
       "softsign",
       lambda v: v / (1 + np.abs(v)),
       "{x}/(1+fabs({x}))",
       lambda v: 1 / tc.square(1 + tc.abs(v)),
   )

   s = tc.componentwise(x, "softsign")
   np.testing.assert_allclose(tc.evaluate(s, values), x0 / (1 + np.abs(x0)))
   ds = tc.gradient(s, x)  # shape (2, 2), diagonal
   np.testing.assert_allclose(tc.evaluate(ds, values), np.diag(1 / (1 + np.abs(x0)) ** 2))

The registration holds for the rest of the Python session; another program must register the
function again before it builds expressions that use it.

.. _operations-linear-systems:

Linear systems, inverses and determinants
-----------------------------------------

The functions of this section solve linear systems :math:`S Z = B` and compute the inverse, the
determinant, the logarithm of the determinant and the trace of the inverse of a square matrix
:math:`S`. Internally, they all start by factoring :math:`S`, the costliest step, and you choose the :term:`factorization`: factor the matrix with :func:`tc.ldl
<pytenscalc.symbolic.linalg.ldl>` (symmetric matrices) or :func:`tc.lu
<pytenscalc.symbolic.linalg.lu>` (any square matrix) and pass the factorization to the function
(`Which factorization to use`_ helps choose):

.. code-block:: text

   tc.det(tc.lu(S))         tc.det(tc.ldl(S))
   tc.logdet(tc.lu(S))      tc.logdet(tc.ldl(S))
   tc.inv(tc.lu(S))         tc.inv(tc.ldl(S))
   tc.traceinv(tc.lu(S))    tc.traceinv(tc.ldl(S))
   tc.solve(tc.lu(S), b)    tc.solve(tc.ldl(S), b)

The functions ``tc.ldl`` and ``tc.lu`` return the whole factorization as a single expression, which
only the functions that take a factorization accept; passing a plain matrix to ``tc.det``,
``tc.logdet``, ``tc.inv`` or ``tc.traceinv`` raises a ``TypeError``. MATLAB's ``A \ b`` is
``tc.solve``, since Python has no ``\`` operator.

Writing the factorization twice does not factor the matrix twice: the two expressions
``tc.ldl(S)`` are structurally identical, so the generated code computes them once. The two forms
below give the same computation:

.. code-block:: python

   S = tc.variable("S", 4, 4)
   b = tc.variable("b", 4)
   M0 = rng.standard_normal((4, 4))
   S0 = M0 @ M0.T + 4 * np.eye(4)  # symmetric positive definite
   b0 = rng.standard_normal(4)
   values.update(S=S0, b=b0)

   F = tc.ldl(S)
   determinant, solution = tc.det(F), tc.solve(F, b)
   determinant, solution = tc.det(tc.ldl(S)), tc.solve(tc.ldl(S), b)
   assert tc.ldl(S).same_as(F)

   np.testing.assert_allclose(tc.evaluate(determinant, values), np.linalg.det(S0))
   np.testing.assert_allclose(tc.evaluate(solution, values), np.linalg.solve(S0, b0))

.. list-table:: Linear systems, inverses and determinants
   :header-rows: 1
   :widths: 3 7

   * - Usage
     - Description
   * - ``tc.ldl(S)``
     - LDL factorization of a symmetric matrix; only the lower triangle of ``S`` is read, without
       checking that ``S`` is symmetric, and the derivatives through it follow that lower triangle.
   * - ``tc.lu(S)``
     - LU factorization of a square matrix.
   * - ``tc.lu_sym(S)``
     - LU factorization of a symmetric matrix, built from its lower triangle as ``tc.ldl``.
   * - ``tc.solve(F, B)``
     - Solution ``Z`` of ``S @ Z = B`` (MATLAB's ``S \ B``), for a factorization ``F`` of the square
       nonsingular matrix ``S`` and a tensor ``B`` with ``B.shape[0] == S.shape[0]`` (more
       dimensions are solved column by column). There is no least-squares solution for a
       non-square ``S``. Unlike TensCalc, ``F`` may also be the matrix ``S`` itself; the generated
       code then factors it with LU.
   * - ``tc.mrdivide(X, Y)``
     - MATLAB's ``X / Y``; only the division by a scalar has a derivative.
   * - ``tc.inv(F)``
     - Inverse of the factorized matrix.
   * - ``tc.det(F)``
     - Determinant of the factorized matrix.
   * - ``tc.logdet(F)``
     - :math:`\log|\det S|`; its derivatives assume :math:`\det S > 0`. It has the value of
       ``tc.log(tc.det(F))``, but simpler derivatives.
   * - ``tc.traceinv(F)``
     - Trace of the inverse of the factorized matrix. It has the value of
       ``tc.trace(tc.inv(F))``, but simpler derivatives.
   * - ``tc.ldl_l(F)``, ``tc.ldl_d(F)``
     - For an LDL factorization ``F``, the unit lower-triangular factor (up to a permutation) and
       the diagonal factor, as a vector.
   * - ``tc.lu_l(F)``, ``tc.lu_u(F)``, ``tc.lu_d(F)``
     - For an LU factorization ``F``, the unit lower-triangular factor with its rows permuted, the
       upper-triangular factor (up to a permutation of its columns), with ``S = lu_l @ lu_u``, and
       the diagonal of the upper-triangular factor, as a vector.

The factors returned by ``tc.ldl_l``, ``tc.ldl_d``, ``tc.lu_l``, ``tc.lu_u`` and ``tc.lu_d`` depend
on the permutations, which differ between ``tc.evaluate`` and the generated code (and TensCalc):
their products give back the matrix, but their entries differ. The solutions, inverses and
determinants are the same.

.. code-block:: python

   np.testing.assert_allclose(tc.evaluate(tc.logdet(F), values), np.log(np.linalg.det(S0)))
   np.testing.assert_allclose(tc.evaluate(tc.inv(tc.lu(S)), values), np.linalg.inv(S0))
   L, D = tc.evaluate([tc.ldl_l(F), tc.ldl_d(F)], values)
   np.testing.assert_allclose(L @ np.diag(D) @ L.T, S0)
   np.testing.assert_allclose(tc.evaluate(tc.sum_squares(b, S), values), b0 @ S0 @ b0)

Which factorization to use
~~~~~~~~~~~~~~~~~~~~~~~~~~

Both factorizations solve a linear system by elimination: each step divides by a :term:`pivot`, a
diagonal entry of the matrix being reduced, and a zero pivot makes the elimination fail.

- The LDL factorization is faster and needs less memory, but:

  - it is only for symmetric matrices: the entries above the main diagonal are ignored;
  - it does not exchange rows to avoid a small pivot (it does not *pivot*), so a pivot that becomes
    zero for some values gives a division by zero. A zero on the diagonal of the matrix is not always
    a problem, since the earlier steps of the elimination can turn it into a nonzero; when the zeros
    known in advance show that no step can, code generation fails with an error that suggests
    ``tc.lu``.

- The LU factorization is a little slower and stores both factors, but it applies to nonsymmetric
  matrices, and to the symmetric ones that LDL rejects because of such zeros.

In short, use ``tc.ldl`` for a symmetric positive definite matrix, such as ``A.T @ A`` plus a positive
multiple of the identity, and ``tc.lu`` when in doubt.

The rest of this section can be skipped on a first read. Both factorizations use "psychologically
triangular" factors: triangular up to a permutation (an order of elimination of the unknowns). On
the C :term:`backends <backend>`, the permutations are chosen when the code is generated, from the :term:`sparsity pattern`
of the matrix, to reduce the fill-in of sparse factors and the computation time: a minimum degree
ordering (or the :term:`stages <stage>` of the problem, the blocks that repeat once per time step in :term:`MPC` and :term:`MHE`
problems, on ``c-blocks``) for LDL, and for LU SuperLU's ordering with threshold pivoting on random
values in the sparsity pattern (or an LU on the stages, on ``c-blocks``); the C code does not pivot
at run time. Fill-in is the entries that are zero in the matrix but not in its factors. The Python
sparse backends factor with QDLDL, which orders at run time but does not pivot numerically, and
SciPy's ``splu``, which orders and pivots at run time.

The function :func:`tc.chol <pytenscalc.symbolic.linalg.chol>` builds a Cholesky factorization,
but, as in TensCalc, no code can be generated for it; use ``tc.ldl`` instead.

Parts of a computation in single precision
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This section can be skipped: by default, every number has about 16 significant digits (*double
precision*, 64 bits). ``tc.single(X)`` rounds a tensor to about 7 digits (*single precision*, 32
bits), and ``tc.double(X)`` converts it back. What is computed from single tensors is single, and an
operation with a double operand is double, as in numpy; constants do not count. Numbers in single
precision take half the memory, and long loops over them can run faster. Variables and parameters
are still set, and results returned, in double precision. The conversions overrule the default
precision of a computation, that of its variables: double, unless the computation is created with
``Computation(precision="single")`` (:class:`~pytenscalc.codegen.core.computation.Computation`), or a solver
with the option ``precision="single"``.

A usual pattern solves equations :math:`M z = v` with the costly part, the factorization of the
matrix, in single precision, then corrects the solution with its error computed in double:

.. code-block:: python

   M, v = A @ A.T + 5 * tc.eye(3, 3), A @ x
   factor = tc.ldl(tc.single(M))
   z = tc.double(tc.solve(factor, tc.single(v)))
   corrected = z + tc.solve(factor, tc.single(v - M @ z))

   M0, v0 = tc.evaluate([M, v], values)
   exact = np.linalg.solve(M0, v0)
   np.testing.assert_allclose(tc.evaluate(z, values), exact, rtol=1e-4)
   np.testing.assert_allclose(tc.evaluate(corrected, values), exact, rtol=1e-9)

The derivative of the two conversions is 1. On the Python backends, an operation with an array of
constants is computed in double. In a solver, the option ``precision="mixed"``
(:doc:`optimization`) does this for its own equations.

.. _operations-derivatives:

Derivatives
-----------

The function :func:`tc.gradient <pytenscalc.symbolic.gradient.gradient>` computes the partial
derivatives of an expression with respect to the entries of a variable. For an expression ``f`` of
shape ``(n1, ..., nN)`` and a variable ``x`` of shape ``(m1, ..., mM)``, ``g = tc.gradient(f, x)``
has shape ``(n1, ..., nN, m1, ..., mM)``, with entries

.. math::

   g[i_1, \dots, i_N, j_1, \dots, j_M]
   = \frac{\partial f[i_1, \dots, i_N]}{\partial x[j_1, \dots, j_M]}.

For a scalar ``f`` and a vector ``x`` of length ``n``, the :term:`gradient` is the usual vector of length
``n``; the gradient of that gradient is the ``n``-by-``n`` :term:`Hessian` matrix:

.. math::

   h[i, j] = \frac{\partial g[i]}{\partial x[j]} = \frac{\partial^2 f}{\partial x[i]\,\partial x[j]}.

The method ``f.gradient(x)`` does the same. The derivatives are symbolic expressions, which can be
evaluated, differentiated again or turned into code like any other.

.. code-block:: python

   J = tc.sum_squares(A @ x - y)
   g = tc.gradient(J, x)  # shape (2,)
   np.testing.assert_allclose(tc.evaluate(g, values), 2 * A0.T @ (A0 @ x0 - y0))

   jacobian = tc.gradient(A @ x, x)  # shape (3, 2)
   np.testing.assert_allclose(tc.evaluate(jacobian, values), A0)

The function :func:`tc.hessian <pytenscalc.symbolic.gradient.hessian>` takes two derivatives at
once: ``tc.hessian(f, x, z)`` is ``tc.gradient(tc.gradient(f, x), z)``, of shape
``f.shape + x.shape + z.shape``, with entries

.. math::

   h[i_1, \dots, i_N, j_1, \dots, j_M, k_1, \dots, k_L]
   = \frac{\partial^2 f[i_1, \dots, i_N]}
          {\partial x[j_1, \dots, j_M] \, \partial z[k_1, \dots, k_L]};

``z`` defaults to ``x``. Unlike TensCalc's ``[h,g]=hessian(f,x,y)``, it returns only the second
derivatives. When the gradient is also needed, computing it with ``tc.gradient`` costs nothing more:
the derivatives are cached on each expression, and the generated code computes the common
subexpressions once.

.. code-block:: python

   H = tc.hessian(J, x)  # shape (2, 2)
   np.testing.assert_allclose(tc.evaluate(H, values), 2 * A0.T @ A0)

   mixed = tc.hessian(J, x, y)  # shape (2, 3)
   np.testing.assert_allclose(tc.evaluate(mixed, values), -2 * A0.T)

Derivatives can only be taken with respect to variables. Some operations have no derivative, and
``tc.gradient`` raises a ``NotImplementedError`` for an expression that uses them: ``tc.max``,
``tc.min``, ``tc.maximum``, ``tc.minimum``, ``tc.all``, ``tc.any``, ``tc.norminf`` (and the
infinity norm), ``tc.lngamma``, an entry-wise function registered without a derivative,
``tc.mrdivide`` by a matrix, and the factors ``tc.ldl_l``, ``tc.ldl_d``, ``tc.lu_l``, ``tc.lu_u``
and ``tc.lu_d``. The functions ``tc.round``, ``tc.ceil``, ``tc.floor``, ``tc.sign`` and
``tc.heaviside`` have a zero derivative, and ``tc.abs`` and ``tc.relu`` the derivatives ``tc.sign``
and ``tc.heaviside``, which ignore the point where they are not differentiable.

Substitution
------------

Substitution changes a formula that is already written, for example to eliminate a variable that
another expression determines, or to collect several variables in one vector. The function
:func:`tc.substitute <pytenscalc.symbolic.substitute.substitute>` replaces every occurrence of a variable in an expression by another expression of the same shape (also as the
method ``f.substitute(x, value)``). The products and sums of the result are simplified again, so a
variable replaced by zeros disappears. The expression may also be a list, tuple or dict of
expressions, and the variable a list of variables; the value is then a vector, cut into pieces in
the order of the variables, each piece reshaped to its variable's shape.

.. code-block:: python

   q = tc.variable("q", 2)
   f = tc.sum_squares(x - q)
   f_twice = tc.substitute(f, q, 2 * x)  # sum_squares(x - 2 x)
   np.testing.assert_allclose(tc.evaluate(f_twice, values), np.sum(x0**2))

   packed = tc.variable("packed", 4)
   f_packed = tc.substitute(f, [x, q], packed)  # x = packed[:2], q = packed[2:]
   p0 = rng.standard_normal(4)
   np.testing.assert_allclose(
       tc.evaluate(f_packed, {"packed": p0}), np.sum((p0[:2] - p0[2:]) ** 2)
   )

.. _basics-structured:

Structured matrices
-------------------

This section matters for problems whose variables or parameters are structured matrices (symmetric,
diagonal, Toeplitz, ...), and can be skipped on a first read.

A plain matrix variable has one unknown per entry, although the entries of a structured matrix
(symmetric, diagonal, Toeplitz, Hankel, ...) repeat or are zero: a symmetric ``n``-by-``n`` matrix has
only :math:`n(n+1)/2` different entries, and a diagonal one ``n``. To give the solver only these,
called the *free entries*, a structured matrix is built from a vector variable that holds them. :func:`tc.symmetric <pytenscalc.symbolic.structured.symmetric>`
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
:term:`structural zero` (kept sparse in the generated code):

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

- Matrix with the :term:`sparsity pattern` of a known matrix ``P``:

  .. code-block:: python

     P = np.array([[1, 0, 2], [0, 3, 0]])
     rows, columns = np.nonzero(P)
     p = tc.variable("p", len(rows))
     Q = tc.vec2tensor(p, P.shape, np.stack([rows, columns], axis=1))
     print(Q.shape)  # (2, 3)

The next paragraph and its example matter mainly for large problems on the ``"c-blocks"``
:term:`backend`, and can be skipped on a first read. Subscripts that follow a regular pattern (a slice, a diagonal, a sub-block)
are stored as an :class:`~pytenscalc.symbolic.affine.AffineBlock`: the subscripts ``start + k_0
steps[0] + k_1 steps[1] + ...`` for ``0 <= k_i < counts[i]``, the first coordinate the fastest. A
block can also be given directly, which avoids listing the subscripts of a large tensor:

.. code-block:: python

   u = tc.variable("u", N - 1)
   # the entries of u on the first diagonal above the main one: (k, k + 1), k = 0, ..., N - 2
   U = tc.vec2tensor(u, (N, N), tc.AffineBlock((0, 1), ((1, 1),), (N - 1,)))
   print(U.same_as(tc.diag(u, 1)))  # True

The derivatives of an expression of a structured matrix are taken with
respect to the variable of its free entries, as for any variable. For a symmetric matrix
:math:`S` and a scalar :math:`f`, the derivative with respect to the free entry of :math:`(i, j)`
is

.. math::

   g_{ij} = G_{ij} + G_{ji} \quad (i \ne j), \qquad g_{ii} = G_{ii},

where :math:`G` is the gradient with all the entries of :math:`S` independent: the free entry
moves :math:`S_{ij}` and :math:`S_{ji}` together. These are the derivatives a :term:`Newton step` in the
free entries needs. Halving the off-diagonal entries gives :math:`(G + G^\top)/2`, the gradient in
the inner product :math:`\mathrm{trace}(U^\top V)` of symmetric matrices, which matrix-calculus
texts use:

.. code-block:: python

   s, S = tc.symmetric("S", 2)
   B = np.array([[1.0, 2.0], [4.0, 3.0]])
   g = tc.evaluate(tc.gradient(tc.trace(tc.constant(B) @ S), s), {"S": np.eye(2)})
   print(g)  # [1. 6. 3.]: G = B' = [[1, 4], [2, 3]], with G[1, 0] + G[0, 1] = 6
