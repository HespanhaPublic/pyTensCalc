Guide for TensCalc users
========================

This page is for readers who know `TensCalc <https://github.com/hespanha/tenscalc>`_, the MATLAB
toolbox that pyTensCalc ports. It lists the names that changed, the conventions that follow Python
and numpy rather than MATLAB, and where results can differ from TensCalc's.
:doc:`differences` compares the solvers' algorithms with the published ones.

The examples on this page use the package under its usual short name:

.. code-block:: python

   import numpy as np
   import pytenscalc as tc

Names
-----

Most of TensCalc's functions keep their name, or take the name of their numpy counterpart. The
table lists the ones that changed and the most used ones. All the names in the right column are
available as ``tc.<name>`` after ``import pytenscalc as tc``, except where a module is given.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - TensCalc (MATLAB)
     - pyTensCalc (Python)
   * - ``Tvariable('x',[3,4])``
     - ``tc.variable("x", 3, 4)`` or ``tc.variable("x", (3, 4))``
   * - ``Tconstant(value,osize)``
     - ``tc.constant(value, shape)``
   * - ``Tzeros``, ``Tones``, ``Teye``
     - ``tc.zeros``, ``tc.ones``, ``tc.eye``
   * - ``X*Y`` (``mtimes``)
     - ``X @ Y`` (or ``tc.mtimes``)
   * - ``X.*Y``, ``X./Y``, ``X.^p``
     - ``X * Y``, ``X / Y``, ``X ** p``
   * - ``X'``, ``transpose(X)``
     - ``X.T``, ``tc.transpose(X)``
   * - ``permute(X,order)``
     - ``tc.transpose(X, axes)`` (numpy's convention, see below)
   * - ``X^k`` (``mpower``)
     - ``tc.matrix_power(X, k)``
   * - ``A\b``, ``b/A``
     - ``tc.solve(A, b)``, ``tc.mrdivide(b, A)``
   * - ``X(i,j)``, ``X(i,j)=Y``
     - ``X[i - 1, j - 1]``, ``X = tc.subsasgn(X, (i - 1, j - 1), Y)`` (it returns a new expression;
       ``X[...] = Y`` is not possible)
   * - ``[X;Y]``, ``[X,Y]``, ``cat(d,X,Y)``
     - ``tc.concatenate([X, Y], axis=d - 1)`` (``tc.vstack`` and ``tc.hstack`` follow numpy)
   * - ``repmat``
     - ``tc.repmat`` (``tc.tile`` follows numpy)
   * - ``sum(X,d)``, ``min``, ``max``, ``all``, ``any``
     - ``tc.sum(X, d - 1)``, ``tc.min``, ``tc.max``, ``tc.all``, ``tc.any``
   * - ``min(X,Y)``, ``max(X,Y)``
     - ``tc.minimum(X, Y)``, ``tc.maximum(X, Y)``
   * - ``X==Y``, ``X>=Y``, ``X<=Y``
     - ``X == Y``, ``X >= Y``, ``X <= Y`` (constraints, as in TensCalc)
   * - ``mge``, ``mle``
     - ``tc.matrix_ge``, ``tc.matrix_le`` (which ``tc.optimize``, ``tc.equilibrium`` and
       ``tc.minmax`` accept, unlike TensCalc's solvers)
   * - ``tprod``, ``vec2tensor``, ``norm``, ``norm1``, ``norminf``, ``diag``, ``trace``, ``reshape``
     - the same names; ``tc.einsum`` is offered besides ``tc.tprod``
   * - ``norm2``, ``clp``, ``full``
     - ``tc.sum_squares``, ``tc.largest_step``, ``tc.as_dense``
   * - ``ldl``, ``lu``, ``lu_sym``, ``chol``, ``ldl_l``, ``ldl_d``, ``lu_l``, ``lu_u``, ``lu_d``,
       ``det``, ``logdet``, ``traceinv``, ``inv``
     - the same names
   * - ``exp``, ``log``, ``cube``, ``relu``, ``heaviside``, ... and
       ``componentwise(X,fun,cfun)``
     - the same names; ``tc.register`` adds a new componentwise function, then
       ``tc.componentwise(X, name)`` applies it
   * - ``sqr``, ``srelu``, ``sheaviside``
     - ``tc.square``, ``tc.softplus``, ``tc.sigmoid``
   * - ``gradient(f,x)``
     - ``tc.gradient(f, x)`` (or ``f.gradient(x)``)
   * - ``[h,g]=hessian(f,x)``
     - ``h = tc.hessian(f, x)`` (only the Hessian; the gradient is ``tc.gradient(f, x)``)
   * - ``substitute(f,x,y)``
     - ``tc.substitute(f, x, y)``
   * - ``size(X)``, ``ndims(X)``, ``numel(X)``, ``name(X)``
     - ``X.shape``, ``X.ndim``, ``X.size``, ``X.name``
   * - ``disp(X)``, ``str(X)``
     - ``print(X)``, ``tc.to_string(X)``
   * - ``csparse``, ``declareSet``, ``declareGet``, ``declareCopy``
     - ``pytenscalc.codegen.Computation``, with ``declare_set``, ``declare_get``, ``declare_copy``
   * - ``class2compute``, ``cmex2compute``
     - ``pytenscalc.codegen.compile_python``, ``pytenscalc.codegen.compile_c``
   * - ``class2optimizeCS``, ``cmex2optimizeCS``
     - ``tc.optimize(..., backend="python")``, ``tc.optimize(..., backend="c")``
   * - ``class2equilibriumLatentCS``, ``cmex2equilibriumLatentCS``
     - ``tc.equilibrium``
   * - ``class2minmaxCS``, ``cmex2minmaxCS``
     - ``tc.minmax``
   * - ``tsIntegral``, ``tsDerivative``, ``tsODE``, ... (time series)
     - the module :mod:`pytenscalc.timeseries`, without the prefix (``integral``, ``derivative``,
       ``ode``; see :ref:`optimization-mpc`)

The TensCalc constructors are also kept under their own names: ``tc.Tvariable``,
``tc.Tconstant``, ``tc.Tzeros``, ``tc.Tones`` and ``tc.Teye`` are the same functions as
``tc.variable``, ``tc.constant``, ``tc.zeros``, ``tc.ones`` and ``tc.eye``.

:func:`~pytenscalc.symbolic.shaping.concatenate` keeps TensCalc's behavior: it extends tensors
with fewer dimensions by trailing dimensions of length 1, as TensCalc's ``cat``, so two vectors of
length 3 concatenated along dimension 1 make a 3 by 2 matrix. Likewise
:func:`~pytenscalc.symbolic.shaping.repmat` takes a vector as a column when given two counts.
``hstack``, ``vstack`` and ``tile`` follow numpy instead:

.. code-block:: python

   x = tc.variable("x", 3)
   y = tc.variable("y", 3)
   assert tc.concatenate([x, y], axis=1).shape == (3, 2)
   assert tc.concatenate([x, y]).shape == (6,)
   assert tc.repmat(x, (2, 1)).shape == (6, 1)
   assert tc.hstack([x, y]).shape == (6,)
   assert tc.vstack([x, y]).shape == (2, 3)
   assert tc.tile(x, (2, 1)).shape == (2, 3)

Operators instead of function calls
-----------------------------------

Expressions are built with Python's operators wherever one exists: ``+ - * / **``, ``@``, ``.T``,
``[]``, and ``== >= <=`` for constraints. Two of them mean something else than in MATLAB:

- The operator ``*`` multiplies entry by entry (MATLAB's ``.*``); the matrix product is ``@``.
- The transpose ``.T`` does nothing on a vector, as in TensCalc (which warns). So ``x @ y`` is the
  inner product, and ``x @ y.T`` is the same scalar, not the matrix of MATLAB's ``x*y'``: that outer
  product is ``tc.tprod(x, (1,), y, (2,))``.

As in TensCalc, only scalars are expanded to the shape of the other operand: the shapes of the two
operands of ``+`` or ``*`` must otherwise be equal (there is no numpy broadcasting).

.. code-block:: python

   A = tc.variable("A", 2, 3)
   assert (x @ y).shape == ()
   assert (A @ x).shape == (2,)
   assert (A.T @ A).shape == (3, 3)
   assert (2 * x + 1).shape == (3,)

Indexing and axes start at 0
----------------------------

Indices and axes are 0-based, and indexing follows numpy: an integer index drops its dimension,
while slices, lists and boolean masks keep it. Negative indices count from the end.

.. code-block:: python

   assert A[0].shape == (3,)
   assert A[0:1].shape == (1, 3)
   assert A[:, -1].shape == (2,)  # MATLAB's A(:,end)
   assert tc.sum(A, 0).shape == (3,)  # MATLAB's sum(A,1)

Every argument that names a dimension is 0-based: ``axis`` of ``sum``, ``min``, ``max``, ``all``,
``any``, ``concatenate`` and ``vec2tensor``, and ``axes`` of ``transpose``. Without an axis,
``tc.sum(A)`` sums every entry, as numpy (TensCalc asks for the dimension of a matrix). The
subscripts of :func:`~pytenscalc.symbolic.shaping.subsref` and
:func:`~pytenscalc.symbolic.shaping.vec2tensor` are 0-based too.

The labels of :func:`~pytenscalc.symbolic.tprod.tprod` are the exception: they are kept as in
TensCalc, with positive labels ``1, ..., n`` for the dimensions of the result and negative labels
``-1, -2, ...`` for the summations (0 cannot carry a sign). The function
:func:`~pytenscalc.symbolic.tprod.einsum` takes numpy's notation instead.

.. code-block:: python

   values = {"A": np.arange(6.0).reshape(2, 3), "x": np.array([1.0, 2.0, 3.0])}
   product = tc.tprod(A, (1, -1), x, (-1,))  # A @ x
   same = tc.einsum("ij,j->i", A, x)
   np.testing.assert_allclose(tc.evaluate(product, values), tc.evaluate(same, values))

Row-major reshape
-----------------

The function :func:`~pytenscalc.symbolic.shaping.reshape` (and the method ``X.reshape``) reads and
writes the entries in row-major order, as numpy, where MATLAB and TensCalc use column-major order.
This also changes :func:`~pytenscalc.symbolic.shaping.subsasgn`, the order in which the solvers pack
the variables into one vector, and the layout of the buffers of the generated C code (so numpy
arrays pass without copies). MATLAB's ``X(:)`` of a matrix is ``X.T.reshape(X.size)``.

.. code-block:: python

   print(tc.evaluate(A.reshape(3, 2), values))  # rows [0 1], [2 3], [4 5]
   print(tc.evaluate(A.T.reshape(6), values))  # MATLAB's A(:): [0 3 1 4 2 5]

Shapes are tuples
-----------------

A shape is a tuple of integers, and a scalar has the shape ``()``. TensCalc turns a size ``[n,1]``
into ``[n]``; pyTensCalc does not: ``tc.variable("x", 3, 1)`` is a 3 by 1 matrix, and
``tc.variable("x", 3)`` is a vector. Values given to a generated class must have the shape of the
variable.

Structured matrices (symmetric, diagonal, Toeplitz, Hankel, or any pattern) are built from a
variable of their free entries (``s, S = tc.symmetric("S", n)``), which TensCalc cannot do: only
the free entries are stored and counted as unknowns by the solvers, and derivatives are taken with
respect to them (see :ref:`basics-structured`).

Expressions are immutable values
--------------------------------

An expression is an immutable
:class:`~pytenscalc.symbolic.node.Expression` that holds its operands, and identical
subexpressions are recognized by a structural hash (``X.key``, ``X.same_as(Y)``). Two variables
with the same name and shape are the same variable, even when created separately, and nothing
needs to be cleared between problems.

.. code-block:: python

   assert tc.variable("A", 2, 3).same_as(A)

Since ``==`` builds a constraint, use ``same_as`` to compare expressions.

Solvers
-------

The function :func:`~pytenscalc.solvers.optimize_solver.optimize` replaces both ``class2optimizeCS`` and
``cmex2optimizeCS``: its argument ``backend`` chooses the generated code (``"python"`` for dense
numpy arrays, ``"python-sparse"`` and ``"python-scipy"`` for sparse storage in numpy and SciPy,
``"c"`` for scalarized C code with the solver loop in C, ``"c-blocks"``
for C code written as loops over blocks). Its arguments take Python names
(``variables`` for ``optimizationVariables``, ``outputs`` for ``outputExpressions``, a dictionary
by name), and the solver options are a
:class:`~pytenscalc.solvers.options.OptimizeOptions` (the table below gives
their names). It returns a class, whose
instances have:

- ``set(**values)``, which sets parameters and variables by name, one or several at once (TensCalc's
  ``setP_<name>`` and ``setV_<name>``);
- ``solve(mu0, max_iter, initial_regularization)``, which returns a
  :class:`~pytenscalc.solvers.result.SolveResult` with ``success``, ``reason`` (one
  :class:`~pytenscalc.solvers.result.ExitReason`, where TensCalc has a bit mask), the final gradient, gap and
  other values of the exit tests, ``iterations``
  and ``time``;
- ``get_outputs()``, which returns a dictionary of the outputs, by name.

.. code-block:: text

   % TensCalc
   Tvariable x [3];
   Tvariable b [3];
   classname=cmex2optimizeCS('classname','tmpLS','objective',norm2(x-b),...
       'optimizationVariables',{x},'constraints',{x>=0},'parameters',{b},...
       'outputExpressions',{x});
   obj=feval(classname);
   setP_b(obj,[1;-2;3]);
   setV_x(obj,[1;1;1]);
   [status,iter,time]=solve(obj,1,int32(200),int32(-1),1e-9);
   xs=getOutputs(obj);

.. code-block:: python

   b = tc.variable("b", 3)
   LeastSquares = tc.optimize(
       tc.sum_squares(x - b),
       variables=[x],
       constraints=[x >= 0],
       parameters=[b],
       outputs={"x": x},
       options=tc.OptimizeOptions(verbose_level=0),
       backend="python",
   )
   solver = LeastSquares()
   solver.set(b=np.array([1.0, -2.0, 3.0]), x=np.ones(3))
   result = solver.solve(mu0=1.0, max_iter=200)
   assert result.success
   np.testing.assert_allclose(solver.get_outputs()["x"], [1.0, 0.0, 3.0], atol=1e-3)

Output expressions may use TensCalc's placeholders for the solver's values (``lambda1_``,
``nu1_``, ``mu_``, ``Hess_``, ...): the docstring of :func:`~pytenscalc.solvers.optimize_solver.optimize`
lists those that exist. :func:`~pytenscalc.solvers.equilibrium_solver.equilibrium` and
:func:`~pytenscalc.solvers.minmax_solver.minmax` follow the same pattern, with
:class:`~pytenscalc.solvers.options.EquilibriumOptions` and
:class:`~pytenscalc.solvers.options.MinmaxOptions`.

The options that TensCalc also has:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - TensCalc
     - pyTensCalc
   * - ``gradTolerance``, ``equalTolerance``
     - ``gradient_tolerance``, ``equalities_tolerance``
   * - ``desiredDualityGap``
     - ``gap_tolerance``
   * - ``alphaMin``, ``alphaMax``
     - ``min_step``, ``max_step``
   * - ``coupledAlphas``
     - ``same_step``
   * - ``muFactorAggressive``, ``muFactorConservative``
     - ``mu_factor_fast``, ``mu_factor_slow``
   * - ``skipAffine``
     - ``affine_step``, with the opposite value
   * - ``delta``
     - ``affine_exponent``
   * - ``addEye2Hessian=false``
     - ``regularization="none"``
   * - ``adjustAddEye2Hessian=false``
     - ``regularization="fixed"``
   * - ``useInertia`` (``false`` or ``true``)
     - ``regularization="curvature"`` or ``"inertia"``
   * - ``addEye2HessianUtolerance``, ``addEye2HessianDtolerance``
     - ``regularization_tolerance``, ``regularization_tolerance_max``
   * - ``useLDL``
     - ``factorization``: ``"ldl"`` or ``"lu"``; in ``tc.equilibrium``, ``"lu"`` or
       ``"normal_equations"``
   * - ``scaleInequalities``, ``scaleCost``, ``solverVerboseLevel``
     - ``scale_inequalities``, ``scale_cost``, ``verbose_level``
   * - ``compilerOptimization``
     - ``c_flags``, a tuple of flags such as ``("-O3",)``

Generated solvers are cached: a second call with the same problem, options, backend and class name
loads the class without generating or compiling the code again. The cache is a folder
``.pytenscalc-cache`` next to the virtual environment (or the folder in the environment variable
``PYTENSCALC_CACHE``); the arguments ``cache=False`` and ``folder=...`` turn it off. TensCalc's
generators use FunParTools' pedigrees for this only when asked.

The generators also warn, at build time, about problems whose structure makes the Newton matrix
singular or hard to order, and about entries decoupled from the rest of the problem; TensCalc does
not check (:ref:`optimization-structure-warnings`).

Computations
------------

- TensCalc generates a MATLAB class, either in MATLAB code (``class2compute``) or calling a C
  library through ``mex`` (``cmex2compute``), configured by parameter-value pairs. pyTensCalc
  generates a Python class, in numpy or calling a C library through :mod:`ctypes`, configured by
  keyword arguments.
- The C code of TensCalc keeps its state in global variables. In pyTensCalc, each instance of the
  class has its own state.
- The C functions read and write values in row-major order (numpy's default), not in MATLAB's
  column-major order.

Differences in results
----------------------

Most computations give TensCalc's values up to rounding. These differences can show when results
are compared:

- **Iteration counts.** ``SolveResult.iterations`` counts Newton steps, one less than TensCalc's
  ``iter``. The backends factor the Newton matrix in different orders (the C backend with a
  fill-reducing ordering, the dense Python backend with none), so rounding differs and iteration
  counts can differ by one or two between backends.
- **Regularization.** The default rule, ``regularization="inertia_refinement"``, is not TensCalc's:
  that is ``regularization="curvature"`` in ``tc.optimize`` and ``"fixed"`` in ``tc.minmax``. The iterates, the number of Newton steps and, on nonconvex problems,
  the solution can differ (:ref:`optimization-options`).
- **Orderings of the factorizations.** The LDL and LU factorizations of the generated code use
  other orderings than MATLAB's ``symamd`` and ``lu``: on the C backends, a minimum degree ordering
  (or the stages, on ``c-blocks``) and SuperLU's ordering, chosen when the code is generated; on the
  Python sparse backends, QDLDL's and SciPy's ``splu``, at run time. Solutions, determinants and
  inverses agree; the factors ``ldl_l``, ``ldl_d``, ``lu_l``, ``lu_u`` and ``lu_d`` differ by
  permutations, and they also differ between the generated code and
  :func:`~pytenscalc.symbolic.evaluate.evaluate`.
- **Order of the nonzeros.** Sparsity patterns are kept in row-major order (TensCalc sorts them in
  column-major order).
- **Symmetric factorizations** (``ldl``, ``lu_sym``) read only the lower triangle of the matrix,
  and so do their derivatives. TensCalc's derivatives use the whole matrix, which gives wrong
  derivatives for a matrix that is not symmetric (such as a full matrix variable); they agree for a
  symmetric one.
- **Diagonal of an LU factorization.** The function ``lu_d`` returns the diagonal of ``U``, with no
  change of sign (TensCalc's scalarized code negates it when the permutations are odd, its MATLAB
  code does not).
- **NaN in minimums and maximums.** ``min``, ``max`` and ``norminf`` return NaN when any entry is
  NaN, on every backend, as numpy's ``min`` and ``max`` do. MATLAB's ``min`` skips NaN, and
  TensCalc's generated code returns NaN only when the last entry is NaN. In ``tc.optimize``, a trial step
  at which the smallest inequality is NaN counts as one that leaves the inequalities: the step is
  shortened, and if even the smallest step gives NaN, the solver stops with the reason ``NAN``.
- **Rounding in C.** The function ``round`` rounds halves away from zero in the C backend, as C
  does; the Python backends round them to even, as numpy.
- **Division in the** ``python-scipy`` **backend.** A sparse matrix divided by a dense one divides
  only its stored entries: where the matrix is structurally zero and the denominator is 0, the
  result is 0, not NaN.
- **Operations TensCalc rejects.** ``solve`` with a matrix that is not factorized, and
  ``mrdivide``, are scalarized with an LU factorization made on the fly; ``largest_step`` accepts an ``x``
  that is structurally zero where ``dx`` is not; derivatives of ``atan``, ``softplus`` and
  ``sigmoid`` exist at any order (TensCalc's third derivatives fail).
- **The C solver loop** is generated from pyTensCalc's Python loop, not taken from TensCalc's C
  templates; it prints only when compiled with a verbose flag (the option ``verbose_level``).
- **LU in the solvers** (the default of ``tc.equilibrium``, and ``factorization="lu"`` in the other
  two). The C backend's LU uses pivots fixed when the code is
  generated, as TensCalc's, and near a solution one of them can cancel to 0, which stops the solver
  with a singular Newton matrix. By default, the code of ``"c"`` (and of ``"c-blocks"`` only with
  ``stage_lu_pivot_threshold`` set, 0 by default) replaces each pivot smaller than ``1e-8``
  times the largest entry of its column by that value, keeping its sign, and refines the Newton
  direction, at most twice, while its residual relative to the right-hand side is above ``1e-8``,
  which happens only when a pivot was perturbed (the options ``lu_pivot_threshold``,
  ``lu_refinement_steps`` and ``lu_refinement_tolerance`` of
  :class:`~pytenscalc.solvers.options.EquilibriumOptions`; 0 turns the first two off). Equilibria
  are then found to tighter tolerances than with TensCalc. The function ``lu`` takes the same
  threshold (``pivot_threshold``, 0 by default).

- **Mid-point rule.** The method ``"mid_point"`` of :mod:`pytenscalc.timeseries` is the implicit mid-point
  rule, while TensCalc's ``midPoint`` matches ``tsDerivative`` to ``f`` at the samples.

pyTensCalc also fixes some errors found in TensCalc while porting it; these change results that a
TensCalc user might compare:

- ``tprod`` of two ``ones`` sharing a summation, such as ``tprod(Tones(3),-1,Tones(3),-1)``, gives 3
  (TensCalc gives 1).
- ``permute(X,order)`` in TensCalc applies the inverse permutation when it is not its own inverse
  (a 3-cycle, for example); ``tc.transpose(X, axes)`` follows numpy.
- ``mpower(X,3)`` fails in TensCalc; ``tc.matrix_power(X, 3)`` works (exponents 1, 2 and 3, as in
  TensCalc).
- ``rdivide`` of a scalar zero by a tensor has the tensor's shape.
- In ``minmax``, the update of the multiple of the identity added to the Hessian compares the
  value, not the flag, with its maximum, and equality constraints on both sides are stacked, not
  put side by side; iterates can differ from TensCalc's.
- The gradient of the Lagrangian is the placeholder ``Lf_u_``: TensCalc's help lists ``Grad_``,
  which does not exist, and swaps ``F_`` (inequalities) and ``G_`` (equalities).
