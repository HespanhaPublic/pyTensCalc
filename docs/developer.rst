Developer notes
===============

These notes are for those who change pyTensCalc itself: how the package is organized, how an
expression becomes a solver, the rules the code follows, and how to add an operation or a backend.
:doc:`differences` lists where the algorithms differ from the papers they are based on, and
:doc:`tenscalc-users` the changes from TensCalc, including the errors of TensCalc found while
porting it.

Package layout
--------------

The package follows the layers of TensCalc:

``src/pytenscalc/symbolic/``
   Symbolic expressions, the port of TensCalc's ``@Tcalculus``: the expression node and its
   operators (``node.py``), constructors, arithmetic, ``tprod``, the rules that simplify expressions (``simplify.py``),
   componentwise functions, shaping and indexing, linear algebra, constraints, ``gradient`` and
   ``hessian``, ``substitute``, and :func:`~pytenscalc.symbolic.evaluate.evaluate`, a numpy
   interpreter of the graph that serves as the test oracle.

``src/pytenscalc/codegen/core/``
   Code generation shared by all backends, the port of ``@csparse``: the declarations of sets,
   gets and copies (``computation.py``), the interface shared by the graphs of the three levels
   (expressions, scalar instructions, units of the block program) and the dependency groups and
   reachable order written once on it (``graphs.py``), the sparsity patterns and scalar
   instructions (``scalarization.py``), the symbolic LDL and LU factorizations
   (``factorizations.py``), the dependency groups of the scalar instructions
   (``scalar_grouping.py``), a numpy interpreter of the scalar instructions
   (``interpreter.py``), the reference for the C backend, the sparsity patterns as affine
   blocks (``blocks.py``) and the loop
   nests over these blocks (``block_instructions.py``), for the backend ``c-blocks`` (see
   `The backend c-blocks`_).

``src/pytenscalc/codegen/backends/<language>/``
   One code generator per target. The Python backend, in ``python/``, writes a Python class
   (``python_backend.py``) whose storage is chosen by a value format (``formats.py``: dense
   arrays, fixed-pattern sparse vectors, SciPy sparse matrices) and whose generated code calls
   helpers in ``runtime.py``. The JAX backend, in ``jax/``, is the Python backend's class with the
   value format ``JaxFormat`` (``formats.py``: ``jax.numpy`` statements, each group a jitted pure
   function) and its helpers in ``jax_runtime.py``. The C backend, in ``c/``, writes scalarized C
   code, compiles it with the system C compiler and loads it with ctypes (``c_backend.py``);
   ``c_blocks.py`` writes the block instructions as loop nests instead (``backend="c-blocks"``),
   with the same state and functions.

``src/pytenscalc/solvers/``
   The primal-dual interior-point solvers: options (``options.py``), constraints and packing of the
   variables (``problem.py``), the Newton systems (``ipm_build.py``, ``equilibrium_build.py``,
   ``minmax_build.py``), the solver loop in Python (``ipm_solver.py``) and its translations to C
   (``ipm_solver_c.py``) and to JAX (``ipm_solver_jax.py``), the filter line search and its
   restoration phase (``filter_search.py``, ``restoration.py``, and in C ``filter_search_c.py``), the
   front ends ``optimize``,
   ``equilibrium`` and ``minmax``, and the cache of generated solvers (``cache.py``).

``packages/pedigrees/``
   The package ``pedigrees``, a cache of outputs keyed by their parameters, which the solvers use
   for their cache. It is a member of the uv workspace, with its own ``pyproject.toml`` and tests
   (``packages/pedigrees/tests/``), and imports nothing from pyTensCalc, so that other projects can
   use it.

``tests/``
   The tests, in ``symbolic/``, ``codegen/`` and ``solvers/`` as the package, with the helpers in
   ``tests/helpers.py`` (random values, finite-difference gradients) and the tests of the
   documentation in ``tests/test_docs.py``.

From expressions to a solver
----------------------------

A computation or a solver goes through these steps:

1. **Expressions.** The user builds a graph of
   :class:`~pytenscalc.symbolic.node.Expression` nodes with operators and functions; derivatives
   are new expressions built by :func:`~pytenscalc.symbolic.gradient.gradient`.
2. **Declarations.** A :class:`~pytenscalc.codegen.core.computation.Computation` object collects the
   variables the user sets (``declare_set``), the expressions the user gets (``declare_get``) and
   the copies of expressions into variables (``declare_copy``). The solvers make these
   declarations themselves, for the variables, the parameters and the Newton system.
3. **Dependency groups.** :meth:`~pytenscalc.codegen.core.computation.Computation.graph` collects the
   unique nodes, de-duplicated by structural key, and groups them by the sets that they depend on
   and the gets and copies that need them. A generated class recomputes only the groups that a set
   or copy invalidated. Before that, the e-graph of :mod:`pytenscalc.codegen.core.rewrites` adds
   equivalent forms of the expressions and keeps the cheapest (option ``rewrite_rules``).
4. **Scalarization** (sparse backends). :func:`~pytenscalc.codegen.core.scalarization.scalarize`
   computes the structural nonzeros of each node, in row-major order, and one scalar instruction
   per nonzero, with the LDL and LU factorizations unrolled into instructions for a fixed
   ordering. The C backend groups these instructions again by dependency
   (:func:`~pytenscalc.codegen.core.scalar_grouping.scalar_groups`). The dense ``python`` and the
   ``python-scipy`` formats skip this step and work on whole tensors.
5. **Backend code.** The Python backend writes a class with ``set_*``, ``get_*`` and ``copy_*``
   methods and one method per group; the C backend writes a ``.c`` and a ``.h`` file with a state
   struct of fixed size, compiles them and wraps the library in a class with the same interface.
6. **Solver class.** The solvers add their loop to the generated class (the Python loop of
   ``ipm_solver.py``, or the same loop generated in C on the C backend, or traced into one jitted
   function on the JAX backend) and store the result in the
   cache.

The functions :func:`~pytenscalc.codegen.backends.python.python_backend.compile_python` and
:func:`~pytenscalc.codegen.backends.c.c_backend.compile_c` run steps 3 to 5 on a ``Computation``:

.. code-block:: python

   import numpy as np
   import pytenscalc as tc
   from pytenscalc.codegen import Computation, compile_python

   A = tc.variable("A", 4, 3)
   x = tc.variable("x", 3)
   y = tc.variable("y", 4)
   J = tc.sum_squares(A @ x - y)

   code = Computation()
   for v in (A, x, y):
       code.declare_set(v)
   code.declare_get([J, tc.gradient(J, x)], "get_J_and_gradient")
   LeastSquares = compile_python(code, "LeastSquares")

   computation = LeastSquares()
   computation.set_A(np.eye(4, 3))
   computation.set_x(np.ones(3))
   computation.set_y(np.zeros(4))
   value, gradient = computation.get_J_and_gradient()
   assert np.isclose(value, 3.0)

The backend c-blocks
--------------------

The backend ``c`` writes one C instruction per structural nonzero, so its code and its build grow
with the size of the problem. ``c-blocks`` writes the same computation as loop nests over blocks of
entries, so that its code grows with the number of blocks instead, and the time to generate it does
not depend on the sizes of the blocks (patterned sparsification). It goes through these steps:

1. **Affine subscripts** (``symbolic/affine.py``): indexing, ``subsref`` and ``vec2tensor`` take
   ranges and affine blocks of subscripts, in a normal form whose cost does not grow with the
   sizes.
2. **Block sparsity** (``codegen/core/blocks.py``): the structural nonzeros of each node, as a
   few disjoint affine blocks, found by rules on the blocks of its operands, never on its entries.
   A node with no rule falls back to its entries (counted by kind).
3. **Block instructions** (``codegen/core/block_instructions.py``): the computation of each node
   as loop nests over its blocks, then passes over the program that merge sums, remove dead fills
   and compute copied values in place. (Entry-by-entry functions of overlapping slices of one
   tensor are already one function of their union, for every backend: one of the rules of the e-graph of
   ``codegen/core/rewrites.py``, applied when the graph is built: option ``rewrite_rules``, by default all but
   ``as_products``.) Nodes
   with no rule (factorizations aside) become scalar instructions, as on ``c``, with a
   :class:`~pytenscalc.codegen.core.block_instructions.ScalarNodesWarning`.
4. **C code** (``codegen/backends/c/c_blocks.py``): each loop nest is a C loop nest; the state,
   the exported functions and the solver loop are those of ``c``.
5. **Factorizations on stages** (``codegen/core/stage_ldl.py``, ``codegen/core/stage_lu.py``,
   ``codegen/core/orderings.py``): when the Newton matrix repeats its blocks stage by stage, as in
   MPC and MHE problems, its LDL (and the equilibrium solver's LU, after a row permutation that
   puts a nonzero on every diagonal entry) is ordered and computed on the stages, with loops over
   them. Other factorizations are written as the scalar instructions of ``c``, with equal entries
   shared (``codegen/core/equal_entries.py``).

``tests/codegen/test_blocks.py`` and ``tests/codegen/test_block_instructions.py`` check that the
number of blocks and of loop nests stays the same at ten times the sizes.

Design rules
------------

- **No global state.** An expression is an immutable node that holds its operands; there is no
  module-level table of expressions. Identical
  subexpressions are recognized by a deterministic structural hash (blake2b, independent of
  ``PYTHONHASHSEED``, so generated code is reproducible), with ``Expression.key`` and
  ``Expression.same_as``. Tables built during code generation belong to their ``Computation`` object,
  and the caches of derivatives and substitutions live on the nodes.
- **Operators.** Expressions are built with Python's operators where one exists (``+ - * / **``,
  ``@``, ``.T``, ``[]``, and ``== >= <=`` for constraints), not with function calls.
- **numpy conventions.** Indices and axes are 0-based, ``reshape`` is row-major, shapes are tuples,
  and names follow numpy where numpy has the concept (``sum``, ``maximum``, ``concatenate``);
  TensCalc's names stay for its own concepts (``tprod``, ``vec2tensor``, ``ldl``).
- **Componentwise functions by name.** A componentwise function is registered with its numpy
  function, its C template and its derivative
  (:func:`~pytenscalc.symbolic.componentwise.register`), so nodes stay hashable and every backend
  can translate them.

Adding an operation
-------------------

An operation is a function that returns an ``Expression``. When it can be written with existing
operations (as ``norm1`` or ``trace``), the function is all it needs, besides its tests. A new kind
of node (a new value of ``Expression.kind``) is first added to ``NODE_KINDS`` in
``symbolic/node.py``, the list of every kind with what it computes (a node of another kind is an
error). It also needs a case in each place that handles kinds:

- the numpy value in :func:`~pytenscalc.symbolic.evaluate.evaluate` (``symbolic/evaluate.py``);
- its derivative in ``symbolic/gradient.py``, when it is differentiable;
- its rule on affine blocks in ``codegen/core/blocks.py`` (without one, its pattern falls back to
  the scalar rules, at a cost that grows with the sizes; ``tests/codegen/test_blocks.py`` compares
  the two), and its loop nests in ``codegen/core/block_instructions.py`` (without them, the node is
  computed by scalar instructions; ``tests/codegen/test_block_instructions.py`` compares their
  values with ``scalarize``'s);
- its sparsity pattern and scalar instructions in ``codegen/core/scalarization.py`` (and, for a new
  type of scalar instruction, its value in ``codegen/core/interpreter.py`` and its C statement in
  ``codegen/backends/c/c_backend.py``);
- its statement in each value format of ``codegen/backends/python/formats.py``, and in the JAX
  format, ``codegen/backends/jax/formats.py`` (a componentwise function needs its JAX version,
  the argument ``jax_function`` of ``register``).

When a form of the operation is always simpler than another (an operand of zeros, a transpose of a
transpose), add a rule to ``EXPRESSION_RULES`` in ``symbolic/simplify.py`` and create the node with
its function ``simplified``; the rule then runs on every expression. A form that is better only
sometimes belongs to the rules of the e-graph, in ``codegen/core/rewrites.py``, which compare the
alternatives before the code is generated. The module :mod:`pytenscalc.symbolic.simplify` compares
the two sets of rules.

Every new operation needs these tests:

- **values** against numpy, through :func:`~pytenscalc.symbolic.evaluate.evaluate`, in
  ``tests/symbolic/``;
- **gradient** against finite differences, when differentiable: ``check_gradient`` from
  ``tests/helpers.py`` compares the symbolic gradient and Hessian with central differences;
- **backends**: an expression using it in the list ``EXPRESSIONS`` of
  ``tests/codegen/test_codegen_python.py``. Those expressions are compared with ``evaluate`` in
  every value format of the Python backend, and the tests of scalarization
  (``tests/codegen/test_scalarize.py``), of the C backend (``tests/codegen/test_codegen_c.py``) and
  of the JAX backend (``tests/codegen/test_codegen_jax.py``, run only where JAX is installed) run
  them too;
- **every backend, by kind**: an example of the new kind in ``EXAMPLES`` of
  ``tests/codegen/test_kinds.py``, which must hold one example of each kind of ``NODE_KINDS``; it
  is compared with ``evaluate`` on every backend (Python formats, ``c``, ``c-blocks``, JAX), and a
  backend that does not support the kind is listed there with the error it raises.

A gradient test, written as in ``tests/symbolic/test_gradient.py``:

.. code-block:: text

   from helpers import check_gradient, random_values

   import pytenscalc as tc

   x = tc.variable("x", 3)
   values = random_values([x], seed=0, positive=True)
   check_gradient(tc.log(x) * x, x, values)

Adding a backend
----------------

A backend reads the declarations of a ``Computation`` and writes code with the same interface as the
existing ones: a class whose instances have a ``set_<name>`` method per set, a ``get_<name>``
method per get (returning numpy arrays of the expressions' shapes) and a ``copy_<name>`` method per
copy, and recompute only the groups that a set or copy invalidated. It goes in its own folder,
``codegen/backends/<language>/``, and uses the core: ``Computation.graph()`` for the vectorized nodes
and their dependency groups, or ``scalarize`` and ``scalar_groups`` for scalar instructions.
Its tests compare its values with ``evaluate`` on the expressions of
``tests/codegen/test_codegen_python.py``, as ``tests/codegen/test_codegen_c.py`` does.

A new storage for the Python backend is a value format instead: a subclass of
:class:`~pytenscalc.codegen.backends.python.formats.ValueFormat` that writes the statement of each
operation, the initial value of a variable, how a value given to ``set_*`` is stored, and how a
stored value is returned by ``get_*``. Adding it to ``VALUE_FORMATS`` (in ``formats.py``) makes its
name a value of the solvers' ``backend`` argument, and the solver and backend tests run on it.

For the solvers, a backend also needs a branch in ``write_code`` and ``load_code``
(``solvers/optimize_solver.py``), and its name in ``BACKENDS``.

Tests, formatting and documentation
-----------------------------------

The project uses `uv <https://docs.astral.sh/uv/>`_. Install the development tools (``uv sync``
installs the dependency group ``dev``, with pytest and ruff, by default) and run the tests from the
repository's root:

.. code-block:: sh

   uv sync
   uv run python -m pytest

Run pytest through ``python -m``: ``uv run pytest`` can find a pytest of another environment on the
``PATH`` and test that environment's copy of the package. The tests point the cache of generated
solvers to a temporary folder (``tests/conftest.py``); the tests of the C backend are skipped
without a C compiler (``cc``).

The code is formatted with ``ruff format``, at a line length of 100 (``[tool.ruff]`` in
``pyproject.toml``), and checked with ``ruff check``.

The documentation is built with Sphinx from ``docs/``:

.. code-block:: sh

   uv run --group docs sphinx-build -W docs docs/_build/html

The API reference (``docs/api/``) is generated from the docstrings, which use Google style with
the types in the ``Args`` sections. The ``.. code-block:: python`` examples of every page run in
``tests/test_docs.py``: the blocks of a page run in order, in one namespace (a block with ``:class: fresh`` in a namespace of its own), in a temporary folder.
A block that should be shown but not run (one that needs a long run or a file the reader has)
takes the option ``:class: no-test``.

TensCalc's LaTeX notes (``doc/*.tex``) are out of date; use its code and its
Sphinx user guide as the reference.
