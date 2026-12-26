Numerical computations
======================

A *computation* is a set of expressions that are evaluated many times, for different values of
the variables they use. pyTensCalc organizes it as a graph: its roots are the input
variables, whose values the user sets, and its leaves are the output expressions, whose values the
user gets. From this graph, pyTensCalc generates a class, in Python or in C, with one method per
input and one per group of outputs. The class recomputes a value only when an input it depends on
has changed.

The :term:`interior-point <interior-point method>` solvers of the next chapter, :doc:`optimization`, are built on this machinery:
each solver is a generated computation, with the solver's iteration added on top. This chapter is
for computations other than those solvers (and for optimization methods other than interior-point
ones); a reader whose main goal is constrained optimization can skip it and go to
:doc:`optimization`. The lessons of :doc:`/examples/code-generator` teach the same steps on three
problems. :doc:`../tenscalc-users` lists how computations differ from TensCalc's.

Defining a computation
----------------------

The class :class:`pytenscalc.codegen.core.computation.Computation` (TensCalc's ``csparse``), imported
from :mod:`pytenscalc.codegen`, collects three kinds of declarations:

- a *set*, declared with :meth:`~pytenscalc.codegen.core.computation.Computation.declare_set`, names a
  variable whose value the user gives;
- a *get*, declared with :meth:`~pytenscalc.codegen.core.computation.Computation.declare_get`, names one
  or more expressions whose values the user reads, all at once;
- a *copy*, declared with :meth:`~pytenscalc.codegen.core.computation.Computation.declare_copy`, assigns
  the values of expressions to variables, for example to take one step of an iteration.

Each declaration becomes a method of the generated class, with the name given in the declaration.
As an example, take a least-squares problem: given :math:`A` and :math:`b`, find the :math:`x` that
minimizes :math:`J(x) = \|Ax - b\|^2`. The following computation evaluates the cost :math:`J`, its
:term:`gradient` :math:`g` and its :term:`Hessian` :math:`H` with respect to :math:`x` (see
:ref:`operations-derivatives`). It also replaces :math:`x` by :math:`x - H^{-1} g`, a
:term:`Newton step`: since :math:`J` is quadratic, this one step reaches the minimum from any
:math:`x`. The step is computed by factoring :math:`H` and solving a linear system
(:ref:`operations-linear-systems`), not by inverting :math:`H`:

.. code-block:: python

   import numpy as np

   import pytenscalc as tc
   from pytenscalc.codegen import Computation

   A = tc.variable("A", 3, 2)
   b = tc.variable("b", 3)
   x = tc.variable("x", 2)
   J = tc.sum_squares(A @ x - b)
   g = tc.gradient(J, x)
   H = tc.hessian(J, x)

   code = Computation()
   code.declare_set(A)  # method set_A
   code.declare_set(b, "set_b")
   code.declare_set(x, "set_x")
   code.declare_get(J, "get_J")  # returns one value
   code.declare_get([g, H], "get_gH")  # returns a tuple (g, H)
   code.declare_copy(x, x - tc.solve(tc.ldl(H), g), "newton_step")

The name of a set's method is optional, and defaults to ``set_<variable name>``; the names of gets
and copies are required. Names must be valid Python identifiers, and each can be declared only
once. The method of a get with one expression returns its value; with a list of expressions, it
returns a tuple of their values, in the same order.

A copy takes a variable, or a list of variables, and as many expressions of the same shapes. All
the expressions are evaluated before any variable changes, so a copy such as
``code.declare_copy([x, y], [y, x], "swap")`` swaps two values. A variable a copy assigns need not
be declared as a set: it can hold a state the user never sets, such as a sum updated by one copy and
reset by another. Every variable the gets and copies use must be set or assigned by a copy;
otherwise code generation raises a :class:`ValueError`.

.. _computation-dependency-groups:

Dependency groups and lazy recomputation
----------------------------------------

Often only some of the inputs change between two evaluations, and the values that do not depend on
them need not be computed again. To know which, pyTensCalc builds the *tensor graph* of the
computation, with :meth:`~pytenscalc.codegen.core.computation.Computation.graph`: each of its nodes is
one operation on whole tensors, and an operation that appears twice in the formulas is one node,
computed once. Nodes that depend on the same inputs and are needed by the same gets and copies form a
*dependency group*, which the generated code computes as a whole.

Each group has a flag that says whether its values are up to date:

- a set stores the new value and marks as invalid the groups that depend on that variable;
- a get computes the invalid groups it needs, in order, and returns the values;
- a copy computes the groups its expressions need, assigns the values, then marks as invalid the
  groups that depend on the variables it assigned.

So a value is computed only when a get or a copy asks for it, and recomputed only after one of
the inputs it depends on has changed. The computation above has eight groups, numbered from 0:

.. list-table:: Dependency groups of the least-squares computation
   :header-rows: 1
   :widths: 1 4 2 4

   * - Group
     - What it computes
     - Inputs
     - Needed by
   * - 0
     - :math:`Ax`
     - ``A``, ``x``
     - ``get_J``, ``get_gH``, ``newton_step``
   * - 1
     - :math:`Ax - b`
     - ``A``, ``b``, ``x``
     - ``get_J``, ``get_gH``, ``newton_step``
   * - 2
     - the cost :math:`J`
     - ``A``, ``b``, ``x``
     - ``get_J``
   * - 3
     - the constant 2 of the derivatives
     - none
     - ``get_gH``, ``newton_step``
   * - 4
     - the gradient :math:`g = 2A^\top(Ax - b)`
     - ``A``, ``b``, ``x``
     - ``get_gH``, ``newton_step``
   * - 5
     - the Hessian :math:`H = 2A^\top A`
     - ``A``
     - ``get_gH``, ``newton_step``
   * - 6
     - the factorization of :math:`H`
     - ``A``
     - ``newton_step``
   * - 7
     - the new :math:`x`
     - ``A``, ``b``, ``x``
     - ``newton_step``

The graph gives the groups that each method needs, and the inputs of each group:

.. code-block:: python

   graph = code.graph()
   for group in graph.output_groups["get_gH"]:
       print(group, sorted(graph.group_inputs[group]))
   # 0 ['A', 'x']
   # 1 ['A', 'b', 'x']
   # 3 []
   # 4 ['A', 'b', 'x']
   # 5 ['A']

The :term:`Hessian`, in group 5, depends only on ``A``. After a call to ``set_x`` or ``newton_step``, the next
``get_gH`` recomputes the :term:`gradient` but not the Hessian, and the next ``newton_step`` reuses the
:term:`factorization` of :math:`H`, which also depends only on ``A``.

Generating Python code
----------------------

The function :func:`~pytenscalc.codegen.backends.python.python_backend.compile_python` (TensCalc's
``class2compute``) generates the source of a Python class for a computation, runs it, and returns
the class. Each instance holds its own values, so several instances of the class can be used side
by side:

.. code-block:: python

   from pytenscalc.codegen import compile_python

   LeastSquares = compile_python(code, "LeastSquares")
   problem = LeastSquares()
   problem.set_A([[1, 0], [0, 1], [1, 1]])
   problem.set_b([1, 2, 4])
   problem.set_x([0, 0])

   print(problem.get_J())
   # 21.0
   gradient, hessian = problem.get_gH()
   print(gradient)
   # [-10. -12.]
   print(hessian)
   # [[4. 2.]
   #  [2. 4.]]

   problem.newton_step()  # J is quadratic, so x is now the least-squares solution
   print(problem.get_J().round(6))
   # 0.333333
   gradient, hessian = problem.get_gH()
   print(np.abs(gradient) < 1e-12)
   # [ True  True]

The methods behave as follows:

- a set method takes anything :func:`numpy.asarray` turns into an array of the variable's shape
  (a list, a numpy array; a scalar for a variable with no dimensions), and raises a
  :class:`ValueError` for another shape; it stores a copy of the value;
- a get method returns new numpy arrays (a scalar expression gives an array with no dimensions),
  which the caller can modify without changing the state of the object;
- a copy method takes no argument and returns nothing;
- a variable that was never set or assigned by a copy has the value NaN, so a get that uses it
  returns NaN.

The class stores values as dense numpy arrays by default. The argument ``value_format`` chooses
another format among the classes of :mod:`pytenscalc.codegen.backends.python.formats`, all listed
by name in :data:`~pytenscalc.codegen.backends.python.formats.VALUE_FORMATS`: ``"python"`` (dense
arrays, the default), ``"python-sparse"`` (the nonzeros of each value, in a :term:`sparsity pattern` fixed
at code generation) and ``"python-scipy"`` (SciPy sparse matrices). The methods are the same, and
gets always return dense arrays:

.. code-block:: python

   from pytenscalc.codegen.backends.python import VALUE_FORMATS

   SparseLeastSquares = compile_python(
       code, "SparseLeastSquares", value_format=VALUE_FORMATS["python-sparse"]
   )
   sparse_problem = SparseLeastSquares()
   sparse_problem.set_A([[1, 0], [0, 1], [1, 1]])
   sparse_problem.set_b([1, 2, 4])
   sparse_problem.set_x([0, 0])
   print(sparse_problem.get_J())
   # 21.0

Where the code goes
~~~~~~~~~~~~~~~~~~~

With no ``path`` argument, the function
:func:`~pytenscalc.codegen.backends.python.python_backend.compile_python` keeps the source in
memory. With ``path``, it also saves the source to that file, which imports only
numpy and the runtime module :mod:`pytenscalc.codegen.backends.python.runtime`. The sparse formats
keep their index arrays out of the source, in a pickle file next to it, with the suffix ``.pkl``.
Three other functions cover the other cases:

- :func:`~pytenscalc.codegen.backends.python.python_backend.generate_python` returns the source as
  a string, to read it;
- :func:`~pytenscalc.codegen.backends.python.python_backend.write_python` saves the source without
  loading it;
- :func:`~pytenscalc.codegen.backends.python.python_backend.load_python` loads a saved class, with
  no need to build the expressions again.

.. code-block:: python

   from pytenscalc.codegen.backends.python import load_python, write_python

   write_python(code, "LeastSquares", "least_squares.py")
   SavedLeastSquares = load_python("least_squares.py", "LeastSquares")

The generated source is plain Python, one method per declaration and one method ``_group<g>`` per
dependency group, which makes it a good place to see what a computation does. For example, the
method of ``set_x`` marks as invalid the groups 0, 1, 2, 4 and 7, but not 3, 5 and 6
(the constant, the :term:`Hessian` and its :term:`factorization`), which do not depend on ``x``:

.. code-block:: python

   from pytenscalc.codegen import generate_python

   source = generate_python(code, "LeastSquares")
   method = source[source.index("def set_x") : source.index("def get_J")]
   for line in method.splitlines():
       if "_valid" in line:
           print(line.strip())
   # self._valid[0] = False
   # self._valid[1] = False
   # self._valid[2] = False
   # self._valid[4] = False
   # self._valid[7] = False

Generating C code
-----------------

The function :func:`~pytenscalc.codegen.backends.c.c_backend.compile_c` (TensCalc's
``cmex2compute``) generates C code for the same computation, compiles it into a shared library
with the system's C compiler (``cc`` by default), and returns a Python class with the same
methods as the Python :term:`backend`'s, which calls the library through :mod:`ctypes`. The C code
computes one scalar instruction per structural nonzero, so it exploits sparsity, and it is usually
the fastest backend once compiled. With ``blocks=True``, it writes loop nests over blocks of
entries instead, the code of the solvers' ``"c-blocks"`` backend. Compiling takes time, from about a second for a small computation
to minutes for a large one.

.. code-block:: python

   from pytenscalc.codegen import compile_c

   LeastSquaresC = compile_c(code, "LeastSquaresC", "generated")
   problem_c = LeastSquaresC()
   problem_c.set_A([[1, 0], [0, 1], [1, 1]])
   problem_c.set_b([1, 2, 4])
   problem_c.set_x([0, 0])
   print(problem_c.get_J())
   # 21.0
   problem_c.newton_step()
   print(problem_c.get_J().round(6))
   # 0.333333

The third argument is the folder of the files, created if needed; with none, they go to a new
temporary folder. The class name is also the name of the files and the prefix of the C functions:

.. code-block:: python

   from pathlib import Path

   print(sorted(f.name for f in Path("generated").iterdir() if f.suffix in (".c", ".h", ".json")))
   # ['LeastSquaresC.c', 'LeastSquaresC.h', 'LeastSquaresC.json']

The folder holds the C source and header, the library (``LeastSquaresC-<hash>.so``, or
``.dylib`` on macOS, ``.dll`` on Windows, with a hash of its code, so that a different computation
built into the same folder gets a library of its own) and a JSON file that names the library and
describes its functions. The C code
uses only C99 and ``libm``, with no MATLAB headers. It keeps no global state: every function takes
a pointer to a struct that holds the values of one instance, so instances are independent, as in
Python. The header describes the functions, for using the library from C directly
(:ref:`optimization-from-c` shows a whole program, for a solver).

Other functions split this work:

- :func:`~pytenscalc.codegen.backends.c.c_backend.generate_c` returns the source and header, in a
  :class:`~pytenscalc.codegen.backends.c.c_backend.CCode` object, without writing them;
- :func:`~pytenscalc.codegen.backends.c.c_backend.build_c` writes the files and compiles them,
  without loading the library;
- :func:`~pytenscalc.codegen.backends.c.c_backend.load_c` loads a library that
  :func:`~pytenscalc.codegen.backends.c.c_backend.build_c` wrote, with no need to build the
  expressions again.

.. code-block:: python

   from pytenscalc.codegen.backends.c import load_c

   SavedLeastSquaresC = load_c("generated", "LeastSquaresC")
   print(SavedLeastSquaresC.build["compiler"], SavedLeastSquaresC.build["flags"])
   # cc ['-O1']

The class attribute ``build`` records how the library was built: the compiler, its flags, and the
size of the code. The arguments ``compiler``, ``flags`` and ``extra_flags`` of
:func:`~pytenscalc.codegen.backends.c.c_backend.compile_c` change the first two; by default,
computations with more than 3 million operands compile with ``-O0`` rather than ``-O1``, since
``-O1`` is slow to compile them.

A get of the C backend cannot return a :term:`factorization` (such as ``tc.ldl(H)`` itself), only values
computed from it, such as solutions of linear systems; the Python backend returns a
:class:`~pytenscalc.symbolic.evaluate.Factorization` object.

The rest of this section is for experts, and can be skipped on a first read. The options of the
generated code (the size of its functions, its loops, the ordering of the LDL
factorizations, that is, the order in which they eliminate the unknowns, the reuse of memory) are the fields of
:class:`~pytenscalc.codegen.backends.c.c_backend.COptions`, which
:func:`~pytenscalc.codegen.backends.c.c_backend.compile_c` takes whole (``options=``) or field by
field as keywords: ``compile_c(code, "LeastSquaresC", min_instructions_for_loop=0)`` writes no
loops. The solvers build theirs from their ``c_*`` options
(:meth:`~pytenscalc.solvers.options.OptimizeOptions.c_options`).

The class attribute ``code_statistics`` says what the code generation did: the graph, the
instructions by type and the :term:`sparsity patterns <sparsity pattern>` (or the block program, with ``blocks=True``), the
memory of the state, the sizes of the files and the times to generate and compile
(:mod:`pytenscalc.codegen.core.statistics`), and what the rewrite rules did. These rules
(option ``rewrite_rules`` of the solvers) look for cheaper ways to compute the same values: they are
applied in rounds, each adding equivalent forms of the expressions to an :term:`e-graph`, from which
the cheapest is chosen. The statistics say why the rounds stopped (no new form was found, the e-graph
grew too large, or the limit of rounds was reached), which round found the chosen forms and how many
operations they save. The classes of
:func:`~pytenscalc.codegen.backends.python.python_backend.compile_python` have it too, with the
graph only.
