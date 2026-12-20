Installation
============

pyTensCalc needs Python 3.12 or later. It is on PyPI, as ``pytenscalc``; its repository,
`<https://github.com/HespanhaPublic/pyTensCalc>`_, has the changes made since the last release, the
examples and the tests. Its dependencies are numpy, SciPy, ``qdldl`` (the
QDLDL sparse LDL factorization of symmetric matrices, used to solve the linear systems, for the ``"python-sparse"`` and ``"python-scipy"`` backends) and
``pedigrees``, a small package of the same repository (in ``packages/pedigrees``, also on PyPI)
that keeps the cache of generated solvers. Unlike TensCalc, which needs the MATLAB toolboxes FunParTools and
CmexTools, pyTensCalc needs no other toolbox. The backend ``"jax"`` needs JAX, installed with the
extra ``jax`` (``uv add "<path to pyTensCalc>[jax]"``, or ``pip install "<path>[jax]"``; for
GPUs, install JAX's CUDA version as JAX's documentation explains). JAX has no recent version for
macOS on Intel processors, so the extra installs nothing there.

With uv
-------

The repository is a `uv <https://docs.astral.sh/uv/>`_ project, and ``pedigrees`` is a member of
its uv workspace, so uv installs both. To work in the repository itself (run its examples and
tests):

.. code-block:: sh

   git clone https://github.com/HespanhaPublic/pyTensCalc.git
   cd pyTensCalc
   uv sync
   uv run python -m pytest

The command ``uv sync`` creates the virtual environment ``.venv`` in the repository, with
pyTensCalc installed in editable mode and the development tools (pytest, ruff). Scripts then run
with ``uv run python <script>``; for example, ``uv run python examples/sls.py``.

To use pyTensCalc from another uv project, add it from the clone; uv finds ``pedigrees`` in the
clone's workspace (add the option ``--editable`` to follow changes to the clone):

.. code-block:: sh

   uv add <path to pyTensCalc>

With pip
--------

In a virtual environment of your choice, install the last release from PyPI, which brings
``pedigrees`` with it (``"pytenscalc[jax]"`` adds JAX):

.. code-block:: sh

   pip install pytenscalc

or the repository's latest version, with its own ``pedigrees``:

.. code-block:: sh

   git clone https://github.com/HespanhaPublic/pyTensCalc.git
   pip install ./pyTensCalc/packages/pedigrees ./pyTensCalc

Add the option ``-e`` before each path for an editable install.

A C compiler for the C backend
------------------------------

The backends ``"python"``, ``"python-sparse"`` and ``"python-scipy"`` need nothing besides the
Python packages. The backend ``"c"`` compiles the code it generates with the command ``cc`` (or
the one given by the argument ``compiler`` of the solver generators, or by the environment variable
``CC``), which must be on the ``PATH``: on macOS it comes with the Xcode command line tools
(``xcode-select --install``); on Linux it is usually GCC or Clang, from the distribution's packages
(for example, ``build-essential`` on Debian and Ubuntu). Windows has no ``cc``: set ``CC`` to
``cl`` (MSVC, run from a Developer Command Prompt, which puts it on the ``PATH``) or to ``gcc``
(MinGW-w64). The generated code is plain C99 and needs
only the C standard library and ``libm``.

The example below checks the installation: it generates a solver for a small constrained least
squares problem with the C backend, compiles it (about a second) and solves it once.

.. code-block:: python

   import numpy as np
   import pytenscalc as tc

   A = tc.variable("A", 5, 3)
   b = tc.variable("b", 5)
   x = tc.variable("x", 3)
   J = tc.norm2(A @ x - b)  # the squared Euclidean norm ||Ax - b||^2
   Solver = tc.optimize(
       objective=J,
       variables=[x],
       constraints=[x >= 0],
       parameters=[A, b],
       outputs={"J": J, "x": x},
       backend="c",
       cache="solver-cache",
   )
   solver = Solver()
   rng = np.random.default_rng(0)
   # x starts strictly inside the inequality x > 0, which the solver requires
   solver.set(A=rng.random((5, 3)), b=rng.random(5), x=np.full(3, 0.1))
   result = solver.solve()
   print(result.status == tc.Status.SUCCESS)  # True
   print(solver.get_outputs()["x"])  # [1.37e-04 3.76e-01 5.75e-01], approximately

The solver prints a summary of each solve (its options, the number of iterations, the status and
the cost); the options of :class:`~pytenscalc.solvers.options.OptimizeOptions` control how much it
prints. If ``cc`` is missing, the call to :func:`~pytenscalc.solvers.optimize.optimize` fails with
an error from the compilation; the Python backends still work.

The cache of generated solvers
------------------------------

The solver generators save each solver they generate in a cache, a folder, and a later call for the
same problem loads it instead of generating it again. The folder is the argument ``cache`` of the
generator (as ``"solver-cache"`` in the example above), else the environment variable
``PYTENSCALC_CACHE``, else ``.pytenscalc-cache`` next to the virtual environment that runs Python;
outside a virtual environment, one of the first two must be given, or the generator raises a
``RuntimeError``. :doc:`optimization` describes the cache in full.

Optional: the debugging skill for coding agents
-----------------------------------------------

pyTensCalc installs a guide for finding why a solver fails, and a skill for AI coding agents that
applies it; :doc:`debugging` explains how to install and use them.

Known issues
------------

* pyTensCalc has been developed on macOS. The C backend is checked on Linux (GCC, Clang), macOS
  (Apple Clang, Intel and Apple Silicon) and Windows (MSVC's ``cl`` and MinGW's ``gcc``), by
  building and running small solvers of each kind; the full test suite runs on macOS. The Python
  backends do not depend on the operating system.
* The C backend passes GCC's and Clang's flags to any compiler except ``cl`` and ``clang-cl``,
  which get MSVC's; another compiler, chosen with the argument ``compiler`` or the environment
  variable ``CC``, must accept GCC's flags. The lower-level function
  :func:`~pytenscalc.codegen.backends.c.c_backend.compile_c` also takes the flags as arguments.
* On Windows, a loaded library cannot be deleted: :func:`~pytenscalc.solvers.cache.clear_cache`
  keeps, with a warning, the entries whose solvers are loaded in a running Python process.
* The builds of ``"python-sparse"`` and ``"c"`` scalarize the computation, writing one
  instruction per structural nonzero, so they get slow for large problems (about 6 and 17 seconds
  for the largest benchmark, a smoothing of 1000 measurements); ``"python-scipy"`` builds it in
  half a second.
* The dense ``"python"`` backend ignores sparsity, so it is very slow on large sparse problems.

Any help in fixing bugs is welcome, through the issues of the repository.
