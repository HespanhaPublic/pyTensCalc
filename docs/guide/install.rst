Installation
============

pyTensCalc needs Python 3.12 or later. It is not on PyPI yet: it is installed from its repository,
`<https://github.com/hespanha/pyTensCalc>`_. Its dependencies are numpy, SciPy, ``qdldl`` (the
QDLDL sparse LDL factorization, for the ``"python-sparse"`` and ``"python-scipy"`` backends) and
``pedigrees``, a small package of the same repository (in ``packages/pedigrees``) that keeps the
cache of generated solvers. Unlike TensCalc, which needs the MATLAB toolboxes FunParTools and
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

   git clone https://github.com/hespanha/pyTensCalc.git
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

In a virtual environment of your choice, install ``pedigrees`` first, since pip cannot find it on
PyPI, then pyTensCalc:

.. code-block:: sh

   git clone https://github.com/hespanha/pyTensCalc.git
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
   J = tc.norm2(A @ x - b)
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
   solver.set(A=rng.random((5, 3)), b=rng.random(5), x=np.full(3, 0.1))  # x: initial value
   result = solver.solve()
   print(result.status == tc.Status.SUCCESS)  # True
   print(solver.get_outputs()["x"])  # [1.37e-04 3.76e-01 5.75e-01], approximately

The solver prints a summary of each solve (its options, the number of iterations, the status and
the cost); the options of :class:`~pytenscalc.solvers.options.OptimizeOptions` control how much it
prints. If ``cc`` is missing, the call to :func:`~pytenscalc.solvers.optimize.optimize` fails with
an error from the compilation; the Python backends still work.

The debugging skill for coding agents
-------------------------------------

pyTensCalc installs a guide for finding why a solver fails, and a skill that applies it, for Claude
Code and the coding agents that read the Agent Skills format (Codex, GitHub Copilot, Cursor, Gemini
CLI, ...). To install the skill in the project where you use pyTensCalc (in ``.claude/skills/`` and
``.agents/skills/``; the option ``--user`` installs it for every project, in the home folder):

.. code-block:: sh

   python -m pytenscalc.debugging install-skill

Run it again after upgrading pytenscalc. :doc:`debugging` explains how to use it.

The cache of generated solvers
------------------------------

Generating a solver, and compiling it for the C backend, can take from a fraction of a second to
tens of seconds. So the solver generators (:func:`~pytenscalc.solvers.optimize.optimize`,
:func:`~pytenscalc.solvers.equilibrium.equilibrium` and :func:`~pytenscalc.solvers.minmax.minmax`)
save each solver they generate in a cache, and a later call for the same problem loads it instead
of generating it again. An entry is reused only when everything that affects the code is the same:
the problem (compared by the structure of its expressions, not by the names of the Python
variables), the options, the backend, the class name, the compiler and the versions of Python,
pyTensCalc, numpy and SciPy. During development, any change to pyTensCalc's source also makes new
entries.

The cache is a folder, chosen in this order:

1. the argument ``cache`` of the solver generator, when it is a path (as ``"solver-cache"`` in the
   example above, relative to the current folder);
2. the environment variable ``PYTENSCALC_CACHE``;
3. the folder ``.pytenscalc-cache`` next to the virtual environment that runs Python: for a
   project's ``.venv``, in the project's folder. Add it to ``.gitignore`` if git should ignore it.

Outside a virtual environment, one of the first two must be given, or the generator raises a
``RuntimeError``. The argument ``cache=False`` turns the cache off.

Each entry is a folder with the generated code (and, for the C backend, the compiled library) and a
readable ``pedigree.json`` with the parameters of its key. A second call with the same problem
returns at once, and the class records the entry it came from:

.. code-block:: python

   Solver = tc.optimize(
       objective=J,
       variables=[x],
       constraints=[x >= 0],
       parameters=[A, b],
       outputs={"J": J, "x": x},
       backend="c",
       cache="solver-cache",
   )
   print(Solver.cache_entry)  # solver-cache/Optimizer-<hash>

Entries are never removed automatically. The functions
:func:`~pytenscalc.solvers.cache.cache_entries` and :func:`~pytenscalc.solvers.cache.clear_cache`
list and remove them; both take the same argument ``cache`` as the generators (by default, the
folder of items 2 and 3 above):

.. code-block:: python

   from pytenscalc.solvers.cache import cache_entries, clear_cache

   print([entry.name for entry in cache_entries("solver-cache")])  # ['Optimizer']
   print(clear_cache("solver-cache"))  # 1, the number of entries removed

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
  instruction per structural nonzero, so they get slow for large problems (about 10 and 20 seconds
  for the largest benchmark, a smoothing of 1000 measurements); ``"python-scipy"`` builds it in
  half a second.
* The dense ``"python"`` backend ignores sparsity, so it is very slow on large sparse problems.

Any help in fixing bugs is welcome, through the issues of the repository.
