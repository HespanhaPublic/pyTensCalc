# pyTensCalc

Write formulas on arrays in Python, and get fast code that evaluates them, or a fast solver made for
your problem.

pyTensCalc is for computations that run many times, with new data each time: fitting a model to
measurements, choosing the next move of a robot or a vehicle, finding the best decision under limits
or against an opponent, or evaluating a long formula and its derivatives. You write the formulas;
pyTensCalc works out the derivatives and generates the code, in C or in Python.

Documentation: [pytenscalc.readthedocs.io](https://pytenscalc.readthedocs.io) (user guide, API
reference, guide for TensCalc users), with a
[glossary](https://pytenscalc.readthedocs.io/en/latest/guide/glossary.html) of the terms of
optimization it uses.

## What it does

pyTensCalc turns an optimization problem written as formulas into a solver specialized to that
problem. The variables and parameters can be arrays of any dimension (tensors); the cost and the
constraints are written with numpy-like operators. pyTensCalc then:

- computes the first and second derivatives (the gradient and the Hessian) from the formulas, and
  finds which of their entries are always zero, to skip them;
- generates a solver for that problem alone, in C or in Python (numpy, SciPy). The solver improves a
  starting point step by step, always strictly inside the inequality constraints (a primal-dual
  interior-point method); in C, the linear equations of each step are solved by code written for
  their pattern of zeros;
- compiles it (for C) and caches it, so the same problem is never generated twice.

The generated solver is then called many times with new parameter values, which is what repeated
optimizations need, such as model predictive control (MPC: choosing the next control of a system by
optimizing its predicted behavior, again at every time step) and moving-horizon estimation
(estimating the state of a system from its last measurements). On the minimizations of the
benchmarks, the C solver takes from 0.04 ms per solve (200 variables, no constraints) to 41 ms (MPC
of a quadcopter over 500 time steps); a second kind of C code, `"c-blocks"` (see
[Backends](#backends)), takes 19 ms on the latter.

Three kinds of problems are supported:

- **minimization** with equality and inequality constraints (`optimize`);
- **Nash equilibria** (`equilibrium`): games between two players, each with a cost of its own, where
  neither can do better by changing only its own choice;
- **min-max problems** (`minmax`): minimize a cost against an opponent that maximizes it, such as a
  worst-case disturbance; the cost need not be bowl-shaped in either player's variables
  (nonconvex-nonconcave problems).

The constraints of all three can also require a matrix to be positive definite (semidefinite
constraints). Without a solver, the class `Computation` turns any set of formulas into a class that
evaluates them, and computes again only what depends on the inputs that changed.

For example, take a least-squares problem: given a matrix `A` and a vector `b`, find the `x` that
makes `A @ x` as close as possible to `b`. Its cost `J` and the derivatives of `J` are written as:

```python
import pytenscalc as tc

A = tc.variable("A", 5, 3)
b = tc.variable("b", 5)
x = tc.variable("x", 3)
J = tc.sum_squares(A @ x - b)
# A solver finds these derivatives by itself; you can also use them on their own
g = tc.gradient(J, x)  # shape (3,)
H = tc.hessian(J, x)  # shape (3, 3)
```

The code below generates a solver that finds the best `x` with every entry between 0 and 0.05, and
runs it on one `A` and `b`, which can change at each solve:

```python
import numpy as np

Solver = tc.optimize(
    objective=J,
    variables=[x],
    constraints=[x >= 0, x <= 0.05],
    parameters=[A, b],
    outputs={"J": J, "x": x},
    backend="c",  # or "python" (dense numpy) or "python-sparse"
)
solver = Solver()
solver.set(A=np.random.rand(5, 3), b=np.random.rand(5), x=np.full(3, 0.01))  # x: start, strictly inside 0 < x < 0.05
result = solver.solve()  # result.success on success
outputs = solver.get_outputs()  # {"J": ..., "x": ...}
```

The generated solver is saved in a cache, `.pytenscalc-cache` next to the virtual environment (the
project's folder for a `.venv` in it; add it to `.gitignore` if git should ignore it), or the folder
in the argument `cache=` or in the environment variable `PYTENSCALC_CACHE`; outside a virtual
environment, it is a folder of the user (`~/.cache/pytenscalc` on Linux). A later call with the same
problem, options, backend and class name loads it without generating or compiling it again;
`cache=False` turns this off. `tc.solvers.cache.cache_entries()` lists the entries and
`clear_cache()` removes them.

## Backends

Structural zeros are the entries known to be zero for any data; scalarized code writes one
instruction per remaining entry (structural nonzero).

| Backend           | What it generates                                                                                                                                                                                                                                            | Use it for                                                |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------- |
| `"c"`             | scalarized C: one instruction per structural nonzero, the sparse LDL and LU factorizations unrolled, runs of similar instructions written as loops, the solver loop in C too (a solve is one call); no library dependencies, compiled with the system's `cc` | repeated solves: the fastest solves, builds in seconds    |
| `"c-blocks"`      | C with one loop nest per block of each sparse tensor, so the code does not grow with the sizes (outside the factorizations)                                                                                                                                  | problems whose scalarized C would be too large to compile |
| `"python-sparse"` | numpy on the vectors of structural nonzeros, LDL by QDLDL                                                                                                                                                                                                    | sparse problems without a C compiler                      |
| `"python-scipy"`  | SciPy sparse matrices, whole-matrix operations, no scalarization                                                                                                                                                                                             | quick builds, and problems too large to scalarize         |
| `"python"`        | dense numpy                                                                                                                                                                                                                                                  | small dense problems, debugging                           |

## Installation

pyTensCalc needs Python 3.12 or later, and a C compiler (`cc`) for the C backends. The last release
is on PyPI:

```sh
pip install pytenscalc
```

To work in the repository (its latest changes, the examples and the tests), with
[uv](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/HespanhaPublic/pyTensCalc.git
cd pyTensCalc
uv sync
uv run python -m pytest
```

[INSTALLATION.md](INSTALLATION.md) has the details (the documentation, the debugging skill for
coding agents, and the tools that the timing comparisons need).

When a solver fails, `python -m pytenscalc.debugging --help` lists the experiments that find why,
and `python -m pytenscalc.debugging install-skill` installs a skill that runs them, for Claude Code,
Codex, GitHub Copilot, Cursor, Gemini CLI and other agents that read skills, following the guide
[src/pytenscalc/debugging/GUIDE.md](src/pytenscalc/debugging/GUIDE.md).

## Comparison with other tools

On the benchmark problems, the C solver solves 20 to 71 times faster than CasADi (a package for
writing formulas and their derivatives) with the general-purpose solver IPOPT, on all problems but
one, where it is 1.8 to 2.1 times faster. It is 5 to 56 times faster than CVXPY (a package for
writing convex problems) with the solver Clarabel, on the convex ones; CVXPYgen's generated QOCO
solver, the closest to it, is 1.5 to 3.8 times slower where it builds (it did not build in 15
minutes on two of the six); its builds take longer than CVXPY's and than CasADi's interpreted
solver's (details in [benchmarks/README.md](benchmarks/README.md)).

## Relation to TensCalc

pyTensCalc is a port of [TensCalc](https://github.com/hespanha/tenscalc), a MATLAB toolbox by the
same author ([user guide](https://tenscalc.readthedocs.io); algorithms in J. P. Hespanha,
_Mathematical Programming Computation_ 14:451-496, 2022). It keeps TensCalc's symbolic tensor
calculus, its sparsity analysis and scalarization, and its interior-point algorithms for
minimization (`ipmPD_CStimesLambda`), equilibria and min-max problems, and it needs no MATLAB.

What differs:

- **A Python API.** Expressions are built with operators (`+ - * / ** @ .T []`, and `== >= <=` for
  constraints); indexing and axes are 0-based, `reshape` is row-major, and names follow numpy where
  numpy has the concept (TensCalc's names are kept for its own, such as `tprod` and `ldl`).
- **New backends.** `python-sparse`, `python-scipy` and `c-blocks` have no counterpart in TensCalc,
  whose code generators write MATLAB code (`class2optimizeCS`) or scalarized C (`cmex2optimizeCS`).
- **The C solver.** The whole solver loop is generated in C and called through ctypes, with no MEX
  gateway; it solves 1.2 to 3.2 times faster than TensCalc's C solver on three benchmark problems,
  about as fast on the dense one, and builds 4.2 to 41 times faster.
- **A cache of solvers by default**, keyed by the problem's structure (package
  `packages/pedigrees`), instead of FunParTools' pedigrees, which TensCalc uses only on request.
- **Matrix inequalities.** `tc.optimize`, `tc.equilibrium` and `tc.minmax` accept `matrix_ge` and
  `matrix_le` (semidefinite constraints), through a log-det barrier in primal-dual form; TensCalc's
  solvers refuse them.
- **Fixes.** Errors found in TensCalc are fixed in pyTensCalc and listed in the guide for TensCalc
  users ([docs/tenscalc-users.rst](docs/tenscalc-users.rst)); for example, the C backend's LU
  perturbs tiny pivots, where TensCalc's equilibrium solver could stop on a singular Newton matrix.

The documentation has a guide for TensCalc users
([docs/tenscalc-users.rst](docs/tenscalc-users.rst)) and the differences from the published
algorithms ([docs/differences.rst](docs/differences.rst)).

## Future work

An experimental JAX backend (`backend="jax"`) exists, but its solve times are not yet competitive.

## Documentation

The full documentation is in Sphinx, with sources in [docs/](docs/). It has the user guide
([docs/guide/](docs/guide/)), a guide for TensCalc users, the guide of the package `pedigrees`
([docs/pedigrees/guide.rst](docs/pedigrees/guide.rst)) and the API reference
([docs/api/](docs/api/)). It is online at
[pytenscalc.readthedocs.io](https://pytenscalc.readthedocs.io); to build it locally, see the command
in [INSTALLATION.md](INSTALLATION.md), then open `docs/_build/html/index.html`.

## Repository

- `src/pytenscalc/`: the package: `symbolic/` (expressions, derivatives), `codegen/` (code
  generation, one folder per backend), `solvers/` (the interior-point solvers), `debugging/` (the
  guide, commands and agent skill for a solver that fails).
- `tests/`: the tests (pytest), including ports of TensCalc's examples and tests.
- `packages/pedigrees/`: a separate package (a uv workspace member) for the cache of generated
  solvers: outputs saved with their parameters, reused when the parameters repeat.
- `examples/`: examples, most of them ports of TensCalc's, as scripts
  (`uv run python examples/sls.py`); the low-level tutorials are in `examples/csparse/`.
- `docs/`: the documentation (Sphinx): the user guides and the API reference.
- `benchmarks/`: timings against TensCalc, CasADi and CVXPY
  ([benchmarks/README.md](benchmarks/README.md)).
