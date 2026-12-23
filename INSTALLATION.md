# Installation

Part 1 is all you need to use pytenscalc. Part 2 adds what the timing comparisons in `benchmarks/`
need (other optimization tools, and TensCalc on MATLAB); most users can skip it.

## 1. pytenscalc

The user guide's installation page ([docs/guide/install.rst](docs/guide/install.rst)) has more:
installing with pip, C compilers on Linux and Windows, and the cache of generated solvers.

### Requirements

- Python 3.12 or later.
- [uv](https://docs.astral.sh/uv/), which installs the Python dependencies (numpy, SciPy, QDLDL)
  from `uv.lock`.
- A C compiler on the `PATH` as `cc`, for the backends `c` and `c-blocks` (on macOS, Xcode's command
  line tools: `xcode-select --install`). The Python backends (`python`, `python-sparse`,
  `python-scipy`) need no compiler.

### Install

From the repository's root:

```sh
uv sync
uv run python -m pytest
```

`uv sync` creates the environment in `.venv` with pytenscalc and the development tools (pytest,
ruff). The tests take a few minutes; they compile C code for the C backends.

To use pytenscalc in another project, install it from this folder:

```sh
uv add --editable path/to/pyTensCalc
```

### Optional: the debugging skill for coding agents

The package holds a guide for debugging a solver that fails, and a skill that applies it, for Claude
Code and the coding agents that read the Agent Skills format (Codex, GitHub Copilot, Cursor, Gemini
CLI, ...). To install the skill in the project where you use pytenscalc, in `.claude/skills/` and
`.agents/skills/` (`--user` installs it for every project, in the home folder):

```sh
uv run python -m pytenscalc.debugging install-skill
```

Run it again after upgrading pytenscalc. See the documentation's page "Debugging a solver that
fails".

### Optional: JAX (experimental)

The backend `jax` needs JAX, through the extra `pytenscalc[jax]` (`uv sync --extra jax`). JAX has no
release for macOS on Intel that runs with the project's Python and numpy; there, use an environment
of its own with Python 3.13 and JAX 0.4.38:

```sh
uv venv -p 3.13 path/to/jaxenv
VIRTUAL_ENV=path/to/jaxenv uv pip install "jax==0.4.38" -e . -e packages/pedigrees
```

### Optional: documentation

```sh
uv run --group docs sphinx-build -W docs docs/_build/html
```

## 2. The timing comparisons

The scripts in `benchmarks/` compare pytenscalc with TensCalc, CasADi, CVXPY, CVXPYgen and CVXPY's
disciplined nonlinear programming (DNLP); [benchmarks/README.md](benchmarks/README.md) says what
each one runs. Each tool below is needed only by its own scripts.

### Python tools

The dependency group `bench` holds CasADi, CVXPY, Clarabel, CVXPYgen and Uno, all installed from
wheels:

```sh
uv sync --group bench
```

`uv sync` keeps only the groups it is given, so add `--group bench` (and `--group ipopt`, below) to
every later `uv sync`, or use `uv sync --all-groups` once IPOPT is installed.

### CVXPYgen (`bench_cvxpygen.py`)

CVXPYgen generates C code and compiles it with CMake (installed with the group `bench`). Its solvers
need, besides the C compiler:

- QOCO and OSQP: nothing more.
- Clarabel: [Rust](https://rustup.rs) (`cargo` on the `PATH`) and the Eigen3 library, found by CMake
  (on macOS with MacPorts: `sudo port install eigen3`). Without them, the script reports Clarabel as
  not built and runs the other solvers.

### IPOPT (`bench_dnlp.py`)

CVXPY calls IPOPT through `cyipopt` (dependency group `ipopt`), which compiles against an installed
IPOPT library. Build IPOPT from source with sequential MUMPS (no MPI): MacPorts' `ipopt` comes only
with MPICH or OpenMPI, and with MPICH (MPICH 5.0) it crashes as its library loads. The steps below
install it in `~/opt/ipopt`; they need git, curl, `pkg-config` and a Fortran compiler. On macOS with
MacPorts, `sudo port install gcc15` provides `gfortran-mp-15`, and its Fortran runtime
(`libgfortran`, in `/opt/local/lib/libgcc`, from the port `libgcc15`), which IPOPT and MUMPS load at
run time; elsewhere, change the compiler's name and the runtime's folder in `LDFLAGS`.

```sh
PREFIX=$HOME/opt/ipopt
export FC=gfortran-mp-15 F77=gfortran-mp-15 CC=clang CXX=clang++
mkdir -p ~/opt/src && cd ~/opt/src

# MUMPS 5.9.2, sequential, with LAPACK from Accelerate on macOS
git clone --depth 1 -b releases/3.0.15 https://github.com/coin-or-tools/ThirdParty-Mumps.git
cd ThirdParty-Mumps
./get.Mumps
./configure --prefix=$PREFIX --without-metis
make -j4 && make install
cd ..

# IPOPT 3.14.20 with that MUMPS
git clone --depth 1 -b releases/3.14.20 https://github.com/coin-or/Ipopt.git
mkdir Ipopt/build && cd Ipopt/build
PKG_CONFIG_PATH=$PREFIX/lib/pkgconfig ../configure --prefix=$PREFIX \
    --disable-java --without-hsl --without-asl --without-spral \
    LDFLAGS="-Wl,-rpath,/opt/local/lib/libgcc"
make -j4 && make install
```

This builds the IPOPT library only: the `ipopt` program needs the AMPL interface, left out
(`--without-asl`). Without the `rpath` in `LDFLAGS`, `libipopt` cannot find `libgfortran` when
Python loads it. Then build `cyipopt` against this IPOPT, from the repository's root, and check it:

```sh
PKG_CONFIG_PATH=$HOME/opt/ipopt/lib/pkgconfig uv sync --group bench --group ipopt \
    --reinstall-package cyipopt --no-cache
uv run python -c "import cyipopt; print(cyipopt.__version__)"
```

`--reinstall-package cyipopt --no-cache` makes uv compile `cyipopt` again instead of reusing a copy
built against another IPOPT (such as MacPorts'); it is needed only the first time and after IPOPT
changes.

### TensCalc (`*.m`)

The MATLAB scripts (`bench_tenscalc.m` and the `*_tenscalc.m` scripts) need MATLAB with
[TensCalc](https://github.com/hespanha/tenscalc), FunParTools and CmexTools on its path, and a C
compiler set up for MATLAB's `mex`; benchmarks/README.md has the commands.
