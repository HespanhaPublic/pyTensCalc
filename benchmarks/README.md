# Benchmarks

Timings of pytenscalc against TensCalc, on the same problems and data.

## Problems

All come from TensCalc's examples:

- `sls_box_400_32`: least squares with box constraints, `A` 400 by 32 (`sls.m`). Dense.
- `l2_200`: smoothing of 200 measurements, without constraints (`l1l2estimationCS.m`, L2 part).
- `l1l2_200`, `l1l2_1000`: smoothing with L1 terms on the noise and the acceleration, written as
  inequality constraints (`l1l2estimationCS.m`, L1-L2 part). Sparse.
- `mpc_unicycle_200`: the first solve of the MPC of a unicycle pursuing a target, over a horizon of
  200 samples, from a cold start (`mpcmhe/mpc_unicycle.m`, ported in `examples/mpc_unicycle.py`).
  Its Newton matrix is block banded, the structure of MPC and MHE problems.
- The other MPC and MPC-MHE examples, each at its example's horizon and a larger one, the first
  solve from the example's starting point (`mpc_problems` in `bench_pytenscalc.py`; also in
  `compare_c_blocks.py`). Not in `bench_tenscalc.m` (their TensCalc references are the
  `*_tenscalc.m` scripts below), so TensCalc is not timed on them:
  - `mpc_dcmotor_30`, `mpc_dcmotor_150`: MPC of a DC motor, linear-quadratic
    (`mpcmhe/mpc_dcmotor.m`, `examples/mpc_dcmotor.py`).
  - `mpc_quadcopter_100`, `mpc_quadcopter_500`: MPC of a quadcopter, nonlinear
    (`mpcmhe/mpc_quadcopter.m`, `examples/mpc_quadcopter.py`).
  - `mpcmhe_dcmotor_60_40`, `mpcmhe_dcmotor_300_200`: MPC-MHE of the DC motor, horizons T forward
    and L backward, an equilibrium with latent states (`mpcmhe/mpcmhe_dcmotor.m`,
    `examples/mpcmhe_dcmotor.py`); the past is the example's first L steps.
  - `mpcmhe_unicycle_80_30`, `mpcmhe_unicycle_160_60`: MPC-MHE of a unicycle pursuing an evader, a
    nonlinear equilibrium factored with LDL (`mpcmhe/mpcmhe_unicycle.m`,
    `examples/mpcmhe_unicycle.py`); 2 times larger only, since it does not converge in 500 Newton
    steps at T = 400 and L = 150.

  The larger sizes run on `c` only.

## Main results

A retiming also updates the table "How fast is it?" of the user guide (`docs/guide/intro.rst`) and
the ratios in `docs/changes.rst`.

pytenscalc on December 14, 2026 (commit 73003a0, AC power, load average 3.5 to 9.4), on the six
backends, `jax` included; TensCalc on December 9, 2026, in another session, on the same machine
(MacBook Pro, Intel Core i7-8850H), not rerun. Solve: median of repeated solves, in ms (3 solves for
the slow ones). Build: code generation and, for C, compilation, in s; the `jax` backend also
compiles its solver loop at the first solve (0.7 to 7.9 s here).

| Backend          | Build (s) | Solve against TensCalc                                                                                                                                                                                                                                                | Use it for                                                            |
| ---------------- | --------: | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| `c`              |    1.2-54 | 1.5 to 3.1 times faster than TensCalc's C solver (`cmex2optimizeCS`), which builds 4.4 to 39 times slower                                                                                                                                                             | repeated solves (MPC, estimation): fastest solves, builds in seconds  |
| `c-blocks`       |   0.85-63 | 0.85 to 1.16 times `c`'s solve times, interleaved (in the CasADi comparison); 0.38 per Newton step on `mpc_quadcopter_500` (another local minimum, 74 steps against 81); fails on `mpcmhe_unicycle_160_60` with minimum degree (converges with the default stage LDL) | large problems, where `c`'s code grows too large                      |
| `python-sparse`  |  0.07-5.5 | 1.5 to 1.6 times slower than TensCalc's MATLAB code (`class2optimizeCS`) on two small problems, 1.2 and 1.8 times faster on `l1l2`                                                                                                                                    | sparse problems without a C compiler; the build scalarizes every node |
| `python-scipy`   | 0.03-0.27 | 1.4 to 2.9 times slower than TensCalc's MATLAB code; 1.3 to 68 times slower than `python-sparse` on the MPC problems                                                                                                                                                  | quick builds, and problems too large to scalarize (`slseq.m`'s)       |
| `python` (dense) | 0.02-0.08 | 1.3 times slower than TensCalc's MATLAB code on the dense problem, 75 times slower on `l1l2_200`                                                                                                                                                                      | small dense problems, debugging                                       |
| `jax` (dense)    |  0.28-1.0 | 2.2 times faster than TensCalc's MATLAB code on the dense problem, 37 times slower on `l1l2_200`; on the CPU, 14 times slower than `c`                                                                                                                                | GPUs and batches of problems (not timed here)                         |

| Problem          | Steps | TensCalc MATLAB | `python` | `python-sparse` | `python-scipy` | `jax` | TensCalc C |   `c` | `c-blocks` |
| ---------------- | ----: | --------------: | -------: | --------------: | -------------: | ----: | ---------: | ----: | ---------: |
| Solve (ms)       |       |                 |          |                 |                |       |            |       |            |
| `sls_box_400_32` |    16 |            13.3 |     17.5 |            20.5 |           34.9 |  6.06 |       0.62 |  0.42 |       0.65 |
| `l2_200`         |     1 |            0.63 |     2.44 |            1.01 |           1.81 |  3.19 |       0.05 | 0.016 |      0.015 |
| `l1l2_200`       |    28 |             101 |     7609 |            83.0 |            141 |  3780 |       2.33 |  1.18 |       1.75 |
| `l1l2_1000`      | 32-33 |             421 |        - |             237 |            610 |     - |       16.2 |  7.13 |       10.2 |
| Build (s)        |       |                 |          |                 |                |       |            |       |            |
| `sls_box_400_32` |       |            14.0 |     0.03 |            0.07 |           0.04 |  0.96 |        202 |  5.18 |       1.76 |
| `l2_200`         |       |             2.0 |     0.02 |            0.10 |           0.03 |  0.28 |        6.4 |  1.24 |       0.85 |
| `l1l2_200`       |       |             2.6 |     0.08 |            0.64 |           0.11 |  0.55 |       18.0 |  4.05 |       3.38 |
| `l1l2_1000`      |       |             2.5 |        - |            5.47 |           0.27 |     - |        103 |  23.2 |       14.2 |

The MPC and MPC-MHE problems, on the sparse Python formats at the examples' sizes and on the C
backends at both sizes (TensCalc not timed); solve in ms, build in s:

| Problem                  | Steps `c` / `c-blocks` | `python-sparse` | `python-scipy` |  `c` | `c-blocks` | Build `python-sparse` / `python-scipy` / `c` / `c-blocks` |
| ------------------------ | ---------------------: | --------------: | -------------: | ---: | ---------: | --------------------------------------------------------: |
| `mpc_unicycle_200`       |                     26 |            83.7 |           5664 | 2.14 |       2.75 |                                 0.99 / 0.14 / 9.80 / 11.7 |
| `mpc_dcmotor_30`         |                     14 |            27.3 |           49.2 | 0.16 |       0.15 |                                 0.14 / 0.09 / 1.57 / 1.93 |
| `mpc_quadcopter_100`     |                     29 |             135 |            807 | 2.33 |       1.82 |                                 0.85 / 0.23 / 12.2 / 14.2 |
| `mpcmhe_dcmotor_60_40`   |                      9 |            48.0 |           63.7 | 0.33 |       0.41 |                                 0.32 / 0.24 / 4.24 / 5.27 |
| `mpcmhe_unicycle_80_30`  |                     40 |             233 |           2601 | 39.4 |       31.2 |                                 1.13 / 0.23 / 53.9 / 62.7 |
| `mpc_dcmotor_150`        |                     15 |               - |              - | 0.78 |       0.72 |                                       - / - / 3.14 / 2.98 |
| `mpc_quadcopter_500`     |                81 / 74 |               - |              - |  138 |       60.0 |                                       - / - / 20.0 / 57.1 |
| `mpcmhe_dcmotor_300_200` |                     11 |               - |              - | 2.70 |       2.53 |                                       - / - / 23.6 / 26.9 |
| `mpcmhe_unicycle_160_60` |       309 / 500, fails |               - |              - |  933 |     (1334) |                                       - / - / 29.6 / 19.9 |

Every backend gives the same cost on a problem to 6 digits or better, with the same number of Newton
steps (33 on `l1l2_1000`, 32 on TensCalc's MATLAB code), except `c-blocks` on the two largest MPC
problems: on `mpc_quadcopter_500` it ends at another local minimum (cost 21.971 against `c`'s
21.881, as on December 13), and on `mpcmhe_unicycle_160_60` it stops after 500 Newton steps without
converging (its time in parentheses). The dense backends, `python` and `jax`, are not run on
`l1l2_1000` nor on the MPC problems. The `jax` backend ran in an environment with Python 3.13 and
JAX 0.4.38 (JAX cannot be installed in the project's environment on macOS on Intel), and so did this
whole run. The Python formats vary from run to run by up to a factor of 2, more than the C backends
(`python-scipy` took 288 ms on `l1l2_1000` on December 11). A second build of the same problem takes
no time, since the generated solvers are cached (see the main README).

CasADi (3.8.2, IPOPT with MUMPS, the exact Hessian; December 14, 2026) solves the problems that are
minimizations, the MPC-MHE equilibria aside, 20 to 71 times slower than `c` (2 times on
`mpc_quadcopter_500`), whether its functions are compiled or not: the time is IPOPT's own work, not
the evaluations; its virtual machine builds in 0.08 to 1.9 s, its compiled code in up to 847 s.

CVXPY (1.9.4, with Clarabel; December 14, 2026) solves the convex problems 5.0 to 56 times slower
than `c`: CVXPY's own work at each solve (0.45 to 1.6 ms) dominates the smallest ones, and Clarabel
alone is 4.9 to 8.5 times slower than `c` on the sparse problems; it builds in 0.02 to 0.10 s.

CVXPYgen (1.0.2; December 15, 2026) compiles the convex problems to C. Its QOCO code generator
(QOCOGEN) is the closest to `c`, 1.5 to 3.8 times slower from Python and 1.2 to 1.7 times in its own
time, but its code did not compile in 15 minutes on `sls_box_400_32` and `l1l2_1000` and took 37 to
796 s elsewhere; the generic solvers through CVXPYgen (QOCO, Clarabel, OSQP) are 2.4 to 28 times
slower than `c`.

CVXPY's disciplined nonlinear programming (`solve(nlp=True)`, with IPOPT built from source and with
Uno's filtersqp preset; December 15, 2026) is 6.6 to 3,380 times slower than `c`. On the nonconvex
problems: IPOPT matches `c`'s cost on `mpc_unicycle_200` (29 times `c`'s solve) and
`mpc_quadcopter_100` (1,450 times), and on `mpc_quadcopter_500` takes 438 s per solve and finds
another local minimum; Uno is not run on the quadcopter problems (182 s per solve at its iteration
limit in an earlier run).

## Files

- `bench_pytenscalc.py`: builds and times each problem on pytenscalc's backends (`python`,
  `python-sparse`, `python-scipy`, `jax` when JAX is installed, and `c`; `l1l2_1000` without the
  dense `python` and `jax`), and writes the problem data for the MATLAB script. Run it first, from
  the repository root:

  ```sh
  uv run python benchmarks/bench_pytenscalc.py OUTPUT_FOLDER
  ```

  On macOS on Intel, where JAX cannot be installed in the project's environment, `jax` is timed by
  running the script in an environment with Python 3.13 and JAX 0.4.38 (`uv venv -p 3.13`, then
  `uv pip install "jax==0.4.38" -e . -e packages/pedigrees`).

  It writes `OUTPUT_FOLDER/data_<problem>.mat`, the generated code in `OUTPUT_FOLDER/code`, and
  `OUTPUT_FOLDER/timings_pytenscalc.json`. Its problems are also used, at smaller sizes, by the
  code-metric tests (`tests/codegen/test_code_metrics.py`).

- `bench_tenscalc.m`: times TensCalc on the same data, with `class2optimizeCS` (loop and code in
  MATLAB) and `cmex2optimizeCS` (loop and code in C), and writes
  `OUTPUT_FOLDER/timings_tenscalc.json`. It needs TensCalc, FunParTools and CmexTools on MATLAB's
  path:

  ```sh
  matlab -sd OUTPUT_FOLDER -batch "addpath('<repo>/benchmarks'); bench_tenscalc('.')"
  ```

- `mpc_unicycle_tenscalc.m`: runs TensCalc's `mpc_unicycle.m` without its prompt and plots, for a
  given number of MPC steps, and saves the history that `examples/mpc_unicycle.py` compares with:

  ```sh
  matlab -sd OUTPUT_FOLDER -batch "addpath('<repo>/benchmarks'); mpc_unicycle_tenscalc('.', 100)"
  uv run python examples/mpc_unicycle.py OUTPUT_FOLDER/mpc_unicycle_tenscalc.mat
  ```

- `mpc_dcmotor_tenscalc.m`: the same for TensCalc's `mpc_dcmotor.m` and `examples/mpc_dcmotor.py`:

  ```sh
  matlab -sd OUTPUT_FOLDER -batch "addpath('<repo>/benchmarks'); mpc_dcmotor_tenscalc('.', 150)"
  uv run python examples/mpc_dcmotor.py OUTPUT_FOLDER/mpc_dcmotor_tenscalc.mat
  ```

- `mpc_quadcopter_tenscalc.m`: the same for TensCalc's `mpc_quadcopter.m` and
  `examples/mpc_quadcopter.py`:

  ```sh
  matlab -sd OUTPUT_FOLDER -batch "addpath('<repo>/benchmarks'); mpc_quadcopter_tenscalc('.', 150)"
  uv run python examples/mpc_quadcopter.py OUTPUT_FOLDER/mpc_quadcopter_tenscalc.mat
  ```

- `mpcmhe_dcmotor_tenscalc.m`: the same for TensCalc's `mpcmhe_dcmotor.m` and
  `examples/mpcmhe_dcmotor.py`; it also saves the random disturbances and noises, which the Python
  example then uses:

  ```sh
  matlab -sd OUTPUT_FOLDER -batch "addpath('<repo>/benchmarks'); mpcmhe_dcmotor_tenscalc('.', 500)"
  uv run python examples/mpcmhe_dcmotor.py OUTPUT_FOLDER/mpcmhe_dcmotor_tenscalc.mat
  ```

- `mpcmhe_unicycle_tenscalc.m`: the same for TensCalc's `mpcmhe_unicycle.m` and
  `examples/mpcmhe_unicycle.py`; it saves the starting point of the first solve and the noises,
  which the Python example then uses, and it regenerates the solver each time a solve fails at its
  first iteration for a zero pivot, as the example asks (twice in 400 steps; about 2 minutes each):

  ```sh
  matlab -sd OUTPUT_FOLDER -batch "addpath('<repo>/benchmarks'); mpcmhe_unicycle_tenscalc('.', 400)"
  uv run python examples/mpcmhe_unicycle.py OUTPUT_FOLDER/mpcmhe_unicycle_tenscalc.mat
  ```

- `census_patterns.py`: the census of the sparsity patterns of the computation graphs (the
  benchmarks, the examples and the solver tests' problems), for the patterned sparsification of
  `c-blocks`:

  ```sh
  uv run python benchmarks/census_patterns.py OUTPUT_FOLDER [--quick]
  ```

- `compare_c_blocks.py`: the backends `c` and `c-blocks` (loop nests over blocks) on the benchmarks:
  generation and build times, sizes of the C source, machine code and state, Newton steps, costs and
  interleaved solve times:

  ```sh
  uv run python benchmarks/compare_c_blocks.py OUTPUT_FOLDER [PROBLEM ...]
  ```

- `bench_casadi.py`: the problems that are minimizations in CasADi (IPOPT), against `c` and
  `c-blocks`: build and interleaved solve times, IPOPT's iterations and time split; needs the
  dependency group `bench` (`uv sync --group bench`):

  ```sh
  uv run python benchmarks/bench_casadi.py OUTPUT_FOLDER [PROBLEM ...]
  ```

- `bench_cvxpy.py`: the convex problems in CVXPY (disciplined parametrized programs; Clarabel and
  OSQP), against `c` and `c-blocks`, the same way:

  ```sh
  uv run python benchmarks/bench_cvxpy.py OUTPUT_FOLDER [PROBLEM ...]
  ```

- `bench_dnlp.py`: the nonconvex MPC problems, and the convex ones, in CVXPY's disciplined nonlinear
  programming (`solve(nlp=True)`, with IPOPT and Uno; IPOPT needs the group `ipopt`, see
  INSTALLATION.md), the same way:

  ```sh
  uv run python benchmarks/bench_dnlp.py OUTPUT_FOLDER [PROBLEM ...]
  ```

- `bench_cvxpygen.py`: the convex problems compiled to C by CVXPYgen (QOCO's generated solver, QOCO,
  Clarabel and OSQP), against `c`, `c-blocks` and CVXPY with Clarabel, the same way:

  ```sh
  uv run python benchmarks/bench_cvxpygen.py OUTPUT_FOLDER [PROBLEM ...]
  ```

Each script measures the time to build a solver (code generation and, for C, compilation) and the
median time of repeated solves; the Python script also measures the time spent inside the generated
methods and the cost of an empty call.

Both scripts write their timings as `{"environment": ..., "load_at_end": ..., "results": [...]}`:
the environment records the computer, the power source, the CPU load, the software versions and the
git commits, and each result the load before its build and its solves. Timings depend on the
machine's load and power source (a laptop runs slower on battery): compare only runs made in the
same session, under the same load.
