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

  The larger sizes run on the C backends only.

## Main results

A retiming also updates the table "How fast is it?" of the user guide (`docs/guide/intro.rst`) and
the ratios in `docs/changes.rst`.

The benchmark problems use TensCalc's rule for the regularization, `regularization="curvature"`
(`"inertia"` in `mpc_unicycle`), to compare the same method. The default of `tc.optimize` is now
`"inertia_refinement"`, which takes 1.0 to 1.4 times the time per Newton step on these problems.

pytenscalc on December 25, 2026 (with the affine step, now the default of convex problems with
scalar inequalities; Python 3.14.6, AC power, load average 2.0 to 3.5), on five backends, `c-blocks`
with its default stage LDL; TensCalc on December 9, 2026, in another session, on the same machine
(MacBook Pro, Intel Core i7-8850H), not rerun. Solve: median of repeated solves, in ms (3 solves for
the slow ones). Build: code generation and, for C, compilation, in s.

| Backend          | Build (s) | Solve against TensCalc                                                                                                                                                                                          | Use it for                                                                          |
| ---------------- | --------: | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| `c`              |    1.7-95 | 1.4 to 3.5 times faster than TensCalc's C solver (`cmex2optimizeCS`) on the four problems (`sls_box_400_32`: 0.45 ms against 0.62, and 0.45 to 0.74 ms from run to run); TensCalc builds 3.8 to 39 times slower | repeated solves of small and mid-size problems (MPC, estimation): builds in seconds |
| `c-blocks`       |    0.9-18 | 0.84 to 1.3 times `c`'s solve times, 0.20 on `mpcmhe_unicycle_80_30`; per Newton step, 0.38 on `mpc_quadcopter_500` and 0.15 on `mpcmhe_unicycle_160_60` (other paths: 95 steps against 66, 269 against 262)    | repeated solves of any size, and large problems, where `c`'s code grows too large   |
| `python-sparse`  |  0.12-2.8 | 1.5 and 1.6 times slower than TensCalc's MATLAB code (`class2optimizeCS`) on two small problems, 1.5 and 2.9 times faster on `l1l2`                                                                             | sparse problems without a C compiler; the build scalarizes every node               |
| `python-scipy`   |  0.11-1.6 | 2.4 and 2.7 times slower than TensCalc's MATLAB code on the two small problems, 2.0 and 3.4 times faster on `l1l2`; 1.4 to 35 times slower than `python-sparse` on the MPC problems                             | quick builds, and problems too large to scalarize (`slseq.m`'s)                     |
| `python` (dense) | 0.12-0.46 | 1.3 times slower than TensCalc's MATLAB code on the dense problem, 75 times slower on `l1l2_200`                                                                                                                | small dense problems, debugging                                                     |

| Problem          | Steps | TensCalc MATLAB | `python` | `python-sparse` | `python-scipy` | TensCalc C |   `c` | `c-blocks` |
| ---------------- | ----: | --------------: | -------: | --------------: | -------------: | ---------: | ----: | ---------: |
| Solve (ms)       |       |                 |          |                 |                |            |       |            |
| `sls_box_400_32` |    11 |            13.3 |     17.9 |            19.6 |           32.3 |       0.62 |  0.45 |       0.49 |
| `l2_200`         |     1 |            0.63 |     2.36 |            1.02 |           1.69 |       0.05 | 0.022 |      0.021 |
| `l1l2_200`       |    12 |             101 |     7558 |            65.3 |           51.1 |       2.33 |  1.03 |       1.16 |
| `l1l2_1000`      |    14 |             421 |        - |             145 |            126 |       16.2 |  4.64 |       4.76 |
| Build (s)        |       |                 |          |                 |                |            |       |            |
| `sls_box_400_32` |       |            14.0 |     0.12 |            0.12 |           0.11 |        202 |  5.12 |       1.36 |
| `l2_200`         |       |             2.0 |     0.28 |            0.32 |           0.28 |        6.4 |  1.69 |       0.93 |
| `l1l2_200`       |       |             2.6 |     0.46 |            0.82 |           0.48 |       18.0 |  4.23 |       2.86 |
| `l1l2_1000`      |       |             2.5 |        - |            2.76 |           1.34 |        103 |  16.9 |       4.73 |

The MPC and MPC-MHE problems, on the sparse Python formats at the examples' sizes and on the C
backends at both sizes (TensCalc not timed); solve in ms, build in s:

| Problem                  | Steps `c` / `c-blocks` | `python-sparse` | `python-scipy` |  `c` | `c-blocks` | Build `python-sparse` / `python-scipy` / `c` / `c-blocks` |
| ------------------------ | ---------------------: | --------------: | -------------: | ---: | ---------: | --------------------------------------------------------: |
| `mpc_unicycle_200`       |                     22 |            92.6 |           3282 | 1.96 |       1.96 |                                 1.87 / 1.60 / 10.8 / 5.04 |
| `mpc_dcmotor_30`         |                      9 |            20.2 |           60.8 | 0.15 |       0.14 |                                 0.35 / 0.35 / 1.86 / 2.92 |
| `mpc_quadcopter_100`     |                     27 |             136 |           1451 | 2.23 |       1.87 |                                 1.36 / 1.07 / 12.8 / 8.00 |
| `mpcmhe_dcmotor_60_40`   |                      9 |            42.7 |           60.4 | 0.30 |       0.40 |                                 0.83 / 0.62 / 4.74 / 4.18 |
| `mpcmhe_unicycle_80_30`  |                     40 |             297 |           2827 | 29.7 |       5.79 |                                 1.92 / 1.41 / 46.4 / 14.5 |
| `mpc_dcmotor_150`        |                     10 |               - |              - | 0.73 |       0.74 |                                       - / - / 4.02 / 2.69 |
| `mpc_quadcopter_500`     |                66 / 95 |               - |              - | 42.5 |       23.0 |                                       - / - / 54.3 / 10.6 |
| `mpcmhe_dcmotor_300_200` |                     11 |               - |              - | 1.83 |       2.11 |                                       - / - / 19.5 / 7.37 |
| `mpcmhe_unicycle_160_60` |              262 / 269 |               - |              - |  488 |       76.5 |                                       - / - / 94.7 / 18.3 |

Every backend gives the same cost on a problem to 6 digits or better, with the same number of Newton
steps, except on the two largest MPC problems, where rounding leads `c-blocks` along another path:
on `mpc_quadcopter_500` it ends at another local minimum (cost 22.038 against `c`'s 21.931), and on
`mpcmhe_unicycle_160_60` it reaches the same solution in 269 Newton steps instead of 262. Compare
these two by the time per Newton step. The dense backend, `python`, is not run on `l1l2_1000` nor on
the MPC problems. The Python formats vary from run to run by up to a factor of 2, more than the C
backends. A second build of the same problem takes no time, since the generated solvers are cached
(see the main README).

The affine step saves Newton steps: without it, in a timing earlier the same day, `sls_box_400_32`
took 16 Newton steps instead of 11, `l1l2_200` 22 instead of 12, `l1l2_1000` 24 instead of 14, and
the MPCs of the DC motor 13 and 14 instead of 9 and 10. Each step costs more, since it solves the
Newton system twice: `l1l2_200` is solved about 15% faster on `c` and `c-blocks`, while the other
times change by about as much as the runs vary. The medians of the C backends vary too: in five
runs, 4.3 to 6.2 ms on `c` and 4.8 to 5.6 ms on `c-blocks` for `l1l2_1000`, and 0.45 to 0.74 and
0.43 to 0.68 ms for `sls_box_400_32`.

The comparisons below with other tools were run on December 14 and 15, alternated with the `c` of
those days, which had neither the current rules for the barrier parameter nor the affine step.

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

### How large can `c-blocks` go?

`limits_c_blocks.py` (December 19, 2026) ran the MPC problems at 10 and 100 times the examples'
horizons and `l1l2` at N = 10000 and 100000 on `c-blocks`, and on `c` at 10 times, each within 30
minutes. `c-blocks` built every size and solved all but `mpcmhe_unicycle` (below); no limit of the
backend was reached. Unknowns / equalities / inequalities, build, solve and time per Newton step:

| Problem                     |                 Sizes |    Steps | Build `c-blocks` / `c` | Solve `c-blocks` / `c` (ms) | Per step `c-blocks` (ms) |
| --------------------------- | --------------------: | -------: | ---------------------: | --------------------------: | -----------------------: |
| `l1l2_10000`                |     49996 / 0 / 39996 |       38 |        12.9 s / 1130 s |                   125 / 270 |                     3.28 |
| `l1l2_100000`               |   499996 / 0 / 399996 |       17 |              133 s / - |                     738 / - |                     43.4 |
| `mpc_dcmotor_300`           |      899 / 600 / 1794 |       15 |          2.1 s / 5.2 s |                 1.40 / 1.52 |                    0.093 |
| `mpc_dcmotor_3000`          |   8999 / 6000 / 17994 |       16 |              4.0 s / - |                    11.1 / - |                    0.694 |
| `mpc_quadcopter_1000`       |    7000 / 4006 / 3000 | 102 / 76 |         8.8 s / 42.6 s |                  49.0 / 228 |                    0.480 |
| `mpc_quadcopter_10000`      | 70000 / 40006 / 30000 |      103 |             39.1 s / - |                     939 / - |                     9.11 |
| `mpcmhe_dcmotor_600_400`    |    3602 / 2000 / 3200 |       11 |         4.1 s / 33.2 s |                 4.39 / 3.53 |                    0.399 |
| `mpcmhe_dcmotor_6000_4000`  | 36002 / 20000 / 32000 |        9 |             17.7 s / - |                    50.9 / - |                     5.65 |
| `mpcmhe_unicycle_800_300`   |    8505 / 5500 / 1900 |     500* |             23.4 s / - |                     802 / - |                     1.61 |
| `mpcmhe_unicycle_8000_3000` | 85005 / 55000 / 19000 |     500* |              137 s / - |                   13908 / - |                     27.8 |

The steps of `mpc_quadcopter_1000` are those of `c-blocks` / `c` (other paths, from rounding).
`mpcmhe_unicycle` (\*) stops at the limit of 500 Newton steps at these horizons, as it already does
at five times the example's (T = 400, L = 150), a property of the problem, not of the backend; its
times per Newton step still hold. The build of `c-blocks` grows from seconds to about 2 minutes and
its peak memory to 3.9 GB (`l1l2_100000`); `c`'s build of `l1l2_10000` took 19 minutes and 18 GB,
which makes it the limit of `c`, not of `c-blocks`.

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
  MATLAB) and `cmex2optimizeCS` (loop and code in C, compiled with `-O1`, as pyTensCalc's `c`;
  TensCalc's default is `-O0`), and writes `OUTPUT_FOLDER/timings_tenscalc.json`. It needs TensCalc,
  FunParTools and CmexTools on MATLAB's path:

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

- `limits_c_blocks.py`: how large a problem `c-blocks` can solve (the MPC problems at 10 and 100
  times the examples' horizons, `l1l2` at N = 10000 and 100000), each size in a process of its own
  with a time limit:

  ```sh
  uv run python benchmarks/limits_c_blocks.py [--limit SECONDS] [--only NAME ...]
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

- `bench_gcs.py`: the flights over islands of `examples/helicopter_path.py`, hundreds of small
  convex problems with the same structure, against CVXPY with Clarabel, with the same tolerances for
  both; needs the group `bench`:

  ```sh
  uv run python benchmarks/bench_gcs.py OUTPUT.json [--sizes 5 10 20] [--chains 300] [--tolerances 1e-5 1e-8]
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
