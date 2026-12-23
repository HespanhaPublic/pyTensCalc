---
name: pytenscalc-debug-solver
description:
  Debug a pytenscalc solver (tc.optimize, tc.equilibrium, tc.minmax) that fails, stops without
  success, does not converge, or returns a doubtful solution. Use when a solve does not succeed,
  when backends or builds disagree, or when the user asks why a solver fails or whether a solution
  is a true minimum or saddle.
---

# Debug a failing pytenscalc solver

1. Read `GUIDE.md`, in this skill's folder, in full, and follow it.
2. Get a reproduction first: the solver's declaration, its data and start, and the call to `solve`.
   Write it as a problem in the form of `example_problem.py`, in this skill's folder, so that
   `python -m pytenscalc.debugging` can run the guide's experiments on it (run it with the Python of
   the project that has pytenscalc, for example `uv run python -m pytenscalc.debugging`; `--help`
   lists the commands).
3. Before blaming the linear algebra or the code, try the two settings that most often decide a
   nonconvex or badly scaled problem, as `GUIDE.md` explains ("The barrier parameter's start" and
   "Scaling"): `mu0` over several decades from the same starts, and the magnitudes of the variables,
   the cost's gradient and the equalities at the start. Report a change of `mu0` or of scaling as an
   option for the user, not as a fix, until the guide's experiments explain it.
4. Report the cause with the experiments that support it, marked confirmed or a guess.
