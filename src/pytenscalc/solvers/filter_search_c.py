"""The filter line search and its restoration phase in C: translations of
:class:`~pytenscalc.solvers.filter_search.FilterLineSearch` and of the solve of
:class:`~pytenscalc.solvers.restoration.RestorationSolver`, for the loop of
:mod:`pytenscalc.solvers.ipm_solver_c`.

The functions of the line search are written twice when the problem has equalities: for the
optimization, and, with ``restoration_`` before their names, for its restoration, which calls the
computations of its own (:func:`phase_name`). The two share the Newton system, so
``inertia_refinement``, ``refined_direction`` and ``right_inertia_at_exit`` are written once.
"""

from __future__ import annotations

from ..codegen.backends.c.c_backend import _number
from .filter_search import (
    CORRECTIONS,
    DELTA,
    ETA_PHI,
    GAMMA_ALPHA,
    GAMMA_PHI,
    GAMMA_THETA,
    GIVE_UPS,
    KAPPA_CORRECTION,
    KAPPA_EPSILON,
    KAPPA_RESTORATION,
    LARGEST_DUAL,
    LARGEST_INCREASE,
    MU_WITHOUT_INEQUALITIES,
    ROUNDING,
    S_PHI,
    S_THETA,
    SIZE,
    SMALLEST_POWER,
    TAU_MIN,
    THETA_MAX_FACTOR,
    THETA_MIN_FACTOR,
)
from .ipm_solver import ADD_EYE_DEFAULT, ADD_EYE_DEFAULT_SINGLE, smallest_multiple
from .options import OptimizeOptions, checks_signs_at_exit
from .restoration import PREFIX, SHARED


def phase_name(name: str, restoration: bool, n_inequalities: int) -> str:
    """The name of a computation in a phase of the solve, as ``RestorationSolver`` finds it.

    Args:
        name (str): the name that the loop calls, such as ``"_get_barrier"``.
        restoration (bool): whether for the restoration phase, or for the optimization.
        n_inequalities (int): the number of inequalities of the optimization; without any, it does
            not declare ``_set_mu``, and the restoration has its own.

    Returns:
        str: the name in the generated computation.
    """
    if not restoration:
        return name
    own = name not in SHARED or (name == "_set_mu" and n_inequalities == 0)
    return f"{PREFIX}{name}" if own else name


def _start_dual_equalities(P: str) -> list[str]:
    """The translation of :func:`~pytenscalc.solvers.filter_search.start_dual_equalities`."""
    return [
        "/* the least-squares multipliers of the equalities, or 0 when they are large */",
        f"static void start_dual_equalities({P}_state *s)",
        "{",
        f"  {P}__init_dual_equalities_least_squares(s);",
        (
            f"  if (!(get_scalar({P}__get_norminf_dual_equalities, s) <= {_number(LARGEST_DUAL)})) "
            f"{P}__reset_dual_equalities(s);"
        ),
        "}",
    ]


def _shared_lines(P: str) -> list[str]:
    """The struct of the filter and the functions that do not depend on the phase."""
    n = _number
    return [
        "/* The filter line search (Waechter and Biegler, Mathematical Programming 106, 2006). */",
        "/* why no step was accepted: what the restoration phase did */",
        "enum { RESTORATION_NONE, RESTORATION_FAILED, RESTORATION_ACCEPTED, RESTORATION_INFEASIBLE };",
        "typedef struct {",
        f"  double thetas[{SIZE}], phis[{SIZE}];   /* what a new iterate must not return to */",
        "  int count;",
        "  double theta_min, theta_max;",
        "  int failures, restores, outcome, restoration_steps;",
        "} filter_state;",
        "static void filter_start(filter_state *f, int restores)",
        "{",
        "  f->count=0;",
        "  f->theta_min=f->theta_max=NAN;   /* from the violation of the start, at the first step */",
        "  f->failures=0;",
        "  f->restores=restores;",
        "  f->outcome=RESTORATION_NONE;",
        "  f->restoration_steps=0;",
        "}",
        "/* adds a pair, with its margins, and drops those that it makes useless */",
        "static void filter_add(filter_state *f, double phi0, double theta0)",
        "{",
        f"  const double theta=(1-{n(GAMMA_THETA)})*theta0, phi=phi0-{n(GAMMA_PHI)}*theta0;",
        "  int kept=0;",
        f"  for (int k=f->count == {SIZE} ? 1 : 0; k<f->count; k++)   /* when full, the oldest */",
        "    if (!(f->thetas[k] >= theta && f->phis[k] >= phi)) {",
        "      f->thetas[kept]=f->thetas[k];",
        "      f->phis[kept++]=f->phis[k];",
        "    }",
        "  f->thetas[kept]=theta;",
        "  f->phis[kept]=phi;",
        "  f->count=kept+1;",
        "}",
        "/* whether the filter refuses a point */",
        "static int filter_refuses(const filter_state *f, double phi, double theta)",
        "{",
        "  if (!(isfinite(phi) && theta <= f->theta_max)) return 1;",
        f"  phi-={n(ROUNDING)}*tc_max(1.0, fabs(phi));",
        "  for (int k=0; k<f->count; k++)",
        "    if (theta >= f->thetas[k] && phi >= f->phis[k]) return 1;",
        "  return 0;",
        "}",
        "/* whether the direction promises a decrease of phi that is large next to the violation */",
        "static int filter_promises(double alpha, double theta0, double slope)",
        "{",
        (
            f"  return slope < 0 && alpha*pow(-slope, {n(S_PHI)}) > "
            f"{n(DELTA)}*pow(theta0, {n(S_THETA)});"
        ),
        "}",
        "/* whether a trial point is accepted, by the filter and by the current iterate */",
        "static int filter_accepts(const filter_state *f, double alpha, double phi, double theta,",
        "                          double phi0, double theta0, double slope)",
        "{",
        f"  const double slack={n(ROUNDING)}*tc_max(1.0, fabs(phi0));",
        "  if (filter_refuses(f, phi, theta)) return 0;",
        "  if (theta0 <= f->theta_min && filter_promises(alpha, theta0, slope))",
        f"    return phi-slack <= phi0+{n(ETA_PHI)}*alpha*slope;",
        f"  if (phi-phi0 > {n(LARGEST_INCREASE)}*tc_max(10.0, fabs(phi0))) return 0;",
        (
            f"  return theta <= (1-{n(GAMMA_THETA)})*theta0 "
            f"|| phi-slack <= phi0-{n(GAMMA_PHI)}*theta0;"
        ),
        "}",
    ]


def _phase_lines(
    P: str, options: OptimizeOptions, sizes: tuple[int, int, int], restoration: bool
) -> list[str]:
    """The functions of the line search of a phase.

    Args:
        P (str): prefix of the computation's C names.
        options (OptimizeOptions): the options.
        sizes (tuple[int, int, int]): the optimization's numbers of variables, equalities and
            inequalities.
        restoration (bool): whether for the restoration phase, or for the optimization.

    Returns:
        list[str]: the lines.
    """
    n = _number
    _, n_equalities, n_inequalities = sizes
    before = "restoration_" if restoration else ""
    has_inequalities = restoration or n_inequalities > 0
    longest = n(options.max_step)
    smallest = n(options.min_step)

    def function(name: str) -> str:
        return f"{P}_{phase_name(name, restoration, n_inequalities)}"

    lines = []
    if has_inequalities:
        lines += [
            "/* mu decreases while the iterate solves its barrier problem well enough */",
            f"static double {before}next_mu({P}_state *s, filter_state *f, double mu, double mu_min)",
            "{",
            "  const double first=mu;",
            "  while (mu > mu_min) {",
            (
                f"    if (!(get_scalar({function('_get_barrier_error')}, s) <= "
                f"{n(KAPPA_EPSILON)}*mu)) break;"
            ),
            f"    mu=tc_max(mu_min, tc_min({n(options.mu_factor_fast)}*mu, pow(mu, 1.5)));",
            f"    set_scalar({function('_set_mu')}, s, mu);",
            "  }",
            "  if (mu != first) f->count=0;   /* phi changed with mu */",
            "  return mu;",
            "}",
        ]
    lines += [
        "/* phi and theta after a step alpha, infinite outside the inequalities */",
        (f"static void {before}trial({P}_state *s, double alpha, double *phi, double *theta)"),
        "{",
        f"  set_scalar({function('_set_alpha_primal')}, s, alpha);",
        "  *phi=*theta=INFINITY;",
        *(
            [f"  if (!(get_scalar({function('_get_min_inequality')}, s) > 0)) return;"]
            if has_inequalities
            else []
        ),
        f"  {function('_get_barrier_trial')}(s, phi, theta);",
        "  if (!(isfinite(*phi) && isfinite(*theta))) *phi=*theta=INFINITY;",
        "}",
        "/* the largest steps along the direction */",
        (
            f"static void {before}largest_steps({P}_state *s, double mu, double *primal, "
            "double *dual)"
        ),
        "{",
        *(
            [
                f"  const double fraction=tc_max({n(TAU_MIN)}, 1-mu);",
                f"  {function('_get_max_alphas')}(s, primal, dual);",
                f"  *primal=tc_min(fraction*(*primal), {longest});",
                f"  *dual=tc_min(fraction*(*dual), {longest});",
            ]
            if has_inequalities
            else ["  (void)s; (void)mu;", f"  *primal=*dual={longest};"]
        ),
        "}",
    ]
    if n_equalities:
        lines += [
            "/* second-order corrections of the direction, after the longest step was refused */",
            f"static int {before}correct({P}_state *s, const filter_state *f, double alpha,",
            "                   double last, double phi0, double theta0, double slope, double mu,",
            "                   double *step, double *dual)",
            "{",
            f"  for (int k=0; k<{CORRECTIONS}; k++) {{",
            "    double phi, theta;",
            f"    {function('_correct_equalities')}(s);   /* with the step and the direction last tried */",
            "    refined_direction(s);",
            f"    {before}largest_steps(s, mu, step, dual);",
            f"    {before}trial(s, *step, &phi, &theta);",
            "    if (filter_accepts(f, alpha, phi, theta, phi0, theta0, slope)) return 1;",
            f"    if (!(theta <= {n(KAPPA_CORRECTION)}*last)) break;",
            "    last=theta;",
            "  }",
            f"  {function('_reset_equality_shift')}(s);",
            "  refined_direction(s);",
            "  return 0;",
            "}",
        ]
    correction = []
    if n_equalities:
        correction = [
            "    if (alpha == longest && theta0 <= theta && theta < INFINITY) {",
            "      double step=alpha, step_dual=*dual;",
            (
                f"      if ({before}correct(s, f, alpha, theta, phi0, theta0, slope, mu, &step, "
                "&step_dual)) {"
            ),
            "        alpha=step;",
            "        *dual=step_dual;",
            f"        {before}trial(s, alpha, &phi, &theta);",
            "        found=1;",
            "        break;",
            "      }",
            "    }",
        ]
    if restoration:
        give_up = [f"    if (f->failures >= {GIVE_UPS}) {{ *dual=NAN; return NAN; }}"]
    elif n_equalities:
        give_up = [
            "    f->outcome=restore(s, f, mu, phi0, theta0, max_iter);",
            "    if (f->outcome != RESTORATION_NONE) { *dual=0.0; return 0.0; }",
        ]
    else:
        give_up = ["    (void)max_iter;"]
    lines += [
        "/* the primal and dual steps along the direction, and the filter after them */",
        f"static double {before}search({P}_state *s, filter_state *f, double mu, int max_iter,",
        "                     double *dual)",
        "{",
        "  double phi0, theta0, slope, phi=INFINITY, theta=INFINITY, longest, smallest;",
        "  double alpha;",
        "  int found=0;",
        *(["  (void)max_iter;"] if restoration else []),
        "  f->outcome=RESTORATION_NONE;",
        f"  {function('_get_barrier')}(s, &phi0, &theta0, &slope);",
        "  if (!(isfinite(phi0) && isfinite(slope))) { *dual=NAN; return NAN; }",
        "  if (isnan(f->theta_max)) {",
        f"    f->theta_max={n(THETA_MAX_FACTOR)}*tc_max(1.0, theta0);",
        f"    f->theta_min={n(THETA_MIN_FACTOR)}*tc_max(1.0, theta0);",
        "  }",
        f"  {before}largest_steps(s, mu, &longest, dual);",
        "  /* the step below which the search gives up */",
        f"  smallest={n(GAMMA_THETA)};",
        "  if (slope < 0) {",
        f"    smallest=tc_min(smallest, {n(GAMMA_PHI)}*theta0/-slope);",
        "    if (theta0 <= f->theta_min)",
        (
            f"      smallest=tc_min(smallest, {n(DELTA)}*pow(theta0, {n(S_THETA)})"
            f"/tc_max(pow(-slope, {n(S_PHI)}), {n(SMALLEST_POWER)}));"
        ),
        "  }",
        f"  smallest=tc_max({n(GAMMA_ALPHA)}*smallest, {smallest});",
        "  for (alpha=longest; alpha >= smallest; alpha/=2) {",
        f"    {before}trial(s, alpha, &phi, &theta);",
        "    if (filter_accepts(f, alpha, phi, theta, phi0, theta0, slope)) { found=1; break; }",
        *correction,
        "  }",
        "  if (!found) {",
        "    f->failures++;",
        *give_up,
        "    f->count=0;",
        "    /* the longest step inside the inequalities, by halving, whatever its merit */",
        f"    for (alpha=longest; alpha >= {smallest}; alpha/=2) {{",
        f"      {before}trial(s, alpha, &phi, &theta);",
        "      if (isfinite(phi)) return alpha;",
        "    }",
        f"    set_scalar({function('_set_alpha_primal')}, s, 0.0);",
        "    return 0.0;",
        "  }",
        (
            "  if (!(filter_promises(alpha, theta0, slope) && "
            f"phi <= phi0+{n(ETA_PHI)}*alpha*slope)) filter_add(f, phi0, theta0);"
        ),
        "  return alpha;",
        "}",
    ]
    return lines


def _restoration_lines(P: str, options: OptimizeOptions, sizes: tuple[int, int, int]) -> list[str]:
    """The solve of the restoration phase (:func:`~pytenscalc.solvers.ipm_solver.ipm_solve` of
    ``RestorationSolver``) and ``FilterLineSearch._restore``.

    Args:
        P (str): prefix of the computation's C names.
        options (OptimizeOptions): the options.
        sizes (tuple[int, int, int]): the optimization's numbers of variables, equalities and
            inequalities.

    Returns:
        list[str]: the lines.
    """
    n = _number
    _, n_equalities, n_inequalities = sizes
    count = n_inequalities + 2 * n_equalities  # of the restoration's inequalities

    def function(name: str) -> str:
        return f"{P}_{phase_name(name, True, n_inequalities)}"

    initial = n(ADD_EYE_DEFAULT if options.precision == "double" else ADD_EYE_DEFAULT_SINGLE)
    small = f"add_eye_u <= {n(options.regularization_tolerance)}"
    checks_signs = checks_signs_at_exit("optimize", options)
    if checks_signs:
        small = f"({small} || right_inertia_at_exit(s, &add_eye_u))"
    floor = ""
    if options.scale_cost and options.skips_inertia:  # the cost of the restoration has its scale
        floor = f", {n(smallest_multiple(options, False))}"
    cost = "cost-mu*logarithms" if n_inequalities else "cost"
    return [
        "/* whether the filter of the optimization accepts the iterate of the restoration */",
        f"static int restoration_accepted({P}_state *s, const filter_state *f, double mu,",
        "                                double theta0)",
        "{",
        "  double cost, logarithms, theta, smallest, phi;",
        f"  {P}__get_merit(s, &cost, &logarithms, &theta, &smallest);",
        *([] if n_inequalities else ["  (void)mu;"]),
        f"  phi={cost};",
        "  if (!(smallest > 0 && isfinite(phi) && isfinite(theta))) return 0;",
        f"  return theta <= {n(KAPPA_RESTORATION)}*theta0 && !filter_refuses(f, phi, theta);",
        "}",
        "/* The restoration phase looks for a point near the current one that violates the equalities */",
        "/* less, with the Newton system of the optimization; returns why it stopped. */",
        f"static {P}_reason restoration_solve({P}_state *s, const filter_state *outer,",
        "    double outer_mu, double theta0, double mu, int max_iter, int *steps)",
        "{",
        f"  const double mu_min={n(options.gap_tolerance)}/{count}.0/2.0;",
        "  double add_eye_u=0.0, add_eye_eq=0.0, alpha, dual, error, violation, gap, ineq, least;",
        f"  {P}_reason reason={P}_SUCCESS;",
        "  filter_state f;",
        "  int iteration=0;",
        "  filter_start(&f, 0);",
        f"  set_scalar({P}__set_add_eye_u, s, {initial});",
        f"  set_scalar({P}__set_add_eye_eq, s, {initial});",
        *(
            [f"  set_scalar({P}__set_add_eye_ineq, s, 0.0);"]
            if checks_signs and n_inequalities
            else []
        ),
        f"  {function('_init_primal')}(s);",
        "  *steps=0;",
        (
            f"  if (!(get_scalar({function('_get_min_inequality_unscaled')}, s) > 0)) "
            f"return {P}_VIOLATED_INEQUALITIES;"
        ),
        f"  set_scalar({function('_set_mu')}, s, mu);",
        f"  {function('_init_dual_inequalities')}(s);",
        "  start_dual_equalities(s);",
        "  for (;;) {",
        "    iteration++;",
        "    if (iteration > 1 && restoration_accepted(s, outer, outer_mu, theta0)) break;",
        f"    if (iteration > max_iter) {{ reason={P}_MAX_ITERATIONS; break; }}",
        f"    error=get_scalar({function('_get_norminf_gradient')}, s);",
        f"    if (isnan(error)) {{ reason={P}_NAN; break; }}",
        f"    violation=get_scalar({function('_get_norminf_equalities')}, s);",
        f"    {function('_get_gap_min_inequality_min_dual')}(s, &gap, &ineq, &least);",
        (
            '    PRINT3("  restoration %4d: |grad| %8.1e |eq| %8.1e gap %8.1e l(mu) %6.1f\\n", '
            "iteration, error, violation, gap, log10(mu));"
        ),
        f"    if (ineq <= 0) {{ reason={P}_VIOLATED_INEQUALITIES; break; }}",
        f"    if (least <= 0) {{ reason={P}_NEGATIVE_DUAL; break; }}",
        (
            f"    if (error <= {n(options.gradient_tolerance)} && gap <= {n(options.gap_tolerance)} "
            f"&& violation <= {n(options.equalities_tolerance)} && {small}) break;"
        ),
        "    mu=restoration_next_mu(s, &f, mu, mu_min);",
        f"    {function('_reset_equality_shift')}(s);",
        f"    inertia_refinement(s, mu, &add_eye_u, &add_eye_eq{floor});",
        "    alpha=restoration_search(s, &f, mu, 0, &dual);",
        f"    if (isnan(alpha)) {{ reason={P}_NAN; break; }}",
        f"    set_scalar({P}__set_alpha_dual_equalities, s, alpha);",
        f"    set_scalar({P}__set_alpha_dual_inequalities, s, dual);",
        f"    {function('_update_primal_dual')}(s);",
        f"    {function('_safeguard_duals')}(s);",
        "  }",
        "  *steps=iteration-1;",
        "  return reason;",
        "}",
        "/* runs the restoration phase when the violation is worth reducing; returns its outcome */",
        f"static int restore({P}_state *s, filter_state *f, double mu, double phi0, double theta0,",
        "                   int max_iter)",
        "{",
        "  int outcome=RESTORATION_ACCEPTED;",
        "  double violation;",
        f"  {P}_reason reason;",
        "  if (!f->restores || max_iter < 1) return RESTORATION_NONE;",
        f"  violation=get_scalar({P}__get_norminf_equalities, s);",
        f"  if (violation <= {n(options.equalities_tolerance)}) return RESTORATION_NONE;",
        "  filter_add(f, phi0, theta0);",
        (
            f"  set_scalar({function('_set_mu')}, s, "
            f"{'mu' if n_inequalities else n(MU_WITHOUT_INEQUALITIES)});"
        ),
        f"  {function('_begin')}(s);",
        "  reason=restoration_solve(s, f, mu, theta0, tc_max(mu, violation), max_iter,",
        "                           &f->restoration_steps);",
        "  if (!restoration_accepted(s, f, mu, theta0)) {",
        "    double cost, logarithms, theta, smallest;",
        f"    {P}__get_merit(s, &cost, &logarithms, &theta, &smallest);",
        f"    if (reason == {P}_SUCCESS) {{",
        f"      if (theta <= {n(KAPPA_RESTORATION)}*theta0) f->count=0;   /* only the filter refuses */",
        "      else outcome=RESTORATION_INFEASIBLE;",
        "    } else {",
        "      outcome=RESTORATION_FAILED;",
        "      f->restores=0;",
        f"      {function('_return_to_reference')}(s);",
        "    }",
        "  }",
        f"  {function('_end')}(s);",
        *(
            [f"  set_scalar({P}__set_mu, s, mu);", f"  {P}__init_dual_inequalities(s);"]
            if n_inequalities
            else []
        ),
        "  start_dual_equalities(s);",
        "  return outcome;",
        "}",
    ]


def filter_functions(P: str, options: OptimizeOptions, sizes: tuple[int, int, int]) -> list[str]:
    """The C functions of ``line_search="filter"``, which the loop calls: ``search``, ``next_mu``
    (with inequalities) and ``start_dual_equalities`` (with equalities).

    Args:
        P (str): prefix of the computation's C names.
        options (OptimizeOptions): the options.
        sizes (tuple[int, int, int]): numbers of variables, equalities and inequalities.

    Returns:
        list[str]: the lines.
    """
    lines = _shared_lines(P)
    if sizes[1]:
        lines += _start_dual_equalities(P)
        lines += _phase_lines(P, options, sizes, restoration=True)
        lines += _restoration_lines(P, options, sizes)
    return [*lines, *_phase_lines(P, options, sizes, restoration=False), ""]
