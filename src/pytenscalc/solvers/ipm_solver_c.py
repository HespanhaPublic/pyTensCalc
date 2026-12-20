"""Loop of the interior-point methods in C: a translation of :func:`ipm_solve`, generated with the
computation, so that the C backend's solver is one standalone C function.

:func:`generate_ipm_loop` writes ``int <prefix>_solve(<prefix>_state *s, double mu0, int max_iter,
..., int *iterations)``, which returns the status (:class:`Status`) and the number of Newton steps.
The sizes and the options are fixed at generation, so the branches that do not apply are left out.
The arithmetic is the Python loop's, operation by operation (``tc_min``/``tc_max`` follow Python's
``min``/``max``), so both loops on the same generated computation take the same steps.

The loop prints nothing unless compiled with ``-D<PREFIX>_VERBOSE=<level>`` (the levels of
``verbose_level``); :func:`make_c_solve` compiles the library with the options' level.

Compiled with ``-D<PREFIX>_ITERATION_TIMES`` (for example through the option ``c_flags``), the loop
also records the time at its start, at the start of each iteration and at its end, and the library
exports ``int <prefix>_iteration_times(double *times, int size)``, which copies at most ``size`` of
the times of the last solve (seconds, from an arbitrary origin) and returns their number: a
diagnostic of the time of each Newton step (:func:`iteration_times`), shared by the instances of
the library.
"""

from __future__ import annotations

import ctypes
import time
from typing import Any

from ..codegen.backends.c.c_backend import _number
from .ipm_solver import (
    ADD_EYE_DEFAULT,
    ADD_EYE_EQ_MAX,
    ADD_EYE_MIN,
    ADD_EYE_U_MAX,
    EQUILIBRIUM_ADD_EYE_MAX,
    EQUILIBRIUM_MAX_DIRECTION_ERROR,
    MAX_DIRECTION_ERROR,
    MINMAX_INERTIA_TRIES,
    STEP_BACK,
    VARIANTS,
    WRONG_INERTIA_HINT,
    SolveResult,
    Status,
    add_eye_values,
)
from .options import OptimizeOptions


def _add_eye_arguments(variant: str, options: OptimizeOptions) -> list[str]:
    """Names of the arguments of ``solve`` with the initial multiples of the identity."""
    if not options.add_eye_to_hessian:
        return []
    if variant == "minmax":
        return ["add_eye_u0", "add_eye_d0", "add_eye_eq0"]
    return ["add_eye_u0", "add_eye_eq0"]


def solve_signature(prefix: str, variant: str, options: OptimizeOptions) -> str:
    """C signature of ``<prefix>_solve``."""
    arguments = "".join(f", double {name}" for name in _add_eye_arguments(variant, options))
    return (
        f"int {prefix}_solve({prefix}_state *s, double mu0, int max_iter{arguments}, "
        "int *iterations)"
    )


def generate_ipm_loop(
    prefix: str,
    variant: str,
    options: OptimizeOptions,
    sizes: tuple[int, int, int],
    inertia_desired: tuple[int, int] | None = None,
) -> tuple[str, str]:
    """C code of the interior-point loop (:func:`ipm_solve`) for a generated computation.

    Args:
        prefix (str): prefix of the computation's C names (its class name).
        variant (str): ``"optimize"``, ``"equilibrium"`` or ``"minmax"``.
        options (OptimizeOptions): the options used to generate the computation.
        sizes (tuple[int, int, int]): numbers of primal variables, equality constraints and
            inequality constraints (``nU``, ``nG``, ``nF``).
        inertia_desired (tuple[int, int] | None): for a min-max, the numbers of positive
            eigenvalues of the Newton matrix and of negative ones of the maximizer's block; for an
            optimization with matrix inequalities (which ``nF`` counts, ``n`` for an ``n`` by
            ``n`` matrix, but the Newton matrix does not), those of the Newton matrix; ``None``
            for ``(nU, nF + nG)``.

    Returns:
        tuple[str, str]: the source of the loop (for ``generate_c``'s ``extra_source``) and its
        documented prototype (for ``extra_header``).
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS} (not {variant!r})")
    equilibrium = variant == "equilibrium"
    minmax = variant == "minmax"
    nU, nG, nF = sizes
    set_add_eye = options.add_eye_to_hessian
    adjust_add_eye = set_add_eye and options.adjust_add_eye_to_hessian
    use_inertia = options.use_inertia
    tolerance_d = getattr(options, "add_eye_to_hessian_d_tolerance", float("inf"))
    positive_desired, negative_desired = inertia_desired or (nU, nF + nG)
    P = prefix
    V = f"{prefix.upper()}_VERBOSE"
    T = f"{prefix.upper()}_ITERATION_TIMES"
    n = _number
    alpha_min = n(options.alpha_min)
    alpha_max = n(options.alpha_max)

    def call(name: str, *arguments: str) -> str:
        return f"{P}_{name}(s{''.join(', ' + a for a in arguments)});"

    def set_(name: str, value: str) -> str:
        return f"set_scalar({P}_{name}, s, {value});"

    def get(name: str) -> str:
        return f"get_scalar({P}_{name}, s)"

    lines: list[str] = [
        f"#ifndef {V}",
        f"#define {V} 0",
        "#endif",
        f"#if {V} >= 2",
        "#include <stdio.h>",
        "#define PRINT2(...) printf(__VA_ARGS__)",
        "#else",
        "#define PRINT2(...) ((void)0)",
        "#endif",
        f"#if {V} >= 3",
        "#define PRINT3(...) printf(__VA_ARGS__)",
        "#else",
        "#define PRINT3(...) ((void)0)",
        "#endif",
        f"#ifdef {T}",
        "#include <time.h>",
        "#define TC_STAMPS_MAX 1024",
        f"static double {P}_stamps[TC_STAMPS_MAX];",
        f"static int {P}_stamp_count=0;",
        "static void tc_stamp(void)",
        "{",
        "#if defined(__APPLE__)",  # CLOCK_MONOTONIC counts whole microseconds on macOS
        "  double now = 1e-9 * (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW);",
        "#else",
        "  struct timespec t;",
        "#if defined(_WIN32)",
        "  timespec_get(&t, TIME_UTC);",
        "#else",
        "  clock_gettime(CLOCK_MONOTONIC, &t);",
        "#endif",
        "  double now = (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;",
        "#endif",
        f"  if ({P}_stamp_count < TC_STAMPS_MAX) {P}_stamps[{P}_stamp_count++] = now;",
        "}",
        f"TC_EXPORT int {P}_iteration_times(double *times, int size)",
        "{",
        f"  for (int k=0; k<size && k<{P}_stamp_count; k++) times[k]={P}_stamps[k];",
        f"  return {P}_stamp_count;",
        "}",
        "#define STAMP() tc_stamp()",
        f"#define RESET_STAMPS() ({P}_stamp_count=0)",
        "#else",
        "#define STAMP() ((void)0)",
        "#define RESET_STAMPS() ((void)0)",
        "#endif",
        "",
        "/* min and max as Python's: the first argument unless the second is smaller (larger) */",
        "static double tc_min(double a, double b) { return b < a ? b : a; }",
        "static double tc_max(double a, double b) { return b > a ? b : a; }",
        f"static void set_scalar(void (*f)({P}_state *, const double *), {P}_state *s, double v)",
        "{",
        "  f(s, &v);",
        "}",
        f"static double get_scalar(void (*f)({P}_state *, double *), {P}_state *s)",
        "{",
        "  double v;",
        "  f(s, &v);",
        "  return v;",
        "}",
        "",
        f"TC_EXPORT {solve_signature(prefix, variant, options)}",
        "{",
        "  double add_eye_u=NAN, add_eye_d=NAN, add_eye_eq=NAN;",
        "  int update_add_eye_u=0, update_add_eye_d=0, update_add_eye_eq=0;",
        "  double mu=mu0, mu_min=0.0, desired_gap=NAN;",
        "  double alpha_primal=0.0, alpha_dual_eq=0.0, alpha_dual_ineq=0.0, alpha_largest=NAN;",
        "  double norminf_grad=NAN, norminf_eq=NAN, gap=NAN, ineq=NAN, ineq1=NAN, dual=NAN;",
        "  double direction_error=NAN, curvature=NAN, first=NAN, second=NAN;",
        "  double factor_u=0.0, factor_eq=0.0;",
        "  int status=0, iteration=0, tries=0, change=0, positive=-1, negative=-1;",
        "  int small_grad=0, small_eq=0, violated=0;",
        "  (void)add_eye_d; (void)update_add_eye_d; (void)update_add_eye_eq;",
        "  (void)update_add_eye_u; (void)mu_min; (void)alpha_largest; (void)norminf_eq;",
        "  (void)gap; (void)ineq; (void)ineq1; (void)dual; (void)direction_error;",
        "  (void)curvature; (void)first; (void)second; (void)factor_u; (void)factor_eq;",
        "  (void)tries; (void)change; (void)positive; (void)negative; (void)small_grad;",
        "  (void)small_eq; (void)tc_min; (void)tc_max; (void)set_scalar;",
        "  RESET_STAMPS();",
        "  STAMP();",
        "",
    ]
    if equilibrium:
        # the Newton direction, refined only while its residual is large
        index = lines.index(f"TC_EXPORT {solve_signature(prefix, variant, options)}")
        helper = [
            f"static void compute_direction({P}_state *s)",
            "{",
            f"  {P}__compute_direction(s);",
        ]
        if options.refines_direction:
            error = f"get_scalar({P}__get_relative_direction_error, s)"
            tolerance = n(options.lu_refinement_tolerance)
            helper += [
                f"  for (int k=0; k<{options.lu_refinement_steps}; k++) {{",
                f"    if ({error} <= {tolerance}) break;",
                f"    {P}__refine_direction(s);",
                "  }",
            ]
        helper += ["}", ""]
        lines[index:index] = helper
    body: list[str] = []
    w = body.append

    if set_add_eye:
        w("add_eye_u=add_eye_u0;")
        w("add_eye_eq=add_eye_eq0;")
        if minmax:
            w("add_eye_d=add_eye_d0;")
            w(set_("_set_add_eye_d", "add_eye_d"))
        w(set_("_set_add_eye_u", "add_eye_u"))
        w(set_("_set_add_eye_eq", "add_eye_eq"))

    w("/* primal variables and scaling */")
    w(call("_init_primal"))
    if nF > 0:
        # a start outside the inequalities or on their boundary stops at once, before the scaling
        # and the dual start divide by the inequalities
        w(f"violated=!({get('_get_min_inequality_unscaled')} > 0);")
    w(f"desired_gap={n(options.desired_duality_gap)};")
    if options.scale_cost:
        w(call("_scale_cost"))
        w(f"desired_gap={get('_get_scale_cost')}*{n(options.desired_duality_gap)};")
    if nF > 0:
        if options.scale_inequalities:
            w("if (!violated) " + call("_scale_inequalities"))
        w(set_("_set_mu", "mu"))
        w(f"mu_min=desired_gap/{nF}.0/2.0;")

    w("/* dual variables */")
    w("if (!violated) {")
    if nF > 0:
        w(call("_init_dual_inequalities"))
    if nG > 0:
        w(
            call(
                "_init_dual_equalities"
                if equilibrium or minmax
                else "_init_dual_equalities_least_squares"
            )
        )
    w("}")

    w(
        f'PRINT2("{P}_solve (coupled_alphas={options.coupled_alphas:d}, '
        f"add_eye_to_hessian={set_add_eye:d}, adjust={options.adjust_add_eye_to_hessian:d}, "
        f"use_inertia={use_inertia:d}): {nU} primal variables, {nG} equality constraints, "
        f'{nF} inequality constraints\\n");'
    )
    w('PRINT3("Iter       cost   |grad|    |eq|   ineq.    dual     gap  l(mu)  l(Hp)  l(H=)\\n");')

    w("if (violated) {")
    w('PRINT2("  -> (primal) variables violate constraints at the start\\n");')
    w("status=1;")
    w("iteration=1;")
    w("} else for (;;) {")
    w("iteration++;")
    w("STAMP();")
    w('PRINT3("%4d:", iteration);')
    w("/* exit conditions */")
    w("if (iteration > max_iter) {")
    w('PRINT3("maximum # iterations (%d) reached.\\n", max_iter);')
    w("status=8;")
    w("break;")
    w("}")
    w(f"#if {V} >= 3")
    if equilibrium:
        w(call("_get_costs", "&first", "&second"))
        w('PRINT3("%11.3e%11.3e", first, second);')
    else:
        w('PRINT3("%11.3e", ' + get("_get_cost") + ");")
    w("#endif")
    w(f"norminf_grad={get('_get_norminf_gradient')};")
    w('PRINT3("%8.1e", norminf_grad);')
    w("if (isnan(norminf_grad)) {")
    w('PRINT2("  -> failed to invert hessian\\n");')
    w("status=4;")
    w("break;")
    w("}")
    if nG > 0:
        w(f"norminf_eq={get('_get_norminf_equalities')};")
        w('PRINT3("%8.1e", norminf_eq);')
    else:
        w('PRINT3("  -eq-  ");')
    if nF > 0:
        w(call("_get_gap_min_inequality_min_dual", "&gap", "&ineq", "&dual"))
        w('PRINT3("%8.1e%8.1e%8.1e", ineq, dual, gap);')
        w("if (ineq <= 0) {")
        w('PRINT2("  -> (primal) variables violate constraints\\n");')
        w("status=1;")
        w("break;")
        w("}")
        w("if (dual <= 0) {")
        w('PRINT2("  -> negative value for dual variables\\n");')
        w("status=2;")
        w("break;")
        w("}")
    else:
        w('PRINT3(" -ineq-  -dual-   -gap- ");')
    conditions = [f"norminf_grad <= {n(options.grad_tolerance)}"]
    if nF > 0:
        conditions.append("gap <= desired_gap")
    if nG > 0:
        conditions.append(f"norminf_eq <= {n(options.equal_tolerance)}")
    if adjust_add_eye:
        conditions.append(f"add_eye_u <= {n(options.add_eye_to_hessian_tolerance)}")
        if minmax:
            conditions.append(f"add_eye_d <= {n(tolerance_d)}")
    w(f"if ({' && '.join(conditions)}) {{")
    w('PRINT2("  -> clean exit\\n");')
    w("status=0;")
    w("break;")
    w("}")
    w('PRINT3("%6.1f", log10(mu));' if nF > 0 else 'PRINT3(" -mu- ");')

    w("/* adjust the multiples of the identity added to the Hessian */")
    if adjust_add_eye and minmax:
        for which in ("u", "d", "eq"):
            w(f"if (update_add_eye_{which}) {{")
            w(set_(f"_set_add_eye_{which}", f"add_eye_{which}"))
            w(f"update_add_eye_{which}=0;")
            w("}")
        w(f"for (tries=0; tries<{MINMAX_INERTIA_TRIES}; tries++) {{")
        w(f"direction_error={get('_get_direction_error')};")
        w(call("_get_hessian_d_inertia", "&first", "&second"))
        w("negative=(int)second;")
        w(call("_get_hessian_inertia", "&first", "&second"))
        w("positive=(int)first;")
        w(
            f"if (positive == {positive_desired} && negative == {negative_desired} "
            f"&& direction_error <= {n(MAX_DIRECTION_ERROR)}) {{"
        )
        for which in ("eq", "u", "d"):
            w(f"add_eye_{which}=tc_max(0.75*add_eye_{which}, {n(ADD_EYE_MIN)});")
        w("update_add_eye_u=update_add_eye_d=update_add_eye_eq=1;")
        w("break;")
        w("}")
        w("change=0;")
        for which, condition, maximum in (
            ("u", f"positive < {positive_desired}", ADD_EYE_U_MAX),
            ("d", f"negative < {negative_desired}", ADD_EYE_U_MAX),
            ("eq", f"direction_error > {n(MAX_DIRECTION_ERROR)}", ADD_EYE_EQ_MAX),
        ):
            w(f"if ({condition} && add_eye_{which} < {n(maximum)}) {{")
            w(f"add_eye_{which}=tc_min(10*add_eye_{which}, {n(maximum)});")
            w(set_(f"_set_add_eye_{which}", f"add_eye_{which}"))
            w("change=1;")
            w("}")
        w("if (!change) break;")
        w("}")
        w('PRINT3("%6.1f%6.1f%6.1f", log10(add_eye_u), log10(add_eye_d), log10(add_eye_eq));')
    elif adjust_add_eye and equilibrium:
        w("if (update_add_eye_eq) {")
        w(set_("_set_add_eye_eq", "add_eye_eq"))
        w("update_add_eye_eq=0;")
        w("}")
        w("compute_direction(s);")
        w(f"direction_error={get('_get_direction_error')};")
        w(f"if (direction_error < {n(EQUILIBRIUM_MAX_DIRECTION_ERROR)}) {{")
        w(f"if (add_eye_eq > {n(ADD_EYE_MIN)}) {{")
        w(f"add_eye_eq=tc_max(0.75*add_eye_eq, {n(ADD_EYE_MIN)});")
        w("update_add_eye_eq=1;")
        w("}")
        w("} else {")
        w("for (tries=0; tries<20; tries++) {")
        w(
            f"if (direction_error < {n(EQUILIBRIUM_MAX_DIRECTION_ERROR)} "
            f"|| add_eye_eq >= {n(EQUILIBRIUM_ADD_EYE_MAX)}) break;"
        )
        w(
            f"add_eye_eq=tc_min(2*tc_max(add_eye_eq, {n(ADD_EYE_MIN)}), "
            f"{n(EQUILIBRIUM_ADD_EYE_MAX)});"
        )
        w(set_("_set_add_eye_eq", "add_eye_eq"))
        w("compute_direction(s);")
        w(f"direction_error={get('_get_direction_error')};")
        w("}")
        w("}")
        w('PRINT3("%6.1f%6.1f", log10(add_eye_u), log10(add_eye_eq));')
    elif adjust_add_eye:
        for which in ("u", "eq"):
            w(f"if (update_add_eye_{which}) {{")
            w(set_(f"_set_add_eye_{which}", f"add_eye_{which}"))
            w(f"update_add_eye_{which}=0;")
            w("}")
        w(f"curvature={get('_get_curvature')};")
        w("positive=negative=-1;")
        if use_inertia:
            w("if (curvature <= 0) {")
            w(call("_get_hessian_inertia", "&first", "&second"))
            w("positive=(int)first;")
            w("negative=(int)second;")
            w("}")
        w(f"direction_error={get('_get_direction_error')};")
        inertia_ok = (
            f" || (positive == {positive_desired} && negative == {negative_desired})"
            if use_inertia
            else ""
        )
        w(f"if (curvature > 0{inertia_ok}) {{")
        error = n(MAX_DIRECTION_ERROR)
        for which in ("u", "eq"):
            w(f"if (add_eye_{which} > {n(ADD_EYE_MIN)} && direction_error < {error}) {{")
            w(f"add_eye_{which}=tc_max(0.75*add_eye_{which}, {n(ADD_EYE_MIN)});")
            w(f"update_add_eye_{which}=1;")
            w("}")
        for which, maximum in (("u", ADD_EYE_U_MAX), ("eq", ADD_EYE_EQ_MAX)):
            w(f"if (add_eye_{which} < {n(maximum)} && direction_error > {error}) {{")
            w(f"add_eye_{which}=tc_min(10*add_eye_{which}, {n(maximum)});")
            w(f"update_add_eye_{which}=1;")
            w("}")
        w("} else if (curvature < 0) {")
        w("/* factors by which to grow the multiples */")
        w("factor_u=factor_eq=0.0;")
        if not use_inertia:
            w("factor_u=10.0;")
            w("factor_eq=10.0;")
        else:
            w(f"if (positive < {positive_desired}) {{")
            w("factor_u=10.0;")
            w("factor_eq=2.0;")
            w(f"}} else if (negative < {negative_desired}) {{")
            w("factor_u=2.0;")
            w("factor_eq=10.0;")
            w("}")
        w("if (factor_u > 0) {")
        for which, factor, maximum in (
            ("u", "factor_u", ADD_EYE_U_MAX),
            ("eq", "factor_eq", ADD_EYE_EQ_MAX),
        ):
            w(f"if (add_eye_{which} < {n(maximum)}) {{")
            w(
                f"add_eye_{which}=tc_min({factor}*tc_max(add_eye_{which}, {n(ADD_EYE_MIN)}), "
                f"{n(maximum)});"
            )
            w(set_(f"_set_add_eye_{which}", f"add_eye_{which}"))
            w("}")
        w("}")
        w("}")
        w('PRINT3("%6.1f%6.1f", log10(add_eye_u), log10(add_eye_eq));')
    elif set_add_eye:
        w('PRINT3("%6.1f%6.1f", log10(add_eye_u), log10(add_eye_eq));')

    affine = nF > 0 and not options.skip_affine
    if equilibrium and not adjust_add_eye and not affine:
        w("compute_direction(s);")
    if nF == 0:
        w(set_("_set_alpha_primal", alpha_max))
        if nG > 0:
            w(set_("_set_alpha_dual_equalities", alpha_max))
        w(f'PRINT3("%8.1e", {alpha_max});')
        w(call("_update_primal_dual"))
    else:
        set_alpha = set_("_set_alpha_primal", "alpha_primal")
        if affine:
            w("/* line search along the affine direction */")
            min_affine = f"{get('_get_min_inequality_affine')};"
            w(call("_get_max_alphas_affine", "&alpha_primal", "&alpha_dual_ineq"))
            w(f"alpha_largest=tc_min(tc_min({alpha_max}, alpha_primal), alpha_dual_ineq);")
            w(f"if (alpha_largest >= {alpha_min}) {{")
            w("alpha_primal=alpha_largest;")
            w(set_alpha)
            w(f"ineq={min_affine}")
            w("if (ineq < 0) {")
            w(f"alpha_primal={alpha_min};")
            w(set_alpha)
            w(f"ineq={min_affine}")
            w("if (ineq > 0) {")
            w("alpha_primal=alpha_largest*0.95;")
            w(f"while (alpha_primal >= {alpha_min}) {{")
            w(set_alpha)
            w(f"ineq={min_affine}")
            w("if (ineq >= 0) break;")
            w("alpha_primal=alpha_primal/2;")
            w("}")
            w(f"if (alpha_primal < {alpha_min}) {{")
            w("alpha_primal=0.0;")
            w(set_alpha)
            w("}")
            w("} else {")
            w("alpha_primal=0.0;")
            w(set_alpha)
            w("}")
            w("}")
            w("} else {")
            w("alpha_primal=0.0;")
            w(set_alpha)
            w("}")
            w(set_("_set_alpha_dual_inequalities", "alpha_primal"))
            w('PRINT3("%8.1e", alpha_primal);')
            w("/* barrier parameter from the gap after the affine step */")
            if nG > 0:
                w(
                    f"small_eq=norminf_eq <= 1e-3 || "
                    f"norminf_eq <= {n(1e2 * options.equal_tolerance)};"
                )
            else:
                w("small_eq=1;")
            w(f"if (alpha_primal > {n(options.alpha_max / 2)} && small_eq) {{")
            w(f"first=tc_min(tc_max({get('_get_rho')}, 0.0), 1.0);")
            w("first=" + "*".join(["first"] * options.delta) + ";")
            w('PRINT3("%8.1e", first);')
            w(f"mu=tc_max(first*gap/{nF}.0, mu_min);")
            w(set_("_set_mu", "mu"))
            w("} else {")
            w('PRINT3(" -sigm- ");')
            w("}")
            if equilibrium:
                w("compute_direction(s);")
        w("/* line search */")
        min_inequality = f"{get('_get_min_inequality')};"
        w(call("_get_max_alphas", "&alpha_primal", "&alpha_dual_ineq"))
        if options.coupled_alphas:
            w("if (alpha_dual_ineq < alpha_primal) alpha_primal=alpha_dual_ineq;")
        w(f"alpha_primal={n(STEP_BACK)}*alpha_primal;")
        w(f"alpha_largest=tc_min(alpha_primal, {alpha_max});")
        w(f"if (alpha_largest >= {alpha_min}) {{")
        w(f"alpha_primal=alpha_largest/{n(STEP_BACK)};")
        w(set_alpha)
        w(f"ineq={min_inequality}")
        w("if (isnan(ineq)) {")
        w("status=4;")
        w("break;")
        w("}")
        w("ineq1=NAN;")
        w("if (ineq > 0) {")
        w(f"alpha_primal={n(STEP_BACK)}*alpha_primal;")
        w(set_alpha)
        w(f"ineq1={min_inequality}")
        w("}")
        w("if (ineq <= 0 || ineq1 <= ineq/10) {")
        w(f"alpha_primal={alpha_min}/{n(STEP_BACK)};")
        w(set_alpha)
        w(f"ineq={min_inequality}")
        w("if (ineq > 0) {")
        w("alpha_primal=alpha_largest*0.95;")
        w(f"while (alpha_primal >= {alpha_min}) {{")
        w(set_alpha)
        w(f"ineq={min_inequality}")
        w("if (ineq > 0) {")
        w(f"alpha_primal={n(STEP_BACK)}*alpha_primal;")
        w(set_alpha)
        w(f"ineq1={min_inequality}")
        w("if (ineq1 > ineq/10) break;")
        w("}")
        w("alpha_primal=alpha_primal/2;")
        w("}")
        w(f"if (alpha_primal < {alpha_min}) {{")
        w("alpha_primal=0.0;")
        w(set_alpha)
        w("}")
        w("} else {")
        w("alpha_primal=0.0;")
        w(set_alpha)
        w("}")
        w("}")
        w("} else {")
        w("alpha_primal=0.0;")
        w(set_alpha)
        w("}")
        if options.coupled_alphas:
            w("alpha_dual_eq=alpha_dual_ineq=alpha_primal;")
        else:
            w(f"alpha_dual_ineq=tc_min({n(STEP_BACK)}*alpha_dual_ineq, {alpha_max});")
            w(f"alpha_dual_eq={alpha_max if equilibrium else 'alpha_dual_ineq'};")
        if nG > 0:
            w(set_("_set_alpha_dual_equalities", "alpha_dual_eq"))
        w(set_("_set_alpha_dual_inequalities", "alpha_dual_ineq"))
        w(call("_update_primal_dual"))
        w('PRINT3("%8.1e%8.1e%8.1e", alpha_primal, alpha_dual_ineq, alpha_dual_eq);')

        if not affine:
            # with the affine step, mu was set from sigma before the line search
            small_grad = max(1e-4 if variant == "optimize" else 1e-3, options.grad_tolerance)
            w("/* update of the barrier parameter (skipAffine) */")
            w(f"small_grad=norminf_grad <= {n(small_grad)};")
            if nG > 0:
                w(f"small_eq=norminf_eq <= {n(max(1e-5, options.equal_tolerance))};")
            else:
                w("small_eq=1;")
            w(f"if (alpha_primal > {n(options.alpha_max / 2)} && small_grad && small_eq) {{")
            w(f"mu=tc_max(mu_min, tc_min({n(options.mu_factor_aggressive)}*mu, pow(mu, 1.5)));")
            w(set_("_set_mu", "mu"))
            w('PRINT3(" * ");')
            w("} else {")
            w("if (alpha_primal < 0.1) {")
            w("mu=tc_min(mu0, 1.1*mu);")
            w(set_("_set_mu", "mu"))
            w(call("_init_dual_inequalities"))
            w('PRINT3("^");')
            w("} else if (" + ("1" if equilibrium else "alpha_primal > 0.99 && small_eq") + ") {")
            w(f"mu=tc_max(mu*{n(options.mu_factor_conservative)}, mu_min);")
            w(set_("_set_mu", "mu"))
            w('PRINT3("v");')
            w("} else {")
            w('PRINT3("=");')
            w("}")
            w("PRINT3(\"%c%c\", small_grad ? 'g' : ' ', small_eq ? 'e' : ' ');")
            w("}")
        w(
            f"if (alpha_primal < {alpha_min} && alpha_dual_ineq < {alpha_min} "
            f"&& alpha_dual_eq < {alpha_min}) {{"
        )
        w(f"mu=tc_max(mu/{n(options.mu_factor_conservative)}, mu_min);")
        w(set_("_set_mu", "mu"))
        w("}")
    w('PRINT3("\\n");')
    w("}")

    if options.check_inertia and not equilibrium:
        w("/* a stationary point is a local solution only with its inertia (not in TensCalc) */")
        w(f"if (status == 0 && {get('_get_wrong_inertia')} > 0) {{")
        w('PRINT2("  -> wrong inertia: a stationary point, not a local solution\\n");')
        w(f'PRINT2("     ({WRONG_INERTIA_HINT})\\n");')
        w("status=4096;")
        w("}")
    w("/* the loop stops at the start of an iteration, or inside it before the step */")
    w("if (status == 8) {")
    w(f"norminf_grad={get('_get_norminf_gradient')};")
    w(f"if (norminf_grad > {n(options.grad_tolerance)}) status|=16;")
    if nG > 0:
        w(f"norminf_eq={get('_get_norminf_equalities')};")
        w(f"if (norminf_eq > {n(options.equal_tolerance)}) status|=32;")
    if nF > 0:
        w(call("_get_gap_min_inequality_min_dual", "&gap", "&ineq", "&dual"))
        w("if (gap > desired_gap) status|=64;")
        w("if (mu > mu_min) status|=128;")
        w("alpha_largest=tc_max(tc_max(alpha_primal, alpha_dual_ineq), alpha_dual_eq);")
        w(f"if (alpha_largest <= {alpha_min}) status|=1792;")
        w("else if (alpha_largest <= 0.1) status|=1536;")
        w("else if (alpha_largest <= 0.5) status|=1024;")
    if not equilibrium and adjust_add_eye:
        condition = f"add_eye_u > {n(options.add_eye_to_hessian_tolerance)}"
        if minmax:
            condition += f" || add_eye_d > {n(tolerance_d)}"
        w(f"if ({condition}) status|=2048;")
    w("}")
    w(f"#if {V} >= 2")
    if equilibrium:
        w(call("_get_costs", "&first", "&second"))
        cost_format, costs = "%.6e, %.6e", "first, second"
    else:
        w(f"first={get('_get_cost')};")
        cost_format, costs = "%.6e", "first"
    w(
        f'PRINT2("%4d iterations, status %d, cost {cost_format}, |grad| %.1e\\n", iteration-1, '
        f"status, {costs}, norminf_grad);"
    )
    w("fflush(stdout);")
    w("#endif")
    w("STAMP();")
    w("*iterations=iteration-1;")
    w("return status;")

    # indent the body by its braces
    depth = 1
    for line in body:
        if line.startswith("#"):
            lines.append(line)
            continue
        if line.startswith("}"):
            depth -= 1
        lines.append("  " * depth + line)
        if line.endswith("{"):
            depth += 1
    lines.append("}")
    prototype = (
        f"/* Interior-point solver ({variant}): solves from the values set for the parameters and\n"
        f"   the primal variables; returns the status (0 on success) and sets *iterations to the\n"
        f"   number of Newton steps. */\nTC_EXPORT {solve_signature(prefix, variant, options)};"
    )
    return "\n".join(lines) + "\n", prototype


def make_c_solve(library: ctypes.CDLL, prefix: str, variant: str, options: OptimizeOptions) -> Any:
    """Method ``_solve_c(self, mu0, max_iter, add_eye_to_hessian)`` of a generated class, which
    calls ``<prefix>_solve`` once.

    Args:
        library (ctypes.CDLL): the compiled library.
        prefix (str): prefix of its C names.
        variant (str): the variant of the loop.
        options (OptimizeOptions): the options.

    Returns:
        Any: the method, returning a :class:`SolveResult`.
    """
    c_function = library[f"{prefix}_solve"]
    c_function.restype = ctypes.c_int
    add_eye_count = len(_add_eye_arguments(variant, options))

    def solve_c(
        self: Any,
        mu0: float = 1.0,
        max_iter: int = 200,
        add_eye_to_hessian: float | tuple[float, ...] = ADD_EYE_DEFAULT,
    ) -> SolveResult:
        values = add_eye_values(add_eye_to_hessian)
        if variant != "minmax":
            values = values[:2]
        add_eye = [ctypes.c_double(v) for v in values[:add_eye_count]]
        iterations = ctypes.c_int(0)
        start = time.perf_counter()
        status = c_function(
            self._pointer,
            ctypes.c_double(mu0),
            ctypes.c_int(max_iter),
            *add_eye,
            ctypes.byref(iterations),
        )
        elapsed = time.perf_counter() - start
        return SolveResult(Status(status), iterations.value, elapsed)

    return solve_c


def verbose_flags(prefix: str, options: OptimizeOptions) -> tuple[str, ...]:
    """Compiler flags that make the library print at the options' verbose level."""
    return (f"-D{prefix.upper()}_VERBOSE={options.verbose_level}",)


def iteration_times(solver: Any) -> list[float]:
    """The times of the last solve of a C solver compiled with ``-D<PREFIX>_ITERATION_TIMES``
    (through the option ``c_flags``): its start, the start of each iteration and its end.

    Args:
        solver (Any): an instance of a class generated for the C backend.

    Returns:
        list[float]: the times (seconds, from an arbitrary origin): the start, the start of each
        iteration (the last one only tests the exit conditions) and the end; ``np.diff`` gives
        the initialization, the time of each Newton step and the last test.

    Raises:
        AttributeError: when the library was compiled without the macro.
    """
    function = getattr(solver._library, f"{solver._prefix}_iteration_times")
    function.restype = ctypes.c_int
    count = function(None, ctypes.c_int(0))
    times = (ctypes.c_double * count)()
    function(times, ctypes.c_int(count))
    return list(times)
