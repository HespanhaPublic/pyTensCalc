"""Loop of the interior-point methods in C: a translation of :func:`ipm_solve`, generated with the
computation, so that the C backend's solver is one standalone C function.

:func:`generate_ipm_loop` writes ``int <prefix>_solve(<prefix>_state *s, double mu0, int max_iter,
..., <prefix>_result *result)``, which returns why it stopped and fills the struct
(:mod:`~pytenscalc.solvers.result`).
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
import math
import re
import time
from typing import Any

from ..codegen.backends.c.c_backend import _number
from .filter_search_c import filter_functions
from .ipm_solver import (
    ADD_EYE_DEFAULT,
    ADD_EYE_EQ_MAX,
    ADD_EYE_MIN,
    ADD_EYE_U_MAX,
    AFFINE_BISECTIONS,
    AFFINE_ROUNDING,
    DELTA_F_EXIT,
    DELTA_G_EXIT,
    DELTA_G_FLOOR,
    DELTA_G_GROWTH,
    DELTA_G_MU,
    DELTA_G_TRIES,
    DELTA_U_FIRST_GROWTH,
    DELTA_U_GROWTH,
    DELTA_U_MAX,
    DELTA_U_MIN,
    DELTA_U_SHRINK,
    DELTA_U_START,
    GAP_ROUNDING,
    INERTIA_TRIES,
    MAX_DIRECTION_ERROR,
    MAX_REFINED_ERROR,
    MINMAX_DELTA_FLOOR,
    MINMAX_INERTIA_TRIES,
    MINMAX_SEPARATE_TRIES,
    REPEL_FRACTION,
    REPEL_FRACTION_MIN,
    REPEL_GROWTH,
    STEP_BACK,
    UNCHECKED_INERTIA,
    VARIANTS,
    WRONG_INERTIA_HINT,
    ZERO_PIVOT_TRIES,
    _pivots_desired,
    add_eye_values,
    mu_error_multiple,
    smallest_multiple,
)
from .options import MinmaxOptions, OptimizeOptions, checks_signs_at_exit
from .result import (
    VALUES,
    CResult,
    ExitReason,
    ExitTests,
    SolveResult,
    c_declarations,
    c_reason,
    exit_tests,
    make_result,
)


def _add_eye_arguments(variant: str, options: OptimizeOptions) -> list[str]:
    """Names of the arguments of ``solve`` with the initial multiples of the identity."""
    if not options.adds_multiples:
        return []
    if variant == "minmax":
        return ["add_eye_u0", "add_eye_d0", "add_eye_eq0"]
    return ["add_eye_u0", "add_eye_eq0"]


def solve_signature(prefix: str, variant: str, options: OptimizeOptions) -> str:
    """C signature of ``<prefix>_solve``."""
    arguments = "".join(f", double {name}" for name in _add_eye_arguments(variant, options))
    return (
        f"{prefix}_reason {prefix}_solve({prefix}_state *s, double mu0, int max_iter{arguments}, "
        f"{prefix}_result *result)"
    )


def _exit_inertia_helper(
    P: str, options: OptimizeOptions, desired: tuple[int, ...], inequalities: bool
) -> list[str]:
    """C functions that check the signs of the pivots at a solution
    (:func:`options.checks_signs_at_exit`): translations of :func:`ipm_solver._has_inertia` and
    :func:`ipm_solver._right_inertia_at_exit`.

    Args:
        P (str): prefix of the computation's C names.
        options (OptimizeOptions): the options.
        desired (tuple[int, ...]): the numbers of pivots, as for :func:`_inertia_helpers`.
        inequalities (bool): whether the problem has any.

    Returns:
        list[str]: the lines.
    """
    n = _number
    set_inequalities = f"set_scalar({P}__set_add_eye_ineq, s, "
    attempts = 2 if inequalities else 1  # without and with a multiple of the inequalities
    set_softer = (
        f"    if (k % {len(DELTA_G_EXIT)} == 0) {set_inequalities}"
        f"k ? {n(options.threshold(DELTA_F_EXIT))} : 0.0);"
    )
    multiples = {"u": options.regularization_tolerance}
    block = []
    if isinstance(options, MinmaxOptions):
        multiples["d"] = options.regularization_tolerance_max
        block = [
            f"  if (!((int)positive == {desired[0]} && (int)negative == {desired[1]})) return 0;",
            f"  {P}__get_hessian_d_inertia(s, &positive, &negative);",
        ]
    arguments = "".join(f", double *add_eye_{which}" for which in multiples)
    return [
        "/* whether the pivots have the signs of a local solution, with the multiples set now */",
        f"static int has_inertia({P}_state *s)",
        "{",
        "  double positive, negative;",
        f"  {P}__get_hessian_inertia(s, &positive, &negative);",
        *block,
        f"  return (int)positive == {desired[-2]} && (int)negative == {desired[-1]};",
        "}",
        "/* whether small multiples of the Hessians are enough, but for rounding, at a solution */",
        f"static int right_inertia_at_exit({P}_state *s{arguments})",
        "{",
        f"  const double multiples[]={{{', '.join(n(options.threshold(m)) for m in DELTA_G_EXIT)}}};",
        *(f"  set_scalar({P}__set_add_eye_{which}, s, {n(v)});" for which, v in multiples.items()),
        f"  for (int k=0; k<{attempts * len(DELTA_G_EXIT)}; k++) {{",
        *([set_softer] if inequalities else []),
        f"    set_scalar({P}__set_add_eye_eq, s, multiples[k % {len(DELTA_G_EXIT)}]);",
        "    if (has_inertia(s)) {",
        *(f"      *add_eye_{which}={n(value)};" for which, value in multiples.items()),
        "      return 1;",
        "    }",
        "  }",
        *([f"  {set_inequalities}0.0);"] if inequalities else []),
        "  return 0;",
        "}",
    ]


def _inertia_helpers(
    P: str, options: OptimizeOptions, desired: tuple[int, ...], tests_affine: bool
) -> list[str]:
    """C functions of ``regularization="inertia_refinement"``: translations of
    :func:`ipm_solver._refined_direction` and :func:`ipm_solver._inertia_refinement`.

    Args:
        P (str): prefix of the computation's C names.
        options (OptimizeOptions): the options.
        desired (tuple[int, ...]): the numbers of positive and negative pivots of a minimum; for a
            min-max, those of the Newton matrix and then those of the maximizer's block.
        tests_affine (bool): whether the affine direction tests the accuracy
            (:func:`ipm_solver._tested_direction`).

    Returns:
        list[str]: the lines.
    """
    n = _number
    error = f"get_scalar({P}__get_relative_direction_error, s)"
    largest = n(options.threshold(MAX_REFINED_ERROR))
    # the translation of ipm_solver._tested_direction
    tested = ["    const double error=refined_direction(s);"]
    if tests_affine:
        tested = [
            f"    double error=get_scalar({P}__get_relative_affine_error, s);",
            f"    if (!(error <= {largest})) error=refined_direction(s);",
        ]
    floor = n(options.threshold(DELTA_G_FLOOR))
    minmax = len(desired) == 4
    # the smallest multiples of the Hessians: 0, but in a min-max (ipm_solver.MINMAX_DELTA_FLOOR)
    # and, without the inertia, in a convex problem
    convex = options.skips_inertia
    positive_floor = minmax or convex
    smallest = smallest_multiple(options, minmax)
    kept, none = n(max(DELTA_U_MIN, smallest)), n(smallest)
    floor_argument = floor_value = ""
    if positive_floor and options.scale_cost:  # it depends on the scale of the cost
        kept, none = f"tc_max({n(DELTA_U_MIN)}, smallest)", "smallest"
        floor_argument, floor_value = ", double smallest", ", smallest"
    is_none = f"<= {none}" if positive_floor else "== 0"
    grow_equalities = [
        f"        delta_g*={n(DELTA_G_GROWTH)};",
        f"        set_scalar({P}__set_add_eye_eq, s, delta_g);",
    ]

    def grow_hessian(which: str, count: str) -> list[str]:
        # the translation of ipm_solver._larger_multiple
        last = "last" if which == "u" else "last_d"
        smaller = "smaller" if which == "u" else "smaller_d"
        return [
            f"        if (delta_{which} {is_none}) delta_{which}=tc_max({smaller}, {n(DELTA_U_START)});",
            (
                f"        else delta_{which}*={count} == 1 && {last} {is_none} "
                f"? {n(DELTA_U_FIRST_GROWTH)} : {n(DELTA_U_GROWTH)};"
            ),
            f"        {count}++;",
            f"        set_scalar({P}__set_add_eye_{which}, s, delta_{which});",
        ]

    # an optimization raises the equalities' multiple a few times, then the Hessian's
    few_equalities = [
        f"        if (++growths_g <= {DELTA_G_TRIES}) delta_g*={n(DELTA_G_GROWTH)};",
        "        else {",
        "        delta_g=smallest_g;",
        f"        if (delta_u < {n(DELTA_U_MAX)}) {{",
        *grow_hessian("u", "growths"),
        "        }",
        "        }",
        f"        set_scalar({P}__set_add_eye_eq, s, delta_g);",
    ]
    maximizer: dict[str, list[str]] = {"start": [], "set": [], "test": [], "zero": [], "end": []}
    if minmax:
        maximizer = {
            "start": [
                "  const double last_d=*add_eye_d;",
                f"  const double smaller_d=last_d/{n(DELTA_U_SHRINK)};",
                f"  double delta_d=smaller_d >= {kept} ? smaller_d : {none};",
                "  int growths_d=0, zero_pivots=0;",
            ],
            "set": [f"  set_scalar({P}__set_add_eye_d, s, delta_d);"],
            "test": [
                f"      {P}__get_hessian_d_inertia(s, &positive, &negative);",
                f"      if ((int)negative < {desired[3]} && delta_d < {n(DELTA_U_MAX)}) {{",
                *grow_hessian("d", "growths_d"),
                "        continue;",
                "      }",
                f"      if ((int)positive < {desired[2]} && delta_g < {n(ADD_EYE_EQ_MAX)}) {{",
                *grow_equalities,
                "        continue;",
                "      }",
            ],
            # a zero pivot, and NaN after it: says nothing about the curvature
            "zero": [
                (
                    f"      if (!(positive+negative >= {desired[0] + desired[1]}) "
                    f"&& zero_pivots < {DELTA_G_TRIES}) {{"
                ),
                "        zero_pivots++;",
                *grow_equalities,
                "        continue;",
                "      }",
            ],
            "end": ["  *add_eye_d=delta_d;"],
        }
    inertia = [
        f"    for (int k=0; k<{MINMAX_SEPARATE_TRIES if minmax else INERTIA_TRIES}; k++) {{",
        "      double positive, negative;",
        *maximizer["test"],
        f"      {P}__get_hessian_inertia(s, &positive, &negative);",
        *maximizer["zero"],
        f"      if ((int)positive < {desired[0]} && delta_u < {n(DELTA_U_MAX)}) {{",
        *grow_hessian("u", "growths"),
        f"      }} else if ((int)negative < {desired[1]} && delta_g < {n(ADD_EYE_EQ_MAX)}) {{",
        *(grow_equalities if minmax else few_equalities),
        "      } else break;",
        "    }",
    ]
    # translation of ipm_solver._repel_wrong_inertia; whether the Newton matrix has its number of
    # positive pivots is bit 0 of the result of right_inertia, the maximizer's block enough negative ones bit 1
    repel = [
        f"static int right_inertia({P}_state *s, double delta_u, double delta_d{floor_argument})",
        "{",
        "  double positive, negative;",
        "  int right;",
        f"  set_scalar({P}__set_add_eye_u, s, tc_max(delta_u, {none}));",
        f"  set_scalar({P}__set_add_eye_d, s, tc_max(delta_d, {none}));",
        f"  {P}__get_hessian_inertia(s, &positive, &negative);",
        f"  right=(int)positive == {desired[0]};",
        f"  {P}__get_hessian_d_inertia(s, &positive, &negative);",
        f"  return right+2*((int)negative >= {desired[-1]});",
        "}",
        "/* the minimizer's multiple grows until a wrong stationary point repels the iterates */",
        f"static void repel_wrong_inertia({P}_state *s, double *add_eye_u, double delta_d{floor_argument})",
        "{",
        "  double delta_u=*add_eye_u;",
        f"  if (right_inertia(s, 0.0, 0.0{floor_value}) == 1) {{",
        f"    double fraction={n(REPEL_FRACTION)};",
        f"    while (fraction > {n(REPEL_FRACTION_MIN)}",
        f"           && (right_inertia(s, fraction*delta_u, fraction*delta_d{floor_value}) & 2))",
        f"      fraction*={n(REPEL_FRACTION)};",
        f"    while (delta_u < {n(DELTA_U_MAX)}",
        f"           && (right_inertia(s, fraction*delta_u, fraction*delta_d{floor_value}) & 1))",
        f"      delta_u=tc_max({n(REPEL_GROWTH)}*delta_u, {n(DELTA_U_START)});",
        "  }",
        f"  set_scalar({P}__set_add_eye_u, s, delta_u);",
        f"  set_scalar({P}__set_add_eye_d, s, delta_d);",
        "  refined_direction(s);",
        "  *add_eye_u=delta_u;",
        "}",
    ]
    tries = ZERO_PIVOT_TRIES if convex else DELTA_G_TRIES
    last_try = f"retry == {tries}"
    if convex:  # more tries only for a zero pivot
        last_try += f" || (retry >= {DELTA_G_TRIES} && !isnan(error))"
    return [
        f"static double refined_direction({P}_state *s)",
        "{",
        f"  {P}__compute_direction(s);",
        f"  double error={error};",
        f"  for (int k=0; k<{options.refinement_steps}; k++) {{",
        f"    if (error <= {n(options.threshold(options.refinement_tolerance))}) break;",
        f"    {P}__refine_direction(s);",
        f"    error={error};",
        "  }",
        "  return error;",
        "}",
        *(repel if minmax and options.repel_wrong_inertia else []),
        "/* the Hessian's multiple from the inertia, the equalities' from mu and the accuracy */",
        (
            f"static void inertia_refinement({P}_state *s, double mu, double *add_eye_u, "
            f"{'double *add_eye_d, ' if minmax else ''}double *add_eye_eq{floor_argument})"
        ),
        "{",
        "  const double last=*add_eye_u;",
        f"  const double smaller=last/{n(DELTA_U_SHRINK)};",
        f"  double delta_u=smaller >= {kept} ? smaller : {none if positive_floor else '0.0'};",
        f"  double delta_g=tc_max({n(DELTA_G_MU['minmax' if minmax else 'optimize'])}*mu, {floor});",
        "  int growths=0;",
        *([] if minmax or convex else ["  const double smallest_g=delta_g;", "  int growths_g=0;"]),
        *maximizer["start"],
        f"  set_scalar({P}__set_add_eye_u, s, delta_u);",
        *maximizer["set"],
        f"  set_scalar({P}__set_add_eye_eq, s, delta_g);",
        f"  for (int retry=0; retry<={tries}; retry++) {{",
        *([] if convex else inertia),
        *tested,
        (f"    if (error <= {largest} || {last_try} || delta_g >= {n(ADD_EYE_EQ_MAX)}) break;"),
        # a zero pivot, that the counts would have shown
        *(["    if (isnan(error)) {", *grow_hessian("u", "growths"), "    }"] if convex else []),
        *([f"    if (retry >= {DELTA_G_TRIES}) continue;"] if convex else []),
        f"    delta_g*={n(DELTA_G_GROWTH)};",
        f"    set_scalar({P}__set_add_eye_eq, s, delta_g);",
        "  }",
        "  *add_eye_u=delta_u;",
        *maximizer["end"],
        "  *add_eye_eq=delta_g;",
        *(
            [f"  if (delta_d > {none}) repel_wrong_inertia(s, add_eye_u, delta_d{floor_value});"]
            if minmax and options.repel_wrong_inertia
            else []
        ),
        "}",
        "",
    ]


def _without_unused_names(lines: list[str], signature: str) -> list[str]:
    """The lines of the loop without the variables that it does not use, and with ``(void)name;``
    only for the names that need it: a compiler warns about a variable that is never read, or a
    static function that is never called.

    A read counts only outside the messages, which are not compiled at every verbosity.

    Args:
        lines (list[str]): the lines of the C file.
        signature (str): the line where the function of the loop starts; the declarations of its
            variables follow, up to the first empty line.

    Returns:
        list[str]: the lines kept.
    """
    void = re.compile(r"\(void\)(\w+);")
    is_void = re.compile(r"\s*(\(void\)\w+;\s*)+")
    declaration = re.compile(r"  (double|int) (\w+=[^;]*);")
    start = lines.index(signature)
    end = lines.index("", start)

    def compiled(part: list[str]) -> str:
        """The part without its messages and its ``(void)`` lines."""
        kept: list[str] = []
        depth = 0  # of the "#if" of the messages
        for line in part:
            if depth:
                depth += line.startswith("#if") - line.startswith("#endif")
            elif line.startswith("#if") and "_VERBOSE" in line:
                depth = 1
            elif not is_void.fullmatch(line):
                kept.append(re.sub(r"PRINT\d\(.*\);", "", line))
        return "\n".join(kept)

    def without_comments(text: str) -> str:
        return re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)

    loop = without_comments("\n".join(lines[end:]))
    compiled_loop = without_comments(compiled(lines[end:]))
    text = compiled(lines[:start]) + "\n" + compiled_loop

    def is_used(name: str) -> bool:
        return re.search(rf"(?<!>)\b{name}\b", loop) is not None  # not "result->name"

    def needs_void(name: str) -> bool:
        if name in ("tc_min", "tc_max", "set_scalar"):  # its definition is one of the matches
            return len(re.findall(rf"\b{name}\(", text)) < 2
        read = re.search(rf"(?<!>)\b{name}\b(?!\s*[-+*/]?=(?!=))", compiled_loop)
        return is_used(name) and not read

    head: list[str] = []
    for line in lines[start:end]:
        declared = declaration.fullmatch(line)
        if is_void.fullmatch(line):
            names = [name for name in void.findall(line) if needs_void(name)]
            line = "  " + " ".join(f"(void){name};" for name in names) if names else None
        elif declared:
            items = [v for v in declared[2].split(", ") if is_used(v.split("=")[0])]
            line = f"  {declared[1]} {', '.join(items)};" if items else None
        if line is not None:
            head.append(line)
    return lines[:start] + head + lines[end:]


def generate_ipm_loop(
    prefix: str,
    variant: str,
    options: OptimizeOptions,
    sizes: tuple[int, int, int],
    inertia_desired: tuple[int, ...] | None = None,
    dual_matrices: bool = False,
) -> tuple[str, str]:
    """C code of the interior-point loop (:func:`ipm_solve`) for a generated computation.

    Args:
        prefix (str): prefix of the computation's C names (its class name).
        variant (str): ``"optimize"``, ``"equilibrium"`` or ``"minmax"``.
        options (OptimizeOptions): the options used to generate the computation.
        sizes (tuple[int, int, int]): numbers of primal variables, equality constraints and
            inequality constraints (``nU``, ``nG``, ``nF``).
        inertia_desired (tuple[int, ...] | None): for a min-max, the numbers of positive
            eigenvalues of the Newton matrix and of negative ones of the maximizer's block (and,
            with ``regularization="inertia_refinement"``, the other two: negative and positive); for an
            optimization with matrix inequalities (which ``nF`` counts, ``n`` for an ``n`` by
            ``n`` matrix, but the Newton matrix does not), those of the Newton matrix; ``None``
            for ``(nU, nF + nG)``.
        dual_matrices (bool): whether the duals of the matrix inequalities take a step of their
            own (``same_step=False`` with matrix inequalities: the computation has the get
            ``_get_min_dual_matrices``), searched as in :func:`ipm_solver._dual_matrix_step`.

    Returns:
        tuple[str, str]: the source of the loop (for ``generate_c``'s ``extra_source``) and its
        documented prototype (for ``extra_header``).
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS} (not {variant!r})")
    equilibrium = variant == "equilibrium"
    minmax = variant == "minmax"
    nU, nG, nF = sizes
    set_add_eye = options.adds_multiples
    adjust_add_eye = options.adjusts_multiples
    use_inertia = options.regularization == "inertia"
    # the direction is a variable, which the loop computes (_compute_direction)
    stored_direction = equilibrium or options.factorization == "lu"
    inertia_refinement = options.inertia_refinement
    tolerance_d = getattr(options, "regularization_tolerance_max", float("inf"))
    positive_desired, negative_desired = (inertia_desired or (nU, nF + nG))[:2]
    # an iteration whose affine step is too short to set mu from sigma updates mu by the rules of
    # affine_step=False (as the Python loop; TensCalc leaves mu unchanged, and can stall)
    affine_fallback = nF > 0 and options.affine_step
    P = prefix
    V = f"{prefix.upper()}_VERBOSE"
    T = f"{prefix.upper()}_ITERATION_TIMES"
    n = _number
    alpha_min = n(options.min_step)
    alpha_max = n(options.max_step)
    # the thresholds on rounding errors, in the computation's precision (unchanged in double)
    max_direction_error = options.threshold(MAX_DIRECTION_ERROR)

    def call(name: str, *arguments: str) -> str:
        return f"{P}_{name}(s{''.join(', ' + a for a in arguments)});"

    def stop(reason: ExitReason) -> str:
        return f"reason={c_reason(P, reason)};"

    def set_(name: str, value: str) -> str:
        return f"set_scalar({P}_{name}, s, {value});"

    def get(name: str) -> str:
        return f"get_scalar({P}_{name}, s)"

    # what depends on the scale of the cost, in the solvers that scale it
    smallest = smallest_multiple(options, minmax, math.inf)  # the largest it can be
    desired_gradient, refused = n(options.gradient_tolerance), "violated"
    scale_declarations: list[str] = []
    if options.scale_cost:
        desired_gradient, refused = "desired_gradient", "(violated || zero_cost)"
        scale_declarations = [
            f"  double desired_gradient={n(options.gradient_tolerance)};",
            "  int zero_cost=0;",
            *(["  double smallest=0.0;", "  (void)smallest;"] if smallest else []),
        ]

    def largest_gradient(tolerance: float) -> str:
        """The larger of a tolerance and the one on the gradient."""
        if options.scale_cost:
            return f"tc_max({n(tolerance)}, desired_gradient)"
        return n(max(tolerance, options.gradient_tolerance))

    def largest_error(tolerance: str) -> str:
        """The largest error at which mu decreases: the tolerance, or the multiple of mu."""
        multiple = mu_error_multiple(variant, options)
        if not multiple:
            return tolerance
        return f"tc_max({tolerance}, {n(multiple)}*mu)"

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
        *(
            [
                (
                    f"static void set_scalar(void (*f)({P}_state *, const double *), {P}_state *s, "
                    "double v)"
                ),
                "{",
                "  f(s, &v);",
                "}",
                f"static double get_scalar(void (*f)({P}_state *, double *), {P}_state *s)",
                "{",
                "  double v;",
                "  f(s, &v);",
                "  return v;",
                "}",
            ]
        ),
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
        f"  {P}_reason reason={c_reason(P, ExitReason.SUCCESS)};",
        "  int iteration=0, tries=0, change=0, positive=-1, negative=-1;",
        "  int small_grad=0, small_eq=0, violated=0;",
        "  (void)add_eye_d; (void)update_add_eye_d; (void)update_add_eye_eq;",
        "  (void)update_add_eye_u; (void)mu; (void)mu_min; (void)desired_gap;",
        "  (void)alpha_largest; (void)norminf_eq;",
        "  (void)gap; (void)ineq; (void)ineq1; (void)dual; (void)direction_error;",
        "  (void)curvature; (void)first; (void)second; (void)factor_u; (void)factor_eq;",
        "  (void)tries; (void)change; (void)positive; (void)negative; (void)small_grad;",
        "  (void)small_eq; (void)tc_min; (void)tc_max; (void)set_scalar;",
        *scale_declarations,
        *(["  int sigma_set=0;"] if affine_fallback else []),
        "  RESET_STAMPS();",
        "  STAMP();",
        "",
    ]
    if stored_direction:
        # the Newton direction, refined only while its residual is large
        index = lines.index(f"TC_EXPORT {solve_signature(prefix, variant, options)}")
        helper = [
            f"static void compute_direction({P}_state *s)",
            "{",
            f"  {P}__compute_direction(s);",
        ]
        if options.refines_direction:
            error = f"get_scalar({P}__get_relative_direction_error, s)"
            tolerance = n(options.threshold(options.lu_refinement_tolerance))
            helper += [
                f"  for (int k=0; k<{options.lu_refinement_steps}; k++) {{",
                f"    if ({error} <= {tolerance}) break;",
                f"    {P}__refine_direction(s);",
                "  }",
            ]
        helper += ["}", ""]
        lines[index:index] = helper
    checks_signs = checks_signs_at_exit(variant, options)
    exit_multiples = "&add_eye_u, &add_eye_d" if minmax else "&add_eye_u"
    index = lines.index(f"TC_EXPORT {solve_signature(prefix, variant, options)}")
    desired = (positive_desired, negative_desired)
    if minmax:
        assert inertia_desired is not None
        desired = _pivots_desired(inertia_desired)
    if inertia_refinement:
        lines[index:index] = _inertia_helpers(P, options, desired, affine_fallback and not minmax)
    filters = options.line_search == "filter"
    restores = filters and nG > 0
    if checks_signs:
        lines[index:index] = _exit_inertia_helper(P, options, desired, nF > 0)
    if nF > 0:
        index = lines.index(f"TC_EXPORT {solve_signature(prefix, variant, options)}")
        lines[index:index] = [
            "/* the duality gap that rounding can leave when the cost is large */",
            f"static double rounded_gap({P}_state *s)",
            "{",
            "  double first, second=0.0;",
            (
                f"  {P}__get_costs(s, &first, &second);"
                if equilibrium
                else f"  {P}__get_cost(s, &first);"
            ),
            (
                f"  return isfinite(first+second) ? {n(GAP_ROUNDING)}*"
                "tc_max(fabs(first), fabs(second)) : 0.0;"
            ),
            "}",
        ]
    if filters:
        index = lines.index(f"TC_EXPORT {solve_signature(prefix, variant, options)}")
        lines[index:index] = filter_functions(P, options, sizes)
    body: list[str] = []
    w = body.append
    if filters:
        w("filter_state filter;")
        w(f"filter_start(&filter, {int(restores)});")
        if restores:
            w(call("_restoration_end"))

    if set_add_eye:
        w("add_eye_u=add_eye_u0;")
        w("add_eye_eq=add_eye_eq0;")
        if minmax:
            w("add_eye_d=add_eye_d0;")
            w(set_("_set_add_eye_d", "add_eye_d"))
        w(set_("_set_add_eye_u", "add_eye_u"))
        w(set_("_set_add_eye_eq", "add_eye_eq"))
        if checks_signs and nF > 0:
            w(set_("_set_add_eye_ineq", "0.0"))
        if inertia_refinement:
            # the rule starts from 0; the matrix keeps the values given until the first step
            w("add_eye_u=0.0;")
            if minmax:
                w("add_eye_d=0.0;")

    w("/* primal variables and scaling */")
    w(call("_init_primal"))
    if nF > 0:
        # a start outside the inequalities or on their boundary stops at once, before the scaling
        # and the dual start divide by the inequalities
        w(f"violated=!({get('_get_min_inequality_unscaled')} > 0);")
    w(f"desired_gap={n(options.gap_tolerance)};")
    if options.scale_cost:
        w(call("_scale_cost"))
        w(f"first={get('_get_scale_cost')};")
        w("zero_cost=first > 1.7976931348623157e308;")
        w("desired_gap*=first;")
        w("desired_gradient*=first;")
        if smallest:  # as ipm_solver.smallest_multiple
            multiple = n(options.threshold(MINMAX_DELTA_FLOOR))
            w(f"smallest=tc_min({multiple}*first, {n(smallest)});")
    if nF > 0:
        if options.scale_inequalities:
            w(f"if (!{refused}) " + call("_scale_inequalities"))
        w(set_("_set_mu", "mu"))
        if options.affine_step and options.weight_correction:
            w(set_("_set_correction_weight", "0.0"))  # see ipm_solve
        w(f"mu_min=desired_gap/{nF}.0/2.0;")

    w("/* dual variables */")
    w(f"if (!{refused}) {{")
    if nF > 0:
        w(call("_init_dual_inequalities"))
    if restores:
        w("start_dual_equalities(s);")
    elif nG > 0:
        w(
            call(
                "_init_dual_equalities"
                if equilibrium or minmax
                else "_init_dual_equalities_least_squares"
            )
        )
    w("}")

    w(
        f'PRINT2("{P}_solve (same_step={options.same_step:d}, '
        f"regularization={options.regularization}): {nU} primal variables, {nG} equality constraints, "
        f'{nF} inequality constraints\\n");'
    )
    w('PRINT3("Iter       cost   |grad|    |eq|   ineq.    dual     gap  l(mu)  l(Hp)  l(H=)\\n");')

    w("if (violated) {")
    w('PRINT2("  -> (primal) variables violate constraints at the start\\n");')
    w(stop(ExitReason.VIOLATED_INEQUALITIES))
    w("iteration=1;")
    if options.scale_cost:
        w("} else if (zero_cost) {")
        w('PRINT2("  -> the cost is 0 at the start: scale_cost cannot scale it\\n");')
        w(stop(ExitReason.CANNOT_SCALE_COST))
        w("iteration=1;")
    w("} else for (;;) {")
    w("iteration++;")
    w("STAMP();")
    w('PRINT3("%4d:", iteration);')
    w("/* exit conditions */")
    w("if (iteration > max_iter) {")
    w('PRINT3("maximum # iterations (%d) reached.\\n", max_iter);')
    w(stop(ExitReason.MAX_ITERATIONS))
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
    w(stop(ExitReason.NAN))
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
        w(stop(ExitReason.VIOLATED_INEQUALITIES))
        w("break;")
        w("}")
        w("if (dual <= 0) {")
        w('PRINT2("  -> negative value for dual variables\\n");')
        w(stop(ExitReason.NEGATIVE_DUAL))
        w("break;")
        w("}")
    else:
        w('PRINT3(" -ineq-  -dual-   -gap- ");')
    conditions = [f"norminf_grad <= {desired_gradient}"]
    if nG > 0:
        conditions.append(f"norminf_eq <= {n(options.equalities_tolerance)}")
    if nF > 0:
        conditions.append("(gap <= desired_gap || gap <= rounded_gap(s))")
    if adjust_add_eye:
        small = f"add_eye_u <= {n(options.regularization_tolerance)}"
        if minmax:
            small = f"({small} && add_eye_d <= {n(tolerance_d)})"
        if checks_signs:
            small = f"({small} || right_inertia_at_exit(s, {exit_multiples}))"
        conditions.append(small)
    w(f"if ({' && '.join(conditions)}) {{")
    w('PRINT2("  -> clean exit\\n");')
    w(stop(ExitReason.SUCCESS))
    w("break;")
    w("}")
    if filters and nF > 0:
        w("mu=next_mu(s, &filter, mu, mu_min);")
    if restores:
        w(call("_reset_equality_shift"))
    w('PRINT3("%6.1f", log10(mu));' if nF > 0 else 'PRINT3(" -mu- ");')

    w("/* adjust the multiples of the identity added to the Hessian */")
    if inertia_refinement:
        multiples = "&add_eye_u, &add_eye_d, &add_eye_eq" if minmax else "&add_eye_u, &add_eye_eq"
        if options.scale_cost and (minmax or options.skips_inertia):
            multiples += ", smallest"
        w(f"inertia_refinement(s, {'mu' if nF > 0 else '0.0'}, {multiples});")
        if minmax:
            w(
                'PRINT3("%6.1f%6.1f%6.1f", log10(tc_max(add_eye_u, 1e-99)), '
                "log10(tc_max(add_eye_d, 1e-99)), log10(add_eye_eq));"
            )
        else:
            w('PRINT3("%6.1f%6.1f", log10(tc_max(add_eye_u, 1e-99)), log10(add_eye_eq));')
    elif adjust_add_eye and minmax:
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
            f"&& direction_error <= {n(max_direction_error)}) {{"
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
            ("eq", f"!(direction_error <= {n(max_direction_error)})", ADD_EYE_EQ_MAX),  # or NaN
        ):
            w(f"if ({condition} && add_eye_{which} < {n(maximum)}) {{")
            w(f"add_eye_{which}=tc_min(10*add_eye_{which}, {n(maximum)});")
            w(set_(f"_set_add_eye_{which}", f"add_eye_{which}"))
            w("change=1;")
            w("}")
        w("if (!change) break;")
        w("}")
        w('PRINT3("%6.1f%6.1f%6.1f", log10(add_eye_u), log10(add_eye_d), log10(add_eye_eq));')
    elif adjust_add_eye:
        for which in ("u", "eq"):
            w(f"if (update_add_eye_{which}) {{")
            w(set_(f"_set_add_eye_{which}", f"add_eye_{which}"))
            w(f"update_add_eye_{which}=0;")
            w("}")
        if stored_direction:
            w("compute_direction(s);")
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
        error = n(max_direction_error)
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
        w("} else if (curvature < 0 || isnan(curvature)) {")
        w("/* factors by which to grow the multiples */")
        w("factor_u=factor_eq=0.0;")
        if not use_inertia:
            w("factor_u=10.0;")
            w("factor_eq=10.0;")
        else:
            w("if (isnan(curvature)) {")
            w("factor_u=factor_eq=10.0;")
            w(f"}} else if (positive < {positive_desired}) {{")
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
        # ipm_solver._raise_while_nan: a zero pivot makes the curvature NaN
        if stored_direction:
            w("compute_direction(s);")
        w(
            f"while ((add_eye_u < {n(ADD_EYE_U_MAX)} || add_eye_eq < {n(ADD_EYE_EQ_MAX)}) "
            f"&& isnan({get('_get_curvature')})) {{"
        )
        for which, maximum in (("u", ADD_EYE_U_MAX), ("eq", ADD_EYE_EQ_MAX)):
            w(
                f"add_eye_{which}=tc_min(10*tc_max(add_eye_{which}, {n(ADD_EYE_MIN)}), "
                f"{n(maximum)});"
            )
            w(set_(f"_set_add_eye_{which}", f"add_eye_{which}"))
        if stored_direction:
            w("compute_direction(s);")
        w("}")
        w("}")
        w("}")
        w('PRINT3("%6.1f%6.1f", log10(add_eye_u), log10(add_eye_eq));')
    elif set_add_eye:
        w('PRINT3("%6.1f%6.1f", log10(add_eye_u), log10(add_eye_eq));')

    affine = nF > 0 and options.affine_step
    if stored_direction and not affine and not adjust_add_eye:  # else computed above
        w("compute_direction(s);")
    if filters:
        w("alpha_primal=search(s, &filter, mu, max_iter-iteration, &alpha_dual_ineq);")
        if restores:
            w("if (filter.outcome != RESTORATION_NONE) {")
            w("iteration+=filter.restoration_steps;")
            w('PRINT3("  -> restoration: %d steps\\n", filter.restoration_steps);')
            w("if (filter.outcome == RESTORATION_INFEASIBLE) {")
            w(stop(ExitReason.LOCALLY_INFEASIBLE))
            w("break;")
            w("}")
            w("continue;")
            w("}")
        w("if (isnan(alpha_primal)) {")
        w(stop(ExitReason.NAN))
        w("break;")
        w("}")
        if nG > 0:
            w("alpha_dual_eq=alpha_primal;")
            w(set_("_set_alpha_dual_equalities", "alpha_dual_eq"))
        if nF > 0:
            w(set_("_set_alpha_dual_inequalities", "alpha_dual_ineq"))
        w(call("_update_primal_dual"))
        if nF > 0:
            w(call("_safeguard_duals"))
        w('PRINT3("%8.1e%8.1e%8.1e", alpha_primal, alpha_dual_ineq, alpha_dual_eq);')
    elif nF == 0:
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
            w(
                f"ineq1={_number(options.threshold(AFFINE_ROUNDING))}*ineq;   /* the step ends on the boundary */"
            )
            w(f"ineq={min_affine}")
            w("if (!(ineq >= -ineq1)) {")  # NaN: outside, as a negative value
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
            if options.weight_correction:
                w("} else if (alpha_primal < 0.9*alpha_largest) {")
                w("double inside=alpha_primal, outside=2*alpha_primal;")
                w(f"for (int k_affine=0; k_affine<{AFFINE_BISECTIONS}; k_affine++) {{")
                w("alpha_primal=(inside+outside)/2;")
                w(set_alpha)
                w(f"ineq={min_affine}")
                w("if (ineq >= 0) inside=alpha_primal; else outside=alpha_primal;")
                w("}")
                w("alpha_primal=inside;")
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
            if options.weight_correction:
                w(set_("_set_correction_weight", "alpha_primal"))
            w('PRINT3("%8.1e", alpha_primal);')
            w("/* barrier parameter from the gap after the affine step */")
            if nG > 0:
                w(
                    f"small_eq=norminf_eq <= 1e-3 || "
                    f"norminf_eq <= {largest_error(n(1e2 * options.equalities_tolerance))};"
                )
            else:
                w("small_eq=1;")
            sigma_test = f"alpha_primal > {n(options.max_step / 2)} && small_eq"
            if options.affine_gradient_condition:
                largest = largest_gradient(1e-4 if variant == "optimize" else 1e-3)
                sigma_test += f" && norminf_grad <= {largest}"
            if affine_fallback:
                w(f"sigma_set={sigma_test};")
                sigma_test = "sigma_set"
            w(f"first=tc_min(tc_max({get('_get_rho')}, 0.0), 1.0);")
            w("first=" + "*".join(["first"] * options.affine_exponent) + ";")
            w(f"if ({sigma_test}) {{")
            w('PRINT3("%8.1e", first);')
            w(f"mu=tc_max(first*gap/{nF}.0, mu_min);")
            w("} else {")
            w("/* more centering, never less */")
            w('PRINT3(" -sigm- ");')
            w(f"mu=tc_max(mu, first*gap/{nF}.0);")
            w("}")
            w(set_("_set_mu", "mu"))
            if stored_direction:
                w("compute_direction(s);")
            elif inertia_refinement:
                w("refined_direction(s);")
        w("/* line search */")
        min_inequality = f"{get('_get_min_inequality')};"
        w(call("_get_max_alphas", "&alpha_primal", "&alpha_dual_ineq"))
        if options.same_step:
            w("if (alpha_dual_ineq < alpha_primal) alpha_primal=alpha_dual_ineq;")
        w(f"alpha_primal={n(STEP_BACK)}*alpha_primal;")
        w(f"alpha_largest=tc_min(alpha_primal, {alpha_max});")
        w(f"if (alpha_largest >= {alpha_min}) {{")
        w(f"alpha_primal=alpha_largest/{n(STEP_BACK)};")
        w(set_alpha)
        w(f"ineq={min_inequality}")
        w("ineq1=NAN;")
        w("if (!isnan(ineq)) {")
        w(f"alpha_primal={n(STEP_BACK)}*alpha_primal;")
        w(set_alpha)
        w(f"ineq1={min_inequality}")
        w("}")
        w(
            "if (!(ineq > -1e-6*ineq1 && ineq1 > tc_max(ineq/10, 0.0))) {"
        )  # NaN: outside, as a negative value
        w(f"alpha_primal={alpha_min}/{n(STEP_BACK)};")
        w(set_alpha)
        w(f"ineq={min_inequality}")
        w("if (isnan(ineq)) {")  # even at the smallest step: a NaN direction
        w(stop(ExitReason.NAN))
        w("break;")
        w("}")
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
        if options.same_step:
            w("alpha_dual_eq=alpha_dual_ineq=alpha_primal;")
        else:
            w(f"alpha_dual_ineq=tc_min({n(STEP_BACK)}*alpha_dual_ineq, {alpha_max});")
            if dual_matrices:
                w("/* the step of the dual matrices: halved until they are positive definite */")
                w("dual=alpha_dual_ineq;")
                w(f"while (alpha_dual_ineq >= {alpha_min}) {{")
                w(set_("_set_alpha_dual_inequalities", "alpha_dual_ineq"))
                w(f"if ({get('_get_min_dual_matrices')} > 0) break;")
                w("alpha_dual_ineq=alpha_dual_ineq/2;")
                w("}")
                w(f"if (alpha_dual_ineq < {alpha_min}) alpha_dual_ineq=0.0;")
                w("else if (alpha_dual_ineq < dual)")
                w(f"alpha_dual_ineq={n(STEP_BACK)}*alpha_dual_ineq;")
            w(f"alpha_dual_eq={alpha_max if equilibrium else 'alpha_dual_ineq'};")
        if nG > 0:
            w(set_("_set_alpha_dual_equalities", "alpha_dual_eq"))
        w(set_("_set_alpha_dual_inequalities", "alpha_dual_ineq"))
        w(call("_update_primal_dual"))
        w('PRINT3("%8.1e%8.1e%8.1e", alpha_primal, alpha_dual_ineq, alpha_dual_eq);')

        if not affine or affine_fallback:
            # with the affine step, mu was set from sigma before the line search
            if affine_fallback:
                # after no step, the next iteration would find the same direction and mu again
                w(
                    f"if (!sigma_set || (alpha_primal < {alpha_min} "
                    f"&& alpha_dual_ineq < {alpha_min})) {{"
                )
            small_grad = largest_gradient(1e-4 if variant == "optimize" else 1e-3)
            w("/* update of the barrier parameter (skipAffine) */")
            w(f"small_grad=norminf_grad <= {largest_error(small_grad)};")
            if nG > 0:
                w(
                    f"small_eq=norminf_eq <= {largest_error(n(max(1e-5, options.equalities_tolerance)))};"
                )
            else:
                w("small_eq=1;")
            w(f"if (alpha_primal > {n(options.max_step / 2)} && small_grad && small_eq) {{")
            w(f"mu=tc_max(mu_min, tc_min({n(options.mu_factor_fast)}*mu, pow(mu, 1.5)));")
            w(set_("_set_mu", "mu"))
            w('PRINT3(" * ");')
            w("} else {")
            w("if (alpha_primal < 0.1) {")
            w("mu=tc_min(mu0, 1.1*mu);")
            w(set_("_set_mu", "mu"))
            w(call("_init_dual_inequalities"))
            w('PRINT3("^");')
            w("} else if (" + ("1" if equilibrium else "alpha_primal > 0.99 && small_eq") + ") {")
            w(f"mu=tc_max(mu*{n(options.mu_factor_slow)}, mu_min);")
            w(set_("_set_mu", "mu"))
            w('PRINT3("v");')
            w("} else {")
            w('PRINT3("=");')
            w("}")
            w("PRINT3(\"%c%c\", small_grad ? 'g' : ' ', small_eq ? 'e' : ' ');")
            w("}")
            if affine_fallback:
                w("}")
        w(
            f"if (alpha_primal < {alpha_min} && alpha_dual_ineq < {alpha_min} "
            f"&& alpha_dual_eq < {alpha_min}) {{"
        )
        w(f"mu=tc_max(mu/{n(options.mu_factor_slow)}, mu_min);")
        w(set_("_set_mu", "mu"))
        w("}")
    w('PRINT3("\\n");')
    w("}")

    if options.check_inertia and not equilibrium:
        w("/* a stationary point is a local solution only with its inertia (not in TensCalc) */")
        w(f"if (reason == {c_reason(P, ExitReason.SUCCESS)}) {{")
        w(f"double wrong={get('_get_wrong_inertia')};")
        if checks_signs:
            w(
                "/* the signs of the pivots do not depend on the scales of the problem: first with */"
            )
            w("/* the last multiples, already factored, which the outputs read */")
            w("if (wrong >= 0)")
            w(f"  wrong=has_inertia(s) || right_inertia_at_exit(s, {exit_multiples}) ? 0 : 1;")
        w("if (wrong > 0) {")
        w('PRINT2("  -> wrong inertia: a stationary point, not a local solution\\n");')
        w(f'PRINT2("     ({WRONG_INERTIA_HINT})\\n");')
        w(stop(ExitReason.WRONG_INERTIA))
        w(f'}} else if (!(wrong == 0)) PRINT2("  -> {UNCHECKED_INERTIA}\\n");')
        w("}")
    w("/* the loop stops at the start of an iteration, or inside it before the step */")
    late = f"reason == {c_reason(P, ExitReason.MAX_ITERATIONS)}"
    if restores:
        late += f" || reason == {c_reason(P, ExitReason.LOCALLY_INFEASIBLE)}"
    w(f"if ({late}) {{")
    w(f"norminf_grad={get('_get_norminf_gradient')};")
    if nG > 0:
        w(f"norminf_eq={get('_get_norminf_equalities')};")
    if nF > 0:
        w(call("_get_gap_min_inequality_min_dual", "&gap", "&ineq", "&dual"))
    w("}")
    if nF > 0:
        w("if (gap > desired_gap) desired_gap=tc_max(desired_gap, rounded_gap(s));")
    values = {
        "gradient": "norminf_grad",
        "gradient_tolerance": desired_gradient,
        "equalities": "norminf_eq",
        "gap": "gap",
        "gap_tolerance": "desired_gap" if nF > 0 else "NAN",
        "mu": "mu" if nF > 0 else "NAN",
        "step": "tc_max(tc_max(alpha_primal, alpha_dual_ineq), alpha_dual_eq)" if nF > 0 else "NAN",
        "regularization": "add_eye_u" if not equilibrium else "NAN",
        "regularization_max": "add_eye_d",
    }
    w("result->reason=reason;")
    w("result->iterations=iteration-1;")
    for name in VALUES:
        w(f"result->{name}={values[name]};")
    w(f"#if {V} >= 2")
    # only the restoration phase finds LOCALLY_INFEASIBLE, the last of the reasons
    returned = [r for r in ExitReason if restores or r is not ExitReason.LOCALLY_INFEASIBLE]
    names = ", ".join(f'"{reason.name}"' for reason in returned)
    w(f"static const char *const reasons[]={{{names}}};")
    if equilibrium:
        w(call("_get_costs", "&first", "&second"))
        cost_format, costs = "%.6e, %.6e", "first, second"
    else:
        w(f"first={get('_get_cost')};")
        cost_format, costs = "%.6e", "first"
    w(
        f'PRINT2("%4d iterations, %s, cost {cost_format}, |grad| %.1e\\n", iteration-1, '
        f"reasons[reason], {costs}, norminf_grad);"
    )
    w("fflush(stdout);")
    w("#endif")
    w("STAMP();")
    w("return reason;")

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
    lines = _without_unused_names(lines, f"TC_EXPORT {solve_signature(prefix, variant, options)}")
    prototype = (
        f"{c_declarations(prefix)}\n"
        f"/* Interior-point solver ({variant}): solves from the values set for the parameters and\n"
        f"   the primal variables; returns why it stopped (0 on success) and fills *result. */\n"
        f"TC_EXPORT {solve_signature(prefix, variant, options)};"
    )
    return "\n".join(lines) + "\n", prototype


def make_c_solve(library: ctypes.CDLL, prefix: str, variant: str, options: OptimizeOptions) -> Any:
    """Method ``_solve_c(self, mu0, max_iter, initial_regularization)`` of a generated class, which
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
    # with the types declared, ctypes converts plain numbers itself, faster
    c_function.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_int,
        *[ctypes.c_double] * add_eye_count,
        ctypes.POINTER(CResult),
    ]
    tests: ExitTests | None = None  # from the sizes, at the first solve

    def solve_c(
        self: Any,
        mu0: float = 1.0,
        max_iter: int = 200,
        initial_regularization: float | tuple[float, ...] = ADD_EYE_DEFAULT,
    ) -> SolveResult:
        add_eye = add_eye_values(initial_regularization)[:add_eye_count]
        result = CResult()
        start = time.perf_counter()
        c_function(self._pointer, mu0, max_iter, *add_eye, ctypes.byref(result))
        elapsed = time.perf_counter() - start
        nonlocal tests
        if tests is None:
            tests = exit_tests(options, self.sizes, variant)
        return make_result(result.reason, result.iterations, elapsed, result, tests, self.convexity)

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
