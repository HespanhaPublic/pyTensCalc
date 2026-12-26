"""The result of a solve: why the solver stopped, and how far it got.

The reason is one of :class:`ExitReason`; the rest are the values that the exit tests compare with their
tolerances, at the last iterate. The three loops (Python, C and JAX) return the same fields; the C
declarations (:func:`c_declarations`) are written from the tables of this module.
"""

from __future__ import annotations

import ctypes
import dataclasses
import enum
import math
from dataclasses import dataclass
from typing import Any

from .convexity import Convexity
from .options import OptimizeOptions


class ExitReason(enum.IntEnum):
    """Why a solver stopped.

    - ``SUCCESS`` (0): every exit test holds.
    - ``VIOLATED_INEQUALITIES``: the primal variables violate an inequality or are on its boundary, at the
      start or, through rounding, later.
    - ``NEGATIVE_DUAL``: a multiplier of an inequality is not positive, through rounding.
    - ``NAN``: a NaN in the gradient or in the Newton direction: the data, a function outside its domain,
      or a Newton matrix that could not be factored.
    - ``MAX_ITERATIONS``: the limit ``max_iter`` was reached; ``SolveResult.unmet`` names the tests that
      do not hold.
    - ``WRONG_INERTIA`` (with ``check_inertia``): the exit tests hold at a stationary point that is not
      a local solution.
    - ``CANNOT_SCALE_COST`` (with ``scale_cost``): the option could not scale the cost, which is 0 at the start.
      Such a cost is no error: without the option, the solver solves the problem.
    - ``LOCALLY_INFEASIBLE`` (with ``line_search="filter"``): the restoration phase found a point that
      violates the equalities, and none near it that violates them less.
    """

    SUCCESS = 0
    VIOLATED_INEQUALITIES = 1
    NEGATIVE_DUAL = 2
    NAN = 3
    MAX_ITERATIONS = 4
    WRONG_INERTIA = 5
    CANNOT_SCALE_COST = 6
    LOCALLY_INFEASIBLE = 7


MESSAGES: dict[ExitReason, str] = {
    ExitReason.SUCCESS: "solved",
    ExitReason.VIOLATED_INEQUALITIES: "the primal variables violate the inequalities",
    ExitReason.NEGATIVE_DUAL: "a multiplier of an inequality became negative",
    ExitReason.NAN: "a NaN in the gradient or in the Newton direction",
    ExitReason.MAX_ITERATIONS: "maximum number of iterations reached",
    ExitReason.WRONG_INERTIA: "stationary point with the wrong inertia (not a local solution)",
    ExitReason.CANNOT_SCALE_COST: "scale_cost cannot scale the cost, which is 0 at the start: do not use this option, "
    "start elsewhere or add a constant to the cost",
    ExitReason.LOCALLY_INFEASIBLE: "no point near the last one violates the equalities less: the problem "
    "may have no feasible point; otherwise, start elsewhere",
}

REASONS = {int(reason): reason for reason in ExitReason}  # faster than ExitReason(...)

# the values at the last iterate that every loop returns, in the order of the C struct
VALUES: dict[str, str] = {
    "gradient": "largest entry of the gradient of the Lagrangian",
    "gradient_tolerance": "the gradient at which the solver stops (gradient_tolerance, scaled as the cost)",
    "equalities": "largest violation of the equalities",
    "gap": "duality gap",
    "gap_tolerance": "the gap at which the solver stops (gap_tolerance, scaled as the cost)",
    "mu": "barrier parameter",
    "step": "the largest of the last primal and dual steps",
    "regularization": "multiple of the identity added to the Hessian (the minimizer's, in a min-max)",
    "regularization_max": "the maximizer's multiple, in a min-max",
}


@dataclass(frozen=True)
class SolveResult:
    """Result of a call to ``solve``.

    The values are those of the last iterate; one that the problem does not have (``equalities``
    without equalities; ``gap``, ``gap_tolerance``, ``mu`` and ``step`` without inequalities;
    ``regularization`` when the solver adds none) is ``None``.

    Attributes:
        reason (ExitReason): why the solver stopped.
        iterations (int): number of Newton steps taken.
        time (float): seconds spent in the solver.
        gradient (float): the largest entry of the gradient of the Lagrangian, in absolute value.
        equalities (float | None): the largest violation of the equalities.
        gap (float | None): the duality gap.
        gap_tolerance (float | None): the gap at which the solver stops: ``gap_tolerance``,
            scaled as the cost.
        gradient_tolerance (float | None): the gradient at which the solver stops:
            ``gradient_tolerance``, scaled as the cost.
        mu (float | None): the barrier parameter.
        step (float | None): the largest of the last primal and dual steps.
        regularization (float | None): the multiple of the identity added to the Hessian (the minimizer's,
            in a min-max).
        regularization_max (float | None): the maximizer's multiple, in a min-max.
        unmet (tuple[str, ...]): the names of the values above that are too large for the exit tests:
            ``"gradient"``, ``"equalities"``, ``"gap"``, ``"regularization"`` or ``"regularization_max"``.
        convex (bool | None): whether the problem was taken as convex (proved so, or asserted by the
            user) when its solver was generated; ``None`` when it was not tested (a min-max, an
            equilibrium, or ``convexity="ignore"``).
    """

    reason: ExitReason
    iterations: int
    time: float
    gradient: float
    equalities: float | None = None
    gap: float | None = None
    gap_tolerance: float | None = None
    mu: float | None = None
    step: float | None = None
    regularization: float | None = None
    regularization_max: float | None = None
    unmet: tuple[str, ...] = ()
    convex: bool | None = None
    gradient_tolerance: float | None = None

    @property
    def success(self) -> bool:
        """bool: whether the solver found a solution."""
        return self.reason == ExitReason.SUCCESS

    @property
    def message(self) -> str:
        """str: the reason in words, with the values that are too large."""
        text = MESSAGES[self.reason]
        if self.reason != ExitReason.MAX_ITERATIONS or not self.unmet:
            return text
        return f"{text}; too large: " + ", ".join(
            f"{name} {getattr(self, name):.1e}" for name in self.unmet
        )

    def as_dict(self) -> dict[str, Any]:
        """The result as a dictionary of plain values (for logging, e.g. with ``track_results``).

        Returns:
            dict[str, Any]: the attributes, with ``reason`` as its name and ``unmet`` as a list, and
            ``success`` and ``message``.
        """
        values = {field.name: getattr(self, field.name) for field in dataclasses.fields(self)}
        return {
            "success": self.success,
            **values,
            "reason": self.reason.name,
            "unmet": list(self.unmet),
            "message": self.message,
        }


@dataclass(frozen=True)
class ExitTests:
    """Which values of :data:`VALUES` a solver has, and what the exit tests compare them with: the same
    in every solve of a solver, so computed once (:func:`exit_tests`).

    Attributes:
        present (tuple[str, ...]): the names of the values that the problem has.
        limits (tuple[tuple[str, float | str], ...]): for each value tested, its name and its largest
            value, or the name of the value that holds it.
    """

    present: tuple[str, ...]
    limits: tuple[tuple[str, float | str], ...]


def exit_tests(options: OptimizeOptions, sizes: tuple[int, int, int], variant: str) -> ExitTests:
    """The exit tests of a solver.

    Args:
        options (OptimizeOptions): the solver's options, for the tolerances.
        sizes (tuple[int, int, int]): numbers of variables, equalities and inequalities.
        variant (str): ``"optimize"``, ``"equilibrium"`` or ``"minmax"``.

    Returns:
        ExitTests: the tests.
    """
    _, equalities, inequalities = sizes
    present = ["gradient", "gradient_tolerance"]
    limits: list[tuple[str, float | str]] = [("gradient", "gradient_tolerance")]
    if equalities > 0:
        present.append("equalities")
        limits.append(("equalities", options.equalities_tolerance))
    if inequalities > 0:
        present += ["gap", "gap_tolerance", "mu", "step"]
        limits.append(("gap", "gap_tolerance"))
    if options.adds_multiples:
        present.append("regularization")
        if options.adjusts_multiples:
            limits.append(("regularization", options.regularization_tolerance))
        if variant == "minmax":
            present.append("regularization_max")
            if options.adjusts_multiples:
                largest = getattr(options, "regularization_tolerance_max", math.inf)
                limits.append(("regularization_max", largest))
    return ExitTests(tuple(present), tuple(limits))


def make_result(
    reason: int,
    iterations: int,
    time: float,
    values: Any,
    tests: ExitTests,
    convexity: Convexity | None,
) -> SolveResult:
    """The result of a solve from what a loop returns.

    Args:
        reason (int): the :class:`ExitReason`.
        iterations (int): the number of Newton steps.
        time (float): the seconds.
        values (Any): the values of :data:`VALUES`, as a dictionary or as the C struct.
        tests (ExitTests): the solver's exit tests.
        convexity (Convexity | None): the solver's, or ``None`` when it was not tested.

    Returns:
        SolveResult: the result.
    """
    if isinstance(values, CResult):
        kept = {name: getattr(values, name) for name in tests.present}
    else:
        kept = {name: float(values[name]) for name in tests.present}
    unmet = tuple(
        name
        for name, most in tests.limits
        if not kept[name] <= (kept[most] if isinstance(most, str) else most)
    )
    return SolveResult(
        REASONS[int(reason)],
        int(iterations),
        time,
        **kept,
        unmet=unmet,
        convex=None if convexity is None else convexity.convex,
    )


def c_reason(prefix: str, reason: ExitReason) -> str:
    """The name of a reason in the C code of a solver."""
    return f"{prefix}_{reason.name}"


def c_declarations(prefix: str) -> str:
    """The C types of the result of ``<prefix>_solve``: the enumeration ``<prefix>_reason`` and the
    struct ``<prefix>_result``."""
    names = [
        f"  {c_reason(prefix, r)}={int(r)}{',' if r != max(ExitReason) else ''} /* {MESSAGES[r]} */"
        for r in ExitReason
    ]
    fields = [f"  double {name}; /* {meaning} */" for name, meaning in VALUES.items()]
    return "\n".join(
        [
            "/* why the solver stopped */",
            "typedef enum {",
            *names,
            f"}} {prefix}_reason;",
            "/* how far it got: the values at the last iterate, NaN for those that the problem lacks */",
            "typedef struct {",
            f"  {prefix}_reason reason;",
            "  int iterations; /* Newton steps */",
            *fields,
            f"}} {prefix}_result;",
        ]
    )


class CResult(ctypes.Structure):
    """The struct ``<prefix>_result`` of :func:`c_declarations`."""

    _fields_ = [
        ("reason", ctypes.c_int),
        ("iterations", ctypes.c_int),
        *((name, ctypes.c_double) for name in VALUES),
    ]
