"""The interior-point loop in JAX: a translation of
:func:`pytenscalc.solvers.ipm_solver.ipm_solve` into ``lax.while_loop`` and ``lax.cond``, on an
instance of a class generated with the JAX value format, so that a whole solve is one jitted
function, which ``jax.vmap`` runs on batches of problems.

The loop calls the generated methods (sets, gets, copies) while JAX traces it. The ``_valid`` flags
of the dependency groups are Python values during the trace, so the groups' laziness holds inside
the trace: a get traces only the groups that are invalid, and a set invalidates only the groups
that depend on it. The control flow runs on copies of the object (:class:`_Traced`):

- :meth:`_Traced.cond` runs each branch of a ``lax.cond`` on a copy; afterwards the inputs that
  either branch set take the value of the ``lax.cond``, and a group stays valid only if it was
  valid before and neither branch changed it.
- :meth:`_Traced.while_loop` carries the inputs that the body sets (found by tracing the body once
  with ``jax.eval_shape``) through a ``lax.while_loop``; each pass of the body starts from a copy
  whose groups that depend on them are invalid, so the groups that depend only on other inputs are
  not traced again (the line search does not trace the factorization again).

The steps are those of ``ipm_solve``, which remains the reference: the same exit reasons and iteration
counts, up to rounding (XLA may order sums differently). The multiples of the identity are set at
the start of each iteration, whether or not they changed (``ipm_solve`` sets them only when they
changed, which gives the same values). When they grow after the curvature is computed, they are set
again inside a ``lax.cond`` that holds the rest of the step, so that an iteration in which they do
not grow factors the Newton matrix once (under ``vmap`` both branches run, so a batch still factors
it twice). The loop prints nothing: ``verbose_level`` 3 has its table only with ``loop="python"``.
"""

from __future__ import annotations

import copy
import functools
import math
import time
from collections.abc import Callable
from typing import Any

import jax  # pyright: ignore[reportMissingImports]
import jax.numpy as jnp  # pyright: ignore[reportMissingImports]
import numpy as np

from .ipm_solver import (
    ADD_EYE_EQ_MAX,
    ADD_EYE_MIN,
    ADD_EYE_U_MAX,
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
    VARIANTS,
    WRONG_INERTIA_HINT,
    ZERO_PIVOT_TRIES,
    _pivots_desired,
    add_eye_values,
    mu_error_multiple,
    smallest_multiple,
)
from .options import OptimizeOptions, checks_signs_at_exit
from .result import VALUES, ExitReason, SolveResult, exit_tests, make_result

FLOAT = jnp.float64
INT = jnp.int64


def _scalar(value: Any) -> jax.Array:
    """A loop scalar as a JAX value with a fixed type (``lax.cond`` and ``lax.while_loop`` need
    the same types in their branches and passes)."""
    value = jnp.asarray(value)
    if value.dtype == jnp.bool_:
        return value
    if jnp.issubdtype(value.dtype, jnp.integer):
        return value.astype(INT)
    return value.astype(FLOAT)


def _scalars(values: Any) -> Any:
    return jax.tree_util.tree_map(_scalar, values)


class _Traced:
    """Control flow on an instance of a generated JAX class while JAX traces it.

    Attributes:
        obj (Any): the instance; its inputs are attributes ``_input_<name>`` and its groups' values
            attributes ``_v<k>``, with flags ``_valid``.
    """

    obj: Any

    def __init__(self, obj: Any) -> None:
        self.obj = obj

    @staticmethod
    def view(obj: Any, inputs: dict[str, Any] | None = None) -> Any:
        """A copy of an instance, with its own flags, and some inputs replaced (their groups
        invalid)."""
        result = copy.copy(obj)
        result.__dict__ = dict(obj.__dict__)
        result._valid = list(obj._valid)
        for name, value in (inputs or {}).items():
            setattr(result, f"_input_{name}", value)
            for g in obj._INPUT_GROUPS[name]:
                result._valid[g] = False
        return result

    @staticmethod
    def inputs(obj: Any, names: Any = None) -> dict[str, Any]:
        """Values of the inputs of an instance, by name (all of them by default)."""
        names = obj._INPUTS if names is None else names
        return {name: getattr(obj, f"_input_{name}") for name in names}

    def _changed(self, other: Any) -> set[str]:
        """Inputs that a copy has set."""
        return {
            name
            for name in self.obj._INPUTS
            if getattr(other, f"_input_{name}") is not getattr(self.obj, f"_input_{name}")
        }

    def _keep(self, copies: list[Any]) -> None:
        """Invalidate the groups that a copy invalidated or recomputed."""
        obj = self.obj
        for g, values in enumerate(obj._GROUP_VALUES):
            if not obj._valid[g]:
                continue
            for other in copies:
                if not other._valid[g] or any(
                    getattr(other, v) is not getattr(obj, v) for v in values
                ):
                    obj._valid[g] = False
                    break

    def cond(
        self,
        predicate: Any,
        true_branch: Callable[[Any, Any], Any],
        false_branch: Callable[[Any, Any], Any],
        scalars: Any = (),
    ) -> Any:
        """``lax.cond`` on the instance.

        Args:
            predicate (Any): boolean scalar.
            true_branch (Callable[[Any, Any], Any]): ``f(obj, scalars) -> scalars``; may call the
                instance's methods.
            false_branch (Callable[[Any, Any], Any]): the same, for the other case.
            scalars (Any): pytree of scalars passed to the branches.

        Returns:
            Any: the scalars returned by the branch taken.
        """
        predicate = jnp.asarray(predicate, dtype=bool)
        copies: list[Any] = []
        active = getattr(self.obj, "_active", True)

        def branch(function: Callable[[Any, Any], Any], taken: Any) -> Callable[[Any], Any]:
            def run(scalars: Any) -> Any:
                other = self.view(self.obj)
                # under vmap both branches run for every problem: the loops inside a branch stop
                # at once for the problems that do not take it
                other._active = active & taken
                result = _scalars(function(other, scalars))
                copies.append(other)
                return self.inputs(other), result

            return run

        inputs, result = jax.lax.cond(
            predicate,
            branch(true_branch, predicate),
            branch(false_branch, ~predicate),
            _scalars(scalars),
        )
        changed = set().union(*(self._changed(other) for other in copies))
        self._keep(copies)
        for name in changed:
            setattr(self.obj, f"_input_{name}", inputs[name])
            for g in self.obj._INPUT_GROUPS[name]:
                self.obj._valid[g] = False
        return result

    def when(self, predicate: Any, function: Callable[[Any], None]) -> None:
        """Call ``function(obj)`` (sets and copies) only when ``predicate`` holds."""

        def run(obj: Any, scalars: Any) -> Any:
            function(obj)
            return ()

        self.cond(predicate, run, lambda obj, scalars: ())

    def while_loop(
        self,
        condition: Callable[[Any], Any],
        body: Callable[[Any, Any], Any],
        scalars: Any,
    ) -> Any:
        """``lax.while_loop`` on the instance.

        Args:
            condition (Callable[[Any], Any]): ``c(scalars) -> bool`` (on the scalars only).
            body (Callable[[Any, Any], Any]): ``f(obj, scalars) -> scalars``; may call the
                instance's methods.
            scalars (Any): pytree of the loop's scalars.

        Returns:
            Any: the scalars at the end of the loop.
        """
        scalars = _scalars(scalars)

        def probe(scalars: Any) -> Any:
            other = self.view(self.obj)
            body(other, scalars)
            return sorted(self._changed(other))

        changed: list[str] = []

        def record(scalars: Any) -> Any:
            changed.extend(probe(scalars))
            return ()

        jax.eval_shape(record, scalars)  # finds the inputs that the body sets

        def run(carry: Any) -> Any:
            inputs, scalars = carry
            other = self.view(self.obj, inputs)
            scalars = _scalars(body(other, scalars))
            return self.inputs(other, changed), scalars

        active = getattr(self.obj, "_active", True)

        def test(carry: Any) -> Any:
            # False for the problems of a batch whose enclosing branch is not taken
            return condition(carry[1]) & active

        start = (self.inputs(self.obj, changed), scalars)
        inputs, scalars = jax.lax.while_loop(test, run, start)
        for name in changed:
            setattr(self.obj, f"_input_{name}", inputs[name])
            for g in self.obj._INPUT_GROUPS[name]:
                self.obj._valid[g] = False
        return scalars


def _solve_traced(
    obj: Any,
    options: OptimizeOptions,
    sizes: tuple[int, int, int],
    variant: str,
    inertia_desired: tuple[int, ...] | None,
    mu0: Any,
    max_iter: Any,
    add_eye: Any,
) -> dict[str, jax.Array]:
    """The steps of ``ipm_solve`` on an instance whose inputs are traced values.

    Args:
        obj (Any): the instance (a copy, changed by the solve).
        options (OptimizeOptions): the options.
        sizes (tuple[int, int, int]): ``nU``, ``nG``, ``nF``.
        variant (str): ``"optimize"``, ``"equilibrium"`` or ``"minmax"``.
        inertia_desired (tuple[int, ...] | None): for a min-max, or an optimization with matrix
            inequalities, the desired inertia; ``None`` for ``(nU, nF + nG)``.
        mu0 (Any): initial barrier parameter.
        max_iter (Any): maximum number of iterations.
        add_eye (Any): initial multiples of the identity (u, d, eq), shape (3,).

    Returns:
        dict[str, jax.Array]: ``reason``, ``iterations`` (Newton steps) and the values of
        :data:`~pytenscalc.solvers.result.VALUES` (NaN for those that the problem lacks).
    """
    equilibrium = variant == "equilibrium"
    minmax = variant == "minmax"
    nU, nG, nF = sizes
    traced = _Traced(obj)
    set_add_eye = options.adds_multiples
    adjust_add_eye = options.adjusts_multiples
    use_inertia = options.regularization == "inertia"
    # the direction is a variable, which the loop computes (_compute_direction)
    stored_direction = equilibrium or options.factorization == "lu"
    inertia_refinement = options.inertia_refinement
    tolerance_d = getattr(options, "regularization_tolerance_max", np.inf)
    alpha_min = options.min_step
    alpha_max = options.max_step
    mu0 = _scalar(mu0)
    add_eye = jnp.asarray(add_eye, dtype=FLOAT)
    nan = jnp.asarray(jnp.nan, dtype=FLOAT)
    add_eye_u, add_eye_d, add_eye_eq = nan, nan, nan
    if set_add_eye:
        add_eye_u, add_eye_d, add_eye_eq = add_eye[0], add_eye[1], add_eye[2]
        if minmax:
            obj._set_add_eye_d(add_eye_d)
        obj._set_add_eye_u(add_eye_u)
        obj._set_add_eye_eq(add_eye_eq)
        if inertia_refinement:
            # the rule starts from 0; the matrix keeps the values given until the first step
            add_eye_u = add_eye_d = _scalar(0.0)
    positive_desired, negative_desired = (inertia_desired or (nU, nF + nG))[:2]
    pivots_desired = (positive_desired, negative_desired)
    if minmax:
        assert inertia_desired is not None
        pivots_desired = _pivots_desired(inertia_desired)
    checks_signs = checks_signs_at_exit(variant, options)
    if checks_signs and nF > 0:
        obj._set_add_eye_ineq(_scalar(0.0))

    obj._init_primal()
    violated = jnp.asarray(False)
    if nF > 0:
        violated = ~(obj._get_min_inequality_unscaled() > 0)
    scale = _scalar(1.0)
    if options.scale_cost:
        obj._scale_cost()
        scale = obj._get_scale_cost()
    zero_cost = jnp.isinf(scale)
    refused = violated | zero_cost
    desired_gap = scale * options.gap_tolerance
    desired_gradient = scale * options.gradient_tolerance
    mu_min = _scalar(0.0)
    if nF > 0:
        if options.scale_inequalities:
            traced.when(~refused, lambda o: o._scale_inequalities())
        obj._set_mu(mu0)
        mu_min = desired_gap / nF / 2
        traced.when(~refused, lambda o: o._init_dual_inequalities())
    if nG > 0:
        if equilibrium or minmax:
            traced.when(~refused, lambda o: o._init_dual_equalities())
        else:
            traced.when(~refused, lambda o: o._init_dual_equalities_least_squares())

    # the loop's scalars
    start = {
        # a start that violates the inequalities stops with 0 Newton steps
        "iteration": jnp.where(refused, 1, 0),
        "reason": jnp.where(
            violated,
            int(ExitReason.VIOLATED_INEQUALITIES),
            jnp.where(zero_cost, int(ExitReason.CANNOT_SCALE_COST), int(ExitReason.SUCCESS)),
        ),
        "done": refused,
        "mu": mu0,
        "add_eye_u": add_eye_u,
        "add_eye_d": add_eye_d,
        "add_eye_eq": add_eye_eq,
        "alpha_primal": 0.0,
        "alpha_dual_eq": 0.0,
        "alpha_dual_ineq": 0.0,
    }

    def get_curvature(o: Any) -> Any:
        """The curvature along the direction for the multiples set now."""
        if stored_direction:
            compute_direction(o)
        return o._get_curvature()

    def raise_while_nan(o: Any, add_eye_u: Any, add_eye_eq: Any) -> tuple[Any, Any]:
        """``ipm_solver._raise_while_nan``: the multiples raised while a zero pivot makes the
        curvature NaN."""

        def condition(c: Any) -> Any:
            room = (c["u"] < ADD_EYE_U_MAX) | (c["eq"] < ADD_EYE_EQ_MAX)
            return jnp.isnan(c["curvature"]) & room

        def body(o: Any, c: Any) -> Any:
            u = jnp.minimum(10 * jnp.maximum(c["u"], ADD_EYE_MIN), ADD_EYE_U_MAX)
            eq = jnp.minimum(10 * jnp.maximum(c["eq"], ADD_EYE_MIN), ADD_EYE_EQ_MAX)
            o._set_add_eye_u(u)
            o._set_add_eye_eq(eq)
            return {"curvature": get_curvature(o), "u": u, "eq": eq}

        c = {"curvature": get_curvature(o), "u": add_eye_u, "eq": add_eye_eq}
        c = _Traced(o).while_loop(condition, body, c)
        return c["u"], c["eq"]

    def adjust_optimize(o: Any, s: dict[str, Any]) -> dict[str, Any]:
        o._set_add_eye_u(s["add_eye_u"])
        o._set_add_eye_eq(s["add_eye_eq"])
        add_eye_u, add_eye_eq = s["add_eye_u"], s["add_eye_eq"]
        curvature = get_curvature(o)
        is_nan = jnp.isnan(curvature)  # a zero pivot
        positive = negative = _scalar(-1)
        if use_inertia:

            def inertia(o: Any, _: Any) -> Any:
                return tuple(jnp.round(v).astype(INT) for v in o._get_hessian_inertia())

            positive, negative = _Traced(o).cond(
                curvature <= 0, inertia, lambda o, _: (_scalar(-1), _scalar(-1))
            )
        direction_error = o._get_direction_error()
        good = curvature > 0
        if use_inertia:
            good = good | ((positive == positive_desired) & (negative == negative_desired))
        small = direction_error < MAX_DIRECTION_ERROR
        large = direction_error > MAX_DIRECTION_ERROR
        # good: shrink or grow, set at the next iteration
        u_good = jnp.where(
            (add_eye_u > ADD_EYE_MIN) & small, jnp.maximum(0.75 * add_eye_u, ADD_EYE_MIN), add_eye_u
        )
        eq_good = jnp.where(
            (add_eye_eq > ADD_EYE_MIN) & small,
            jnp.maximum(0.75 * add_eye_eq, ADD_EYE_MIN),
            add_eye_eq,
        )
        u_good = jnp.where(
            (u_good < ADD_EYE_U_MAX) & large, jnp.minimum(10 * u_good, ADD_EYE_U_MAX), u_good
        )
        eq_good = jnp.where(
            (eq_good < ADD_EYE_EQ_MAX) & large, jnp.minimum(10 * eq_good, ADD_EYE_EQ_MAX), eq_good
        )
        # negative curvature, or NaN: grow, set now
        if not use_inertia:
            grow = (curvature < 0) | is_nan
            factor_u = factor_eq = 10.0
        else:
            missing = (positive < positive_desired) | (negative < negative_desired)
            grow = ((curvature < 0) & missing) | is_nan
            factor_u = jnp.where(is_nan | (positive < positive_desired), 10.0, 2.0)
            factor_eq = jnp.where(~is_nan & (positive < positive_desired), 2.0, 10.0)
        u_grow = jnp.where(
            add_eye_u < ADD_EYE_U_MAX,
            jnp.minimum(factor_u * jnp.maximum(add_eye_u, ADD_EYE_MIN), ADD_EYE_U_MAX),
            add_eye_u,
        )
        eq_grow = jnp.where(
            add_eye_eq < ADD_EYE_EQ_MAX,
            jnp.minimum(factor_eq * jnp.maximum(add_eye_eq, ADD_EYE_MIN), ADD_EYE_EQ_MAX),
            add_eye_eq,
        )
        new_u = jnp.where(good, u_good, jnp.where(grow, u_grow, add_eye_u))
        new_eq = jnp.where(good, eq_good, jnp.where(grow, eq_grow, add_eye_eq))
        s = {**s, "add_eye_u": new_u, "add_eye_eq": new_eq}
        # the grown values are set by the caller, only when they grow (see step)
        return s, ~good & grow, u_grow, eq_grow

    refinement_steps, refinement_tolerance = 0, 0.0
    if options.refines_direction:
        refinement_steps = options.lu_refinement_steps
        refinement_tolerance = options.lu_refinement_tolerance
    elif inertia_refinement:
        refinement_steps = options.refinement_steps
        refinement_tolerance = options.refinement_tolerance

    def compute_direction(o: Any) -> Any:
        """The Newton direction (equilibrium, LU, or ``regularization="inertia_refinement"``), refined only while
        its residual is large; returns the relative residual (``None`` without refinement in an
        equilibrium or with LU)."""
        o._compute_direction()
        if refinement_steps == 0:
            return o._get_relative_direction_error() if inertia_refinement else None

        def condition(c: Any) -> Any:
            return (c["k"] < refinement_steps) & (c["error"] > refinement_tolerance)

        def body(o: Any, c: Any) -> Any:
            o._refine_direction()
            return {"k": c["k"] + 1, "error": o._get_relative_direction_error()}

        c = {"k": 0, "error": o._get_relative_direction_error()}
        return _Traced(o).while_loop(condition, body, c)["error"]

    def adjust_separate(o: Any, s: dict[str, Any]) -> dict[str, Any]:
        """``ipm_solver._inertia_refinement``, its two loops as one: each pass factors the matrices
        once, and either grows one multiple or computes the direction."""
        last_u, last_d = s["add_eye_u"], s["add_eye_d"]
        tries = MINMAX_SEPARATE_TRIES if minmax else INERTIA_TRIES
        convex = options.skips_inertia
        # as smallest_multiple with the scale of the cost, a traced value here
        floor = smallest_multiple(options, minmax)
        if floor and options.scale_cost:
            largest = smallest_multiple(options, minmax, math.inf)
            floor = jnp.minimum(options.threshold(MINMAX_DELTA_FLOOR) * scale, largest)
        if minmax:
            assert inertia_desired is not None
            positive, negative, positive_d, negative_d = _pivots_desired(inertia_desired)
        else:
            positive, negative, positive_d, negative_d = positive_desired, negative_desired, 0, 0

        smallest_eq = jnp.maximum(
            DELTA_G_MU["minmax" if minmax else "optimize"] * (s["mu"] if nF > 0 else 0.0),
            DELTA_G_FLOOR,
        )

        def first(last: Any) -> Any:
            smaller = last / DELTA_U_SHRINK
            return jnp.where(smaller >= jnp.maximum(DELTA_U_MIN, floor), smaller, floor)

        def larger(delta: Any, last: Any, growths: Any) -> Any:
            first = (growths == 1) & (last <= floor)
            factor = jnp.where(first, DELTA_U_FIRST_GROWTH, DELTA_U_GROWTH)
            smallest = jnp.maximum(last / DELTA_U_SHRINK, DELTA_U_START)
            return jnp.where(delta <= floor, smallest, delta * factor)

        def set_multiples(o: Any, c: Any) -> None:
            o._set_add_eye_u(c["add_eye_u"])
            if minmax:
                o._set_add_eye_d(c["add_eye_d"])
            o._set_add_eye_eq(c["add_eye_eq"])

        def body(o: Any, c: Any) -> Any:
            # NaN counts (the factorization met a zero pivot) are 0: a wrong inertia
            positive_u, negative_u = positive, negative
            if not convex:
                counts = (jnp.nan_to_num(v, nan=0.0) for v in o._get_hessian_inertia())
                positive_u, negative_u = counts
            right_d = jnp.asarray(True)
            grow_d = grow_eq_d = jnp.asarray(False)
            u, d, eq = c["add_eye_u"], c["add_eye_d"], c["add_eye_eq"]
            if minmax:
                counts = (jnp.nan_to_num(v, nan=0.0) for v in o._get_hessian_d_inertia())
                found_positive_d, found_negative_d = counts
                grow_d = (found_negative_d < negative_d) & (d < DELTA_U_MAX)
                grow_eq_d = ~grow_d & (found_positive_d < positive_d) & (eq < ADD_EYE_EQ_MAX)
                right_d = ~grow_d & ~grow_eq_d
            grow_u = right_d & (positive_u < positive) & (u < DELTA_U_MAX)
            grow_eq = right_d & ~grow_u & (negative_u < negative) & (eq < ADD_EYE_EQ_MAX)
            zero_pivot = jnp.asarray(False)
            if minmax:
                restart = jnp.asarray(False)
                # a zero pivot, and NaN after it: says nothing about the curvature
                incomplete = positive_u + negative_u < positive + negative
                zero_pivot = right_d & incomplete & (c["zero_pivots"] < DELTA_G_TRIES)
                grow_u, grow_eq = grow_u & ~zero_pivot, grow_eq | zero_pivot
            else:  # after a few increases, back to the first value, and the Hessian's grows
                restart = grow_eq & (c["growths_eq"] >= DELTA_G_TRIES)
                grow_u = grow_u | (restart & (u < DELTA_U_MAX))
            grow_eq = grow_eq | grow_eq_d
            grow = (grow_d | grow_u | grow_eq) & (c["k"] < tries)

            def grow_one(o: Any, c: Any) -> Any:
                c = {
                    **c,
                    "k": c["k"] + 1,
                    "add_eye_u": jnp.where(grow_u, larger(u, last_u, c["growths"]), u),
                    "add_eye_d": jnp.where(grow_d, larger(d, last_d, c["growths_d"]), d),
                    "add_eye_eq": jnp.where(
                        restart, smallest_eq, jnp.where(grow_eq, DELTA_G_GROWTH * eq, eq)
                    ),
                    "growths": c["growths"] + grow_u,
                    "growths_eq": c["growths_eq"] + grow_eq,
                    "growths_d": c["growths_d"] + grow_d,
                    "zero_pivots": c["zero_pivots"] + zero_pivot,
                }
                set_multiples(o, c)
                return c

            # a convex problem gets more tries, only for a zero pivot
            attempts = ZERO_PIVOT_TRIES if convex else DELTA_G_TRIES

            def direction(o: Any, c: Any) -> Any:
                error = compute_direction(o)
                stop = (
                    (error <= MAX_REFINED_ERROR)
                    | (c["retry"] == attempts)
                    | ((c["retry"] >= DELTA_G_TRIES) & ~jnp.isnan(error))
                    | (eq >= ADD_EYE_EQ_MAX)
                )
                kept = stop | (c["retry"] >= DELTA_G_TRIES)
                eq_next = jnp.where(kept, eq, DELTA_G_GROWTH * eq)
                o._set_add_eye_eq(eq_next)
                if convex:  # a zero pivot, that the counts would have shown
                    singular = ~stop & jnp.isnan(error)
                    u_next = jnp.where(singular, larger(u, last_u, c["growths"]), u)
                    o._set_add_eye_u(u_next)
                    c = {**c, "add_eye_u": u_next, "growths": c["growths"] + singular}
                return {
                    **c, "k": 0, "retry": c["retry"] + ~stop, "stop": stop, "add_eye_eq": eq_next,
                }  # fmt: skip

            return _Traced(o).cond(grow, grow_one, direction, c)

        c = {
            "k": 0,
            "retry": 0,
            "stop": False,
            "growths": 0,
            "growths_eq": 0,
            "growths_d": 0,
            "zero_pivots": 0,
            "add_eye_u": first(last_u),
            "add_eye_d": first(last_d) if minmax else last_d,
            "add_eye_eq": smallest_eq,
        }
        set_multiples(o, c)
        c = _Traced(o).while_loop(lambda c: ~c["stop"], body, c)
        c = {k: c[k] for k in ("add_eye_u", "add_eye_d", "add_eye_eq")}
        if minmax and options.repel_wrong_inertia:

            def right_inertia(o: Any, c: Any, fraction: Any) -> tuple[Any, Any]:
                o._set_add_eye_u(jnp.maximum(fraction * c["add_eye_u"], floor))
                o._set_add_eye_d(jnp.maximum(fraction * c["add_eye_d"], floor))
                found = jnp.nan_to_num(o._get_hessian_inertia()[0], nan=0.0)
                found_d = jnp.nan_to_num(o._get_hessian_d_inertia()[1], nan=0.0)
                return found.astype(int) == positive, found_d >= negative_d

            def repel(o: Any, c: Any) -> Any:
                """``ipm_solver._repel_wrong_inertia``."""

                def shrink(o: Any, r: Any) -> Any:
                    fraction = REPEL_FRACTION * r["fraction"]
                    return {"fraction": fraction, "block": right_inertia(o, c, fraction)[1]}

                def grow(o: Any, r: Any) -> Any:
                    add_eye_u = jnp.maximum(REPEL_GROWTH * r["add_eye_u"], DELTA_U_START)
                    grown = {**c, "add_eye_u": add_eye_u}
                    return {"add_eye_u": add_eye_u, "whole": right_inertia(o, grown, fraction)[0]}

                whole, block = right_inertia(o, c, 0.0)
                line_7 = whole & ~block
                r = {"fraction": REPEL_FRACTION, "block": right_inertia(o, c, REPEL_FRACTION)[1]}
                r = _Traced(o).while_loop(
                    lambda r: line_7 & r["block"] & (r["fraction"] > REPEL_FRACTION_MIN), shrink, r
                )
                fraction = r["fraction"]
                r = {"add_eye_u": c["add_eye_u"], "whole": right_inertia(o, c, fraction)[0]}
                r = _Traced(o).while_loop(
                    lambda r: line_7 & r["whole"] & (r["add_eye_u"] < DELTA_U_MAX), grow, r
                )
                c = {**c, "add_eye_u": r["add_eye_u"]}
                set_multiples(o, c)
                compute_direction(o)
                return c

            c = _Traced(o).cond(c["add_eye_d"] > floor, repel, lambda o, c: c, c)
        return {**s, **c}

    def adjust_minmax(o: Any, s: dict[str, Any]) -> dict[str, Any]:
        o._set_add_eye_u(s["add_eye_u"])
        o._set_add_eye_d(s["add_eye_d"])
        o._set_add_eye_eq(s["add_eye_eq"])

        def condition(c: Any) -> Any:
            return (c["k"] < MINMAX_INERTIA_TRIES) & ~c["stop"]

        def body(o: Any, c: Any) -> Any:
            u, d, eq = c["add_eye_u"], c["add_eye_d"], c["add_eye_eq"]
            direction_error = o._get_direction_error()
            negative_d = jnp.round(o._get_hessian_d_inertia()[1]).astype(INT)
            positive_u = jnp.round(o._get_hessian_inertia()[0]).astype(INT)
            ok = (
                (positive_u == positive_desired)
                & (negative_d == negative_desired)
                & (direction_error <= MAX_DIRECTION_ERROR)
            )
            change_u = (positive_u < positive_desired) & (u < ADD_EYE_U_MAX)
            change_d = (negative_d < negative_desired) & (d < ADD_EYE_U_MAX)
            change_eq = ~(direction_error <= MAX_DIRECTION_ERROR) & (eq < ADD_EYE_EQ_MAX)  # or NaN
            grown_u = jnp.where(change_u, jnp.minimum(10 * u, ADD_EYE_U_MAX), u)
            grown_d = jnp.where(change_d, jnp.minimum(10 * d, ADD_EYE_U_MAX), d)
            grown_eq = jnp.where(change_eq, jnp.minimum(10 * eq, ADD_EYE_EQ_MAX), eq)
            # ok: shrink, set at the next iteration; else grow, set now
            o._set_add_eye_u(jnp.where(ok, u, grown_u))
            o._set_add_eye_d(jnp.where(ok, d, grown_d))
            o._set_add_eye_eq(jnp.where(ok, eq, grown_eq))
            return {
                "k": c["k"] + 1,
                "stop": ok | ~(change_u | change_d | change_eq),
                "add_eye_u": jnp.where(ok, jnp.maximum(0.75 * u, ADD_EYE_MIN), grown_u),
                "add_eye_d": jnp.where(ok, jnp.maximum(0.75 * d, ADD_EYE_MIN), grown_d),
                "add_eye_eq": jnp.where(ok, jnp.maximum(0.75 * eq, ADD_EYE_MIN), grown_eq),
            }

        c = {"k": 0, "stop": False, **{k: s[k] for k in ("add_eye_u", "add_eye_d", "add_eye_eq")}}
        c = _Traced(o).while_loop(condition, body, c)
        return {**s, **{k: c[k] for k in ("add_eye_u", "add_eye_d", "add_eye_eq")}}

    def line_search(o: Any, s: dict[str, Any]) -> Any:
        """``alpha_primal`` and whether the inequalities were NaN even at the smallest step (a NaN
        direction); NaN at a longer step counts as outside, as a negative value."""
        alpha_primal, alpha_dual_ineq = o._get_max_alphas()
        if options.same_step:
            alpha_primal = jnp.where(alpha_dual_ineq < alpha_primal, alpha_dual_ineq, alpha_primal)
        alpha_primal = STEP_BACK * alpha_primal
        alpha_top = jnp.minimum(alpha_primal, alpha_max)

        def search(o: Any, _: Any) -> Any:
            alpha = alpha_top / STEP_BACK
            o._set_alpha_primal(alpha)
            ineq = o._get_min_inequality()
            alpha = STEP_BACK * alpha
            o._set_alpha_primal(alpha)
            ineq1 = o._get_min_inequality()

            def backtrack(o: Any, _: Any) -> Any:
                o._set_alpha_primal(alpha_min / STEP_BACK)
                ineq = o._get_min_inequality()

                def halve(o: Any, _: Any) -> Any:
                    def condition(c: Any) -> Any:
                        return (c["alpha"] >= alpha_min) & ~c["stop"]

                    def body(o: Any, c: Any) -> Any:
                        alpha = c["alpha"]
                        o._set_alpha_primal(alpha)
                        ineq = o._get_min_inequality()
                        o._set_alpha_primal(STEP_BACK * alpha)
                        ineq1 = o._get_min_inequality()
                        stop = (ineq > 0) & (ineq1 > ineq / 10)
                        alpha = jnp.where(
                            stop,
                            STEP_BACK * alpha,
                            jnp.where(ineq > 0, STEP_BACK * alpha, alpha) / 2,
                        )
                        return {"alpha": alpha, "stop": stop}

                    c = {"alpha": alpha_top * 0.95, "stop": False}
                    c = _Traced(o).while_loop(condition, body, c)
                    return jnp.where(c["alpha"] < alpha_min, 0.0, c["alpha"])

                alpha = _Traced(o).cond(ineq > 0, halve, lambda o, _: 0.0)
                return alpha, jnp.isnan(ineq)

            # rounding decides the sign on the boundary (ipm_solver.py)
            inside = (ineq > -1e-6 * ineq1) & (ineq1 > jnp.maximum(ineq / 10, 0.0))
            return _Traced(o).cond(~inside, backtrack, lambda o, _: (alpha, False))

        alpha, is_nan = _Traced(o).cond(alpha_top >= alpha_min, search, lambda o, _: (0.0, False))
        o._set_alpha_primal(alpha)
        return alpha, alpha_dual_ineq, is_nan

    def step(o: Any, s: dict[str, Any]) -> dict[str, Any]:
        """The iteration after the exit tests: the multiples of the identity, the step, mu."""
        if inertia_refinement:
            s = adjust_separate(o, s)
        elif adjust_add_eye and minmax:
            s = adjust_minmax(o, s)
        elif adjust_add_eye:
            s, grow_now, u_grow, eq_grow = adjust_optimize(o, s)

            # Setting the multiples of the identity invalidates the factorization of the Newton
            # matrix, so they are set only when they grow, and the rest of the step runs in both
            # branches: the branch that does not set them reuses the factorization.
            def grow(o: Any, s: Any) -> Any:
                o._set_add_eye_u(u_grow)
                o._set_add_eye_eq(eq_grow)
                add_eye_u, add_eye_eq = raise_while_nan(o, u_grow, eq_grow)
                return move(o, {**s, "add_eye_u": add_eye_u, "add_eye_eq": add_eye_eq})

            return _Traced(o).cond(grow_now, grow, move, s)
        elif stored_direction:
            compute_direction(o)
        return move(o, s)

    def move(o: Any, s: dict[str, Any]) -> dict[str, Any]:
        """The step after the multiples of the identity: the line search, the update, mu."""
        norminf_grad, norminf_eq = s["norminf_grad"], s["norminf_eq"]
        s = {k: v for k, v in s.items() if k not in ("norminf_grad", "norminf_eq")}
        if nF == 0:
            o._set_alpha_primal(alpha_max)
            if nG > 0:
                o._set_alpha_dual_equalities(alpha_max)
            o._update_primal_dual()
            return s
        alpha_primal, alpha_dual_ineq, is_nan = line_search(o, s)

        def update(o: Any, s: Any) -> Any:
            if options.same_step:
                alpha_dual_eq = alpha_dual_ineq_ = alpha_primal
            else:
                alpha_dual_ineq_ = jnp.minimum(STEP_BACK * alpha_dual_ineq, alpha_max)
                alpha_dual_eq = alpha_max if equilibrium else alpha_dual_ineq_
            if nG > 0:
                o._set_alpha_dual_equalities(alpha_dual_eq)
            o._set_alpha_dual_inequalities(alpha_dual_ineq_)
            o._update_primal_dual()
            mu = s["mu"]
            mu_error = mu_error_multiple(variant, options) * mu
            small_grad = norminf_grad <= jnp.maximum(
                jnp.maximum(1e-4 if variant == "optimize" else 1e-3, desired_gradient), mu_error
            )
            small_eq = (
                True
                if nG == 0
                else norminf_eq <= jnp.maximum(max(1e-5, options.equalities_tolerance), mu_error)
            )
            aggressive = (alpha_primal > alpha_max / 2) & small_grad & small_eq
            restart = ~aggressive & (alpha_primal < 0.1)
            conservative = ~aggressive & ~restart
            if not equilibrium:
                conservative = conservative & (alpha_primal > 0.99) & small_eq
            mu = jnp.where(
                aggressive,
                jnp.maximum(mu_min, jnp.minimum(options.mu_factor_fast * mu, mu**1.5)),
                jnp.where(
                    restart,
                    jnp.minimum(mu0, 1.1 * mu),
                    jnp.where(conservative, jnp.maximum(mu * options.mu_factor_slow, mu_min), mu),
                ),
            )
            o._set_mu(mu)
            _Traced(o).when(restart, lambda o: o._init_dual_inequalities())
            stalled = (
                (alpha_primal < alpha_min)
                & (alpha_dual_ineq_ < alpha_min)
                & (alpha_dual_eq < alpha_min)
            )
            mu = jnp.where(stalled, jnp.maximum(mu / options.mu_factor_slow, mu_min), mu)
            o._set_mu(mu)
            return {
                **s,
                "mu": mu,
                "alpha_primal": alpha_primal,
                "alpha_dual_ineq": alpha_dual_ineq_,
                "alpha_dual_eq": alpha_dual_eq,
            }

        def stop_nan(o: Any, s: Any) -> Any:
            return {**s, "reason": int(ExitReason.NAN), "done": True, "alpha_primal": alpha_primal}

        return _Traced(o).cond(is_nan, stop_nan, update, s)

    def has_inertia(o: Any) -> Any:
        """``ipm_solver._has_inertia``."""
        counts = [*o._get_hessian_inertia(), *(o._get_hessian_d_inertia() if minmax else ())]
        found = [jnp.nan_to_num(v, nan=0.0).astype(INT) for v in counts]
        return functools.reduce(
            jnp.logical_and, [v == n for v, n in zip(found, pivots_desired, strict=True)]
        )

    def right_inertia_at_exit(o: Any, multiple: Any) -> Any:
        """``ipm_solver._right_inertia_at_exit``; ``multiple`` is one of ``DELTA_G_EXIT``."""
        o._set_add_eye_u(options.regularization_tolerance)
        if minmax:
            o._set_add_eye_d(tolerance_d)
        right = jnp.asarray(False)
        kept = _scalar(0.0)  # the multiple of the inequalities
        for delta_f in (0.0, options.threshold(DELTA_F_EXIT)) if nF > 0 else (0.0,):
            if nF > 0:
                kept = jnp.where(right, kept, delta_f)
                o._set_add_eye_ineq(kept)
            for delta_g in DELTA_G_EXIT:
                delta_g = jnp.where(right, multiple, options.threshold(delta_g))
                o._set_add_eye_eq(delta_g)
                right = right | has_inertia(o)
                multiple = delta_g
        if nF > 0:
            o._set_add_eye_ineq(jnp.where(right, kept, 0.0))
        return right

    def accepted_gap(o: Any) -> Any:
        """The tolerance on the gap, or what rounding can leave when the cost is larger."""
        costs = o._get_costs() if equilibrium else (o._get_cost(),)
        rounded = GAP_ROUNDING * jnp.max(jnp.abs(jnp.stack(costs)))
        return jnp.where(jnp.isfinite(rounded), jnp.maximum(desired_gap, rounded), desired_gap)

    def iteration(o: Any, s: dict[str, Any]) -> dict[str, Any]:
        s = {**s, "iteration": s["iteration"] + 1}
        norminf_grad = o._get_norminf_gradient()
        norminf_eq = o._get_norminf_equalities() if nG > 0 else _scalar(0.0)
        gap = ineq = dual = _scalar(1.0)
        if nF > 0:
            gap, ineq, dual = o._get_gap_min_inequality_min_dual()
        converged = norminf_grad <= desired_gradient
        if nF > 0:
            converged = converged & (gap <= accepted_gap(o))
        if nG > 0:
            converged = converged & (norminf_eq <= options.equalities_tolerance)
        if adjust_add_eye:
            small = s["add_eye_u"] <= options.regularization_tolerance
            if minmax:
                small = small & (s["add_eye_d"] <= tolerance_d)
            if checks_signs:
                small = _Traced(o).cond(
                    converged & ~small,
                    right_inertia_at_exit,
                    lambda o, multiple: small,
                    _scalar(options.threshold(DELTA_G_EXIT[0])),
                )
                s = {
                    **s,
                    "add_eye_u": jnp.where(
                        small,
                        jnp.minimum(s["add_eye_u"], options.regularization_tolerance),
                        s["add_eye_u"],
                    ),
                }
                if minmax:
                    smaller_d = jnp.minimum(s["add_eye_d"], tolerance_d)
                    s["add_eye_d"] = jnp.where(small, smaller_d, s["add_eye_d"])
            converged = converged & small
        conditions = [s["iteration"] > max_iter, jnp.isnan(norminf_grad)]
        reasons = [int(ExitReason.MAX_ITERATIONS), int(ExitReason.NAN)]
        if nF > 0:
            conditions += [ineq <= 0, dual <= 0]
            reasons += [int(ExitReason.VIOLATED_INEQUALITIES), int(ExitReason.NEGATIVE_DUAL)]
        conditions.append(converged)
        reasons.append(int(ExitReason.SUCCESS))
        stop = functools.reduce(jnp.logical_or, conditions)
        reason = jnp.select(conditions, reasons, int(ExitReason.SUCCESS))
        s = {**s, "norminf_grad": norminf_grad, "norminf_eq": norminf_eq}

        def finish(o: Any, s: Any) -> Any:
            s = {k: v for k, v in s.items() if k not in ("norminf_grad", "norminf_eq")}
            return {**s, "reason": reason, "done": True}

        return _Traced(o).cond(stop, finish, step, s)

    scalars = traced.while_loop(lambda s: ~s["done"], iteration, start)
    reason = scalars["reason"]
    iterations = scalars["iteration"]

    values = {name: nan for name in VALUES}
    values["gradient"] = obj._get_norminf_gradient()
    values["gradient_tolerance"] = desired_gradient
    if nG > 0:
        values["equalities"] = obj._get_norminf_equalities()
    if nF > 0:
        values["gap"] = obj._get_gap_min_inequality_min_dual()[0]
        # as the other loops, the option's when the gap meets it
        values["gap_tolerance"] = jnp.where(
            values["gap"] > desired_gap, accepted_gap(obj), desired_gap
        )
        values["mu"] = scalars["mu"]
        values["step"] = jnp.maximum(
            scalars["alpha_primal"],
            jnp.maximum(scalars["alpha_dual_ineq"], scalars["alpha_dual_eq"]),
        )
    values["regularization"] = scalars["add_eye_u"]
    values["regularization_max"] = scalars["add_eye_d"]
    if options.check_inertia and not equilibrium:
        # a stationary point is a local solution only with its inertia (not in TensCalc)
        wrong = obj._get_wrong_inertia()  # NaN: the factorization failed, not checked
        solved = reason == int(ExitReason.SUCCESS)
        if checks_signs:
            # the signs of the pivots do not depend on the scales of the problem
            # (first with the last multiples, already factored: the outputs read them)
            right = has_inertia(obj)
            wrong = ~traced.cond(
                solved & (wrong >= 0) & ~right,
                right_inertia_at_exit,
                lambda o, multiple: jnp.asarray(True),
                _scalar(options.threshold(DELTA_G_EXIT[0])),
            )
        else:
            wrong = wrong > 0
        reason = jnp.where(solved & wrong, int(ExitReason.WRONG_INERTIA), reason)
    # the loop stops at the start of an iteration, or inside it before the step
    return {"reason": reason, "iterations": iterations - 1, **values}


def _jax_solve_function(obj: Any, variant: str) -> Callable[..., Any]:
    """The jitted solve of a solver class: ``f(inputs, mu0, max_iter, add_eye) -> (inputs,
    result, outputs)``, kept on the class, with the ``result`` of :func:`_solve_traced`."""
    cls = type(obj)
    cached = cls.__dict__.get("_jax_solve")
    if cached is not None:
        return cached
    options = obj.options
    sizes = tuple(obj.sizes)
    inertia_desired = getattr(obj, "inertia_desired", None)
    inertia_desired = None if inertia_desired is None else tuple(inertia_desired)
    has_outputs = bool(obj.output_names)
    template = _Traced.view(obj)

    def solve(inputs: dict[str, Any], mu0: Any, max_iter: Any, add_eye: Any) -> Any:
        view = _Traced.view(template)
        view._valid = [False] * len(view._valid)
        for name, value in inputs.items():
            setattr(view, f"_input_{name}", value)
        result = _solve_traced(
            view, options, sizes, variant, inertia_desired, mu0, max_iter, add_eye
        )
        outputs = view._get_outputs() if has_outputs else ()
        return _Traced.inputs(view), result, outputs

    function = jax.jit(solve)
    cls._jax_solve = function
    return function


def _add_eye_array(initial_regularization: float | tuple[float, ...]) -> np.ndarray:
    return np.array(add_eye_values(initial_regularization)[:3], dtype=float)


def _refuse_affine(obj: Any) -> None:
    """Refuse a solver built with ``affine_step=True`` (the JAX loop has no affine step), or
    with ``same_step=False`` and matrix inequalities (no step of their duals' own); the
    Python loop, ``loop="python"``, runs them on the JAX backend."""
    if obj.options.affine_step:
        raise NotImplementedError(
            'the JAX loop has no affine step (affine_step=True): use loop="python"'
        )
    if hasattr(obj, "_get_min_dual_matrices"):
        raise NotImplementedError(
            "the JAX loop has no step of its own for the duals of matrix inequalities "
            '(same_step=False): use loop="python"'
        )


def ipm_solve_jax(
    obj: Any,
    mu0: float = 1.0,
    max_iter: int = 200,
    initial_regularization: float | tuple[float, ...] = 1e-9,
    variant: str = "optimize",
) -> SolveResult:
    """Run the interior-point method in one jitted JAX function, on an instance of a solver class
    generated with ``backend="jax"``; the instance takes the final values of its inputs.

    Args:
        obj (Any): the solver instance, whose parameters and primal variables are set.
        mu0 (float): initial barrier parameter.
        max_iter (int): maximum number of iterations.
        initial_regularization (float | tuple[float, ...]): initial multiples of the identity.
        variant (str): ``"optimize"``, ``"equilibrium"`` or ``"minmax"``.

    Returns:
        SolveResult: the result; its time is that of the call, which includes the compilation on
        the first call of the class.

    Raises:
        NotImplementedError: with ``affine_step=True``, which only the Python and C loops have.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS} (not {variant!r})")
    _refuse_affine(obj)
    function = _jax_solve_function(obj, variant)
    start = time.perf_counter()
    inputs, values, _ = function(
        _Traced.inputs(obj), mu0, max_iter, _add_eye_array(initial_regularization)
    )
    values = {name: value.item() for name, value in values.items()}
    elapsed = time.perf_counter() - start
    for name, value in inputs.items():
        setattr(obj, f"_input_{name}", value)
    obj._valid = [False] * len(obj._valid)
    result = make_result(
        values["reason"],
        values["iterations"],
        elapsed,
        values,
        exit_tests(obj.options, tuple(obj.sizes), variant),
        obj.convexity,
    )
    if obj.options.verbose_level >= 2:
        costs = obj._get_costs() if variant == "equilibrium" else (obj._get_cost(),)
        print(
            f"ipm_solve_jax: {result.iterations:4d} iterations, {result.reason.name}: "
            f"{result.message}; "
            f"cost {', '.join(f'{float(c):.6e}' for c in costs)}, {1000 * elapsed:.1f} ms"
        )
        if result.reason == ExitReason.WRONG_INERTIA:
            print(f"  ({WRONG_INERTIA_HINT})")
    return result


def ipm_solve_batch(
    obj: Any,
    values: dict[str, Any],
    mu0: float = 1.0,
    max_iter: int = 200,
    initial_regularization: float | tuple[float, ...] = 1e-9,
    variant: str = "optimize",
    devices: list[Any] | None = None,
) -> dict[str, Any]:
    """Solve a batch of problems with ``jax.vmap``, split across devices.

    Args:
        obj (Any): the solver instance; the parameters and variables not in ``values`` keep the
            values set in it, the same for every problem.
        values (dict[str, Any]): values of parameters and primal variables (initial values) with a
            leading batch dimension, by name.
        mu0 (float): initial barrier parameter.
        max_iter (int): maximum number of iterations.
        initial_regularization (float | tuple[float, ...]): initial multiples of the identity.
        variant (str): ``"optimize"``, ``"equilibrium"`` or ``"minmax"``.
        devices (list[Any] | None): devices over which to split the batch (each solves its slice
            with ``shard_map``); default all of ``jax.devices()``. On the CPU, JAX has one device
            unless the environment variable ``XLA_FLAGS`` holds
            ``--xla_force_host_platform_device_count=<n>`` before JAX is imported.

    Returns:
        dict[str, Any]: numpy arrays with one entry per problem: ``reason`` (the values of
        :class:`~pytenscalc.solvers.result.ExitReason`), ``success``, ``iterations`` and the values
        of :data:`~pytenscalc.solvers.result.VALUES` (NaN for those that the problem lacks);
        ``outputs`` (the outputs by name, numpy arrays with the batch dimension first) and
        ``time`` (seconds of the call).

    Raises:
        NotImplementedError: with ``affine_step=True``, which only the Python and C loops have.
    """
    _refuse_affine(obj)
    if not values:
        raise ValueError("give at least one value with a batch dimension")
    names = set(obj._INPUTS)
    sizes = set()
    batched = {}
    for name, value in values.items():
        if name not in names or name.endswith("_"):
            raise TypeError(f"{name!r} is not a parameter or variable of the problem")
        value = np.asarray(value, dtype=float)
        shape = tuple(np.shape(getattr(obj, f"_input_{name}")))
        if value.shape[1:] != shape:
            raise ValueError(f"{name} must have shape (batch, *{shape}), not {value.shape}")
        sizes.add(value.shape[0])
        batched[name] = value
    if len(sizes) != 1:
        raise ValueError(f"the batch dimensions differ: {sorted(sizes)}")
    (batch,) = sizes
    devices = list(devices) if devices is not None else jax.devices()
    run = _batch_function(obj, variant, tuple(sorted(batched)), devices)
    padded = -batch % len(devices)
    if padded:
        batched = {
            k: np.concatenate([v, np.repeat(v[-1:], padded, axis=0)]) for k, v in batched.items()
        }
    shared = {k: v for k, v in _Traced.inputs(obj).items() if k not in batched}
    add_eye = _add_eye_array(initial_regularization)
    start = time.perf_counter()
    result, outputs = run(
        batched, shared, _scalar(mu0), _scalar(int(max_iter)), jnp.asarray(add_eye)
    )
    result = {name: np.asarray(value)[:batch] for name, value in result.items()}
    elapsed = time.perf_counter() - start
    if len(obj.output_names) == 1:
        outputs = (outputs,)
    outputs = {name: np.asarray(value)[:batch] for name, value in zip(obj.output_names, outputs)}
    success = result["reason"] == int(ExitReason.SUCCESS)
    return {**result, "success": success, "outputs": outputs, "time": elapsed}


def _batch_function(
    obj: Any, variant: str, names: tuple[str, ...], devices: list[Any]
) -> Callable[..., Any]:
    """The jitted batch solve of a solver class, for the inputs ``names`` batched and a list of
    devices: ``f(batched, shared, mu0, max_iter, add_eye) -> (result, outputs)``, kept
    on the class (so that a second call does not compile again)."""
    cls = type(obj)
    if "_jax_batch" not in cls.__dict__:
        cls._jax_batch = {}
    key = (variant, names, tuple(device.id for device in devices))
    cached = cls._jax_batch.get(key)
    if cached is not None:
        return cached
    function = _jax_solve_function(obj, variant)

    def one(batched: Any, shared: Any, mu0: Any, max_iter: Any, add_eye: Any) -> Any:
        _, result, outputs = function({**shared, **batched}, mu0, max_iter, add_eye)
        return result, outputs

    vectorized = jax.vmap(one, in_axes=(0, None, None, None, None))
    if len(devices) > 1:
        from jax.sharding import Mesh, PartitionSpec  # pyright: ignore[reportMissingImports]

        try:
            from jax import shard_map  # pyright: ignore[reportMissingImports]
        except ImportError:  # JAX before 0.7
            from jax.experimental.shard_map import shard_map  # pyright: ignore[reportMissingImports]
        mesh = Mesh(np.array(devices), ("batch",))
        split = PartitionSpec("batch")
        whole = PartitionSpec()
        vectorized = shard_map(
            vectorized,
            mesh=mesh,
            in_specs=(split, whole, whole, whole, whole),
            out_specs=split,
            **_no_replication_check(shard_map),
        )
    run = jax.jit(vectorized)
    cls._jax_batch[key] = run
    return run


def _no_replication_check(shard_map: Any) -> dict[str, bool]:
    """The argument of ``shard_map`` that turns off its replication check (renamed in JAX 0.7)."""
    import inspect

    parameters = inspect.signature(shard_map).parameters
    if "check_vma" in parameters:
        return {"check_vma": False}
    return {"check_rep": False}
