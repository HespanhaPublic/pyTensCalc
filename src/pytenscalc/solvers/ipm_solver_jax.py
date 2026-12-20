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

The steps are those of ``ipm_solve``, which remains the reference: the same statuses and iteration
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
import time
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .ipm_solver import (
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
    status_message,
)
from .options import OptimizeOptions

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
    inertia_desired: tuple[int, int] | None,
    mu0: Any,
    max_iter: Any,
    add_eye: Any,
) -> tuple[jax.Array, jax.Array]:
    """The steps of ``ipm_solve`` on an instance whose inputs are traced values.

    Args:
        obj (Any): the instance (a copy, changed by the solve).
        options (OptimizeOptions): the options.
        sizes (tuple[int, int, int]): ``nU``, ``nG``, ``nF``.
        variant (str): ``"optimize"``, ``"equilibrium"`` or ``"minmax"``.
        inertia_desired (tuple[int, int] | None): for a min-max, or an optimization with matrix
            inequalities, the desired inertia; ``None`` for ``(nU, nF + nG)``.
        mu0 (Any): initial barrier parameter.
        max_iter (Any): maximum number of iterations.
        add_eye (Any): initial multiples of the identity (u, d, eq), shape (3,).

    Returns:
        tuple[jax.Array, jax.Array]: the status and the number of Newton steps.
    """
    equilibrium = variant == "equilibrium"
    minmax = variant == "minmax"
    nU, nG, nF = sizes
    traced = _Traced(obj)
    set_add_eye = options.add_eye_to_hessian
    adjust_add_eye = set_add_eye and options.adjust_add_eye_to_hessian
    use_inertia = options.use_inertia
    tolerance_d = getattr(options, "add_eye_to_hessian_d_tolerance", np.inf)
    alpha_min = options.alpha_min
    alpha_max = options.alpha_max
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
    positive_desired, negative_desired = inertia_desired or (nU, nF + nG)

    obj._init_primal()
    violated = jnp.asarray(False)
    if nF > 0:
        violated = ~(obj._get_min_inequality_unscaled() > 0)
    desired_gap = _scalar(options.desired_duality_gap)
    if options.scale_cost:
        obj._scale_cost()
        desired_gap = obj._get_scale_cost() * options.desired_duality_gap
    mu_min = _scalar(0.0)
    if nF > 0:
        if options.scale_inequalities:
            traced.when(~violated, lambda o: o._scale_inequalities())
        obj._set_mu(mu0)
        mu_min = desired_gap / nF / 2
        traced.when(~violated, lambda o: o._init_dual_inequalities())
    if nG > 0:
        if equilibrium or minmax:
            traced.when(~violated, lambda o: o._init_dual_equalities())
        else:
            traced.when(~violated, lambda o: o._init_dual_equalities_least_squares())

    # the loop's scalars
    start = {
        # a start that violates the inequalities stops with 0 Newton steps
        "iteration": jnp.where(violated, 1, 0),
        "status": jnp.where(violated, 1, 0),
        "done": violated,
        "mu": mu0,
        "add_eye_u": add_eye_u,
        "add_eye_d": add_eye_d,
        "add_eye_eq": add_eye_eq,
        "alpha_primal": 0.0,
        "alpha_dual_eq": 0.0,
        "alpha_dual_ineq": 0.0,
    }

    def adjust_optimize(o: Any, s: dict[str, Any]) -> dict[str, Any]:
        o._set_add_eye_u(s["add_eye_u"])
        o._set_add_eye_eq(s["add_eye_eq"])
        add_eye_u, add_eye_eq = s["add_eye_u"], s["add_eye_eq"]
        curvature = o._get_curvature()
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
        # negative curvature: grow, set now
        if not use_inertia:
            grow = curvature < 0
            factor_u = factor_eq = 10.0
        else:
            grow = (curvature < 0) & ((positive < positive_desired) | (negative < negative_desired))
            factor_u = jnp.where(positive < positive_desired, 10.0, 2.0)
            factor_eq = jnp.where(positive < positive_desired, 2.0, 10.0)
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

    refinement_steps = (
        options.lu_refinement_steps if equilibrium and options.refines_direction else 0
    )

    def compute_direction(o: Any) -> None:
        """The equilibrium's Newton direction, refined only while its residual is large."""
        o._compute_direction()
        if refinement_steps == 0:
            return

        def condition(c: Any) -> Any:
            return (c["k"] < refinement_steps) & (c["error"] > options.lu_refinement_tolerance)

        def body(o: Any, c: Any) -> Any:
            o._refine_direction()
            return {"k": c["k"] + 1, "error": o._get_relative_direction_error()}

        c = {"k": 0, "error": o._get_relative_direction_error()}
        _Traced(o).while_loop(condition, body, c)

    def adjust_equilibrium(o: Any, s: dict[str, Any]) -> dict[str, Any]:
        o._set_add_eye_eq(s["add_eye_eq"])
        compute_direction(o)
        direction_error = o._get_direction_error()

        def shrink(o: Any, s: Any) -> Any:
            add_eye_eq = s["add_eye_eq"]
            return {**s, "add_eye_eq": jnp.where(add_eye_eq > ADD_EYE_MIN, jnp.maximum(0.75 * add_eye_eq, ADD_EYE_MIN), add_eye_eq)}  # fmt: skip

        def grow(o: Any, s: Any) -> Any:
            def condition(c: Any) -> Any:
                return (
                    (c["k"] < 20)
                    & ~(c["error"] < EQUILIBRIUM_MAX_DIRECTION_ERROR)
                    & ~(c["add_eye_eq"] >= EQUILIBRIUM_ADD_EYE_MAX)
                )

            def body(o: Any, c: Any) -> Any:
                add_eye_eq = jnp.minimum(
                    2 * jnp.maximum(c["add_eye_eq"], ADD_EYE_MIN), EQUILIBRIUM_ADD_EYE_MAX
                )
                o._set_add_eye_eq(add_eye_eq)
                compute_direction(o)
                return {"k": c["k"] + 1, "add_eye_eq": add_eye_eq, "error": o._get_direction_error()}  # fmt: skip

            c = {"k": 0, "add_eye_eq": s["add_eye_eq"], "error": direction_error}
            c = _Traced(o).while_loop(condition, body, c)
            return {**s, "add_eye_eq": c["add_eye_eq"]}

        return _Traced(o).cond(direction_error < EQUILIBRIUM_MAX_DIRECTION_ERROR, shrink, grow, s)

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
            change_eq = (direction_error > MAX_DIRECTION_ERROR) & (eq < ADD_EYE_EQ_MAX)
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
        """``alpha_primal`` and whether the inequalities were NaN."""
        alpha_primal, alpha_dual_ineq = o._get_max_alphas()
        if options.coupled_alphas:
            alpha_primal = jnp.where(alpha_dual_ineq < alpha_primal, alpha_dual_ineq, alpha_primal)
        alpha_primal = STEP_BACK * alpha_primal
        alpha_top = jnp.minimum(alpha_primal, alpha_max)

        def search(o: Any, _: Any) -> Any:
            alpha = alpha_top / STEP_BACK
            o._set_alpha_primal(alpha)
            ineq = o._get_min_inequality()
            is_nan = jnp.isnan(ineq)
            alpha = STEP_BACK * alpha
            o._set_alpha_primal(alpha)
            ineq1 = jnp.where(ineq > 0, o._get_min_inequality(), jnp.nan)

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

                return _Traced(o).cond(ineq > 0, halve, lambda o, _: 0.0)

            alpha = _Traced(o).cond(
                (ineq <= 0) | (ineq1 <= ineq / 10), backtrack, lambda o, _: alpha
            )
            return alpha, is_nan

        alpha, is_nan = _Traced(o).cond(alpha_top >= alpha_min, search, lambda o, _: (0.0, False))
        o._set_alpha_primal(alpha)
        return alpha, alpha_dual_ineq, is_nan

    def step(o: Any, s: dict[str, Any]) -> dict[str, Any]:
        """The iteration after the exit tests: the multiples of the identity, the step, mu."""
        if adjust_add_eye and minmax:
            s = adjust_minmax(o, s)
        elif adjust_add_eye and equilibrium:
            s = adjust_equilibrium(o, s)
        elif adjust_add_eye:
            s, grow_now, u_grow, eq_grow = adjust_optimize(o, s)

            # Setting the multiples of the identity invalidates the factorization of the Newton
            # matrix, so they are set only when they grow, and the rest of the step runs in both
            # branches: the branch that does not set them reuses the factorization.
            def grow(o: Any, s: Any) -> Any:
                o._set_add_eye_u(u_grow)
                o._set_add_eye_eq(eq_grow)
                return move(o, s)

            return _Traced(o).cond(grow_now, grow, move, s)
        elif equilibrium:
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
            if options.coupled_alphas:
                alpha_dual_eq = alpha_dual_ineq_ = alpha_primal
            else:
                alpha_dual_ineq_ = jnp.minimum(STEP_BACK * alpha_dual_ineq, alpha_max)
                alpha_dual_eq = alpha_max if equilibrium else alpha_dual_ineq_
            if nG > 0:
                o._set_alpha_dual_equalities(alpha_dual_eq)
            o._set_alpha_dual_inequalities(alpha_dual_ineq_)
            o._update_primal_dual()
            mu = s["mu"]
            small_grad = norminf_grad <= max(
                1e-4 if variant == "optimize" else 1e-3, options.grad_tolerance
            )
            small_eq = True if nG == 0 else norminf_eq <= max(1e-5, options.equal_tolerance)
            aggressive = (alpha_primal > alpha_max / 2) & small_grad & small_eq
            restart = ~aggressive & (alpha_primal < 0.1)
            conservative = ~aggressive & ~restart
            if not equilibrium:
                conservative = conservative & (alpha_primal > 0.99) & small_eq
            mu = jnp.where(
                aggressive,
                jnp.maximum(mu_min, jnp.minimum(options.mu_factor_aggressive * mu, mu**1.5)),
                jnp.where(
                    restart,
                    jnp.minimum(mu0, 1.1 * mu),
                    jnp.where(
                        conservative, jnp.maximum(mu * options.mu_factor_conservative, mu_min), mu
                    ),
                ),
            )
            o._set_mu(mu)
            _Traced(o).when(restart, lambda o: o._init_dual_inequalities())
            stalled = (
                (alpha_primal < alpha_min)
                & (alpha_dual_ineq_ < alpha_min)
                & (alpha_dual_eq < alpha_min)
            )
            mu = jnp.where(stalled, jnp.maximum(mu / options.mu_factor_conservative, mu_min), mu)
            o._set_mu(mu)
            return {
                **s,
                "mu": mu,
                "alpha_primal": alpha_primal,
                "alpha_dual_ineq": alpha_dual_ineq_,
                "alpha_dual_eq": alpha_dual_eq,
            }

        def stop_nan(o: Any, s: Any) -> Any:
            return {**s, "status": 4, "done": True, "alpha_primal": alpha_primal}

        return _Traced(o).cond(is_nan, stop_nan, update, s)

    def iteration(o: Any, s: dict[str, Any]) -> dict[str, Any]:
        s = {**s, "iteration": s["iteration"] + 1}
        norminf_grad = o._get_norminf_gradient()
        norminf_eq = o._get_norminf_equalities() if nG > 0 else _scalar(0.0)
        gap = ineq = dual = _scalar(1.0)
        if nF > 0:
            gap, ineq, dual = o._get_gap_min_inequality_min_dual()
        converged = norminf_grad <= options.grad_tolerance
        if nF > 0:
            converged = converged & (gap <= desired_gap)
        if nG > 0:
            converged = converged & (norminf_eq <= options.equal_tolerance)
        if adjust_add_eye:
            small = s["add_eye_u"] <= options.add_eye_to_hessian_tolerance
            if minmax:
                small = small & (s["add_eye_d"] <= tolerance_d)
            converged = converged & small
        conditions = [s["iteration"] > max_iter, jnp.isnan(norminf_grad)]
        statuses = [8, 4]
        if nF > 0:
            conditions += [ineq <= 0, dual <= 0]
            statuses += [1, 2]
        conditions.append(converged)
        statuses.append(0)
        stop = functools.reduce(jnp.logical_or, conditions)
        status = jnp.select(conditions, statuses, 0)
        s = {**s, "norminf_grad": norminf_grad, "norminf_eq": norminf_eq}

        def finish(o: Any, s: Any) -> Any:
            s = {k: v for k, v in s.items() if k not in ("norminf_grad", "norminf_eq")}
            return {**s, "status": status, "done": True}

        return _Traced(o).cond(stop, finish, step, s)

    scalars = traced.while_loop(lambda s: ~s["done"], iteration, start)
    status = scalars["status"]
    iterations = scalars["iteration"]

    # flags of an exit at the maximum number of iterations
    bits = _scalar(0)
    bits = bits | jnp.where(obj._get_norminf_gradient() > options.grad_tolerance, 16, 0)
    if nG > 0:
        bits = bits | jnp.where(obj._get_norminf_equalities() > options.equal_tolerance, 32, 0)
    if nF > 0:
        gap = obj._get_gap_min_inequality_min_dual()[0]
        bits = bits | jnp.where(gap > desired_gap, 64, 0)
        bits = bits | jnp.where(scalars["mu"] > mu_min, 128, 0)
        largest = jnp.maximum(
            scalars["alpha_primal"],
            jnp.maximum(scalars["alpha_dual_ineq"], scalars["alpha_dual_eq"]),
        )
        bits = bits | jnp.select(
            [largest <= alpha_min, largest <= 0.1, largest <= 0.5], [1792, 1536, 1024], 0
        )
    if not equilibrium and adjust_add_eye:
        large = scalars["add_eye_u"] > options.add_eye_to_hessian_tolerance
        if minmax:
            large = large | (scalars["add_eye_d"] > tolerance_d)
        bits = bits | jnp.where(large, 2048, 0)
    status = jnp.where(status == 8, status | bits, status)
    if options.check_inertia and not equilibrium:
        # a stationary point is a local solution only with its inertia (not in TensCalc)
        wrong = obj._get_wrong_inertia() > 0
        status = jnp.where((status == 0) & wrong, 4096, status)
    # the loop stops at the start of an iteration, or inside it before the step
    return status, iterations - 1


def _jax_solve_function(obj: Any, variant: str) -> Callable[..., Any]:
    """The jitted solve of a solver class: ``f(inputs, mu0, max_iter, add_eye) -> (inputs,
    status, iterations, outputs)``, kept on the class."""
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
        status, iterations = _solve_traced(
            view, options, sizes, variant, inertia_desired, mu0, max_iter, add_eye
        )
        outputs = view._get_outputs() if has_outputs else ()
        return _Traced.inputs(view), status, iterations, outputs

    function = jax.jit(solve)
    cls._jax_solve = function
    return function


def _add_eye_array(add_eye_to_hessian: float | tuple[float, ...]) -> np.ndarray:
    return np.array(add_eye_values(add_eye_to_hessian)[:3], dtype=float)


def _refuse_affine(obj: Any) -> None:
    """Refuse a solver built with ``skip_affine=False``: the JAX loop has no affine step (the
    Python loop, ``loop="python"``, runs it on the JAX backend)."""
    if not obj.options.skip_affine:
        raise NotImplementedError(
            'the JAX loop has no affine step (skip_affine=False): use loop="python"'
        )


def ipm_solve_jax(
    obj: Any,
    mu0: float = 1.0,
    max_iter: int = 200,
    add_eye_to_hessian: float | tuple[float, ...] = 1e-9,
    variant: str = "optimize",
) -> SolveResult:
    """Run the interior-point method in one jitted JAX function, on an instance of a solver class
    generated with ``backend="jax"``; the instance takes the final values of its inputs.

    Args:
        obj (Any): the solver instance, whose parameters and primal variables are set.
        mu0 (float): initial barrier parameter.
        max_iter (int): maximum number of iterations.
        add_eye_to_hessian (float | tuple[float, ...]): initial multiples of the identity.
        variant (str): ``"optimize"``, ``"equilibrium"`` or ``"minmax"``.

    Returns:
        SolveResult: status, iterations and time (that of the call, which includes the
        compilation on the first call of the class).

    Raises:
        NotImplementedError: with ``skip_affine=False``, which only the Python and C loops have.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS} (not {variant!r})")
    _refuse_affine(obj)
    function = _jax_solve_function(obj, variant)
    start = time.perf_counter()
    inputs, status, iterations, _ = function(
        _Traced.inputs(obj), mu0, max_iter, _add_eye_array(add_eye_to_hessian)
    )
    status = int(status)
    iterations = int(iterations)
    elapsed = time.perf_counter() - start
    for name, value in inputs.items():
        setattr(obj, f"_input_{name}", value)
    obj._valid = [False] * len(obj._valid)
    if obj.options.verbose_level >= 2:
        costs = obj._get_costs() if variant == "equilibrium" else (obj._get_cost(),)
        print(
            f"ipm_solve_jax: {iterations:4d} iterations, status {status} "
            f"({status_message(status)}), "
            f"cost {', '.join(f'{float(c):.6e}' for c in costs)}, {1000 * elapsed:.1f} ms"
        )
        if status & Status.WRONG_INERTIA:
            print(f"  ({WRONG_INERTIA_HINT})")
    return SolveResult(Status(status), iterations, elapsed)


def ipm_solve_batch(
    obj: Any,
    values: dict[str, Any],
    mu0: float = 1.0,
    max_iter: int = 200,
    add_eye_to_hessian: float | tuple[float, ...] = 1e-9,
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
        add_eye_to_hessian (float | tuple[float, ...]): initial multiples of the identity.
        variant (str): ``"optimize"``, ``"equilibrium"`` or ``"minmax"``.
        devices (list[Any] | None): devices over which to split the batch (each solves its slice
            with ``shard_map``); default all of ``jax.devices()``. On the CPU, JAX has one device
            unless the environment variable ``XLA_FLAGS`` holds
            ``--xla_force_host_platform_device_count=<n>`` before JAX is imported.

    Returns:
        dict[str, Any]: ``status`` and ``iterations`` (numpy arrays, one entry per problem),
        ``outputs`` (the outputs by name, numpy arrays with the batch dimension first) and
        ``time`` (seconds of the call).

    Raises:
        NotImplementedError: with ``skip_affine=False``, which only the Python and C loops have.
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
    add_eye = _add_eye_array(add_eye_to_hessian)
    start = time.perf_counter()
    status, iterations, outputs = run(
        batched, shared, _scalar(mu0), _scalar(int(max_iter)), jnp.asarray(add_eye)
    )
    status = np.asarray(status)[:batch]
    iterations = np.asarray(iterations)[:batch]
    elapsed = time.perf_counter() - start
    if len(obj.output_names) == 1:
        outputs = (outputs,)
    outputs = {name: np.asarray(value)[:batch] for name, value in zip(obj.output_names, outputs)}
    return {"status": status, "iterations": iterations, "outputs": outputs, "time": elapsed}


def _batch_function(
    obj: Any, variant: str, names: tuple[str, ...], devices: list[Any]
) -> Callable[..., Any]:
    """The jitted batch solve of a solver class, for the inputs ``names`` batched and a list of
    devices: ``f(batched, shared, mu0, max_iter, add_eye) -> (status, iterations, outputs)``, kept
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
        _, status, iterations, outputs = function({**shared, **batched}, mu0, max_iter, add_eye)
        return status, iterations, outputs

    vectorized = jax.vmap(one, in_axes=(0, None, None, None, None))
    if len(devices) > 1:
        from jax.sharding import Mesh, PartitionSpec

        try:
            from jax import shard_map
        except ImportError:  # JAX before 0.7
            from jax.experimental.shard_map import shard_map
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
