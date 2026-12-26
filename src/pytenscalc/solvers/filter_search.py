"""The filter line search of the optimization solver (option ``line_search="filter"``), after
A. Wächter and L. T. Biegler, *On the implementation of an interior-point filter line-search
algorithm for large-scale nonlinear programming*, Mathematical Programming 106(1):25-57, 2006 (DOI
10.1007/s10107-004-0559-y); "Step A-5.7" and "(18)" below are its steps and equations.

For a fixed barrier parameter ``mu``, the solver looks for the minimum of the barrier function
``phi(u) = f(u) - mu sum(log F(u) - DAMPING F(u))`` subject to ``G(u) = 0``. A step is accepted when it reduces
enough ``phi`` or the violation ``theta(u) = |G(u)|_1``. The *filter* holds the pairs ``(theta,
phi)`` of earlier iterates that a new iterate must not return to, which prevents cycles between
the two. The default line search, instead, accepts the longest step that keeps the inequalities
positive, whatever happens to the cost and to the equalities.

When no step is accepted, the restoration phase looks for a point near the current one that violates
the equalities less (:mod:`pytenscalc.solvers.restoration`). At a point that already satisfies them,
or when the restoration fails, this line search instead empties the filter and takes the step of the
default one.
"""

from __future__ import annotations

import enum
import math
from collections.abc import Callable
from typing import Any

import numpy as np

from .options import OptimizeOptions
from .restoration import RestorationSolver, restoration_options
from .result import ExitReason

# the constants of Section 4 of the paper, with Ipopt's values where they changed
GAMMA_THETA = 1e-5
GAMMA_PHI = 1e-5
GAMMA_ALPHA = 0.05
DELTA = 1.0
S_THETA = 1.1
S_PHI = 2.3
ETA_PHI = 1e-8
LARGEST_INCREASE = 1e5  # of phi in a step that reduces theta, relative to phi (and to at least 10)
TAU_MIN = 0.99  # the fraction of the distance to the boundary that a step can take
THETA_MAX_FACTOR = 1e4
THETA_MIN_FACTOR = 1e-4
CORRECTIONS = 4  # second-order corrections in an iteration
KAPPA_CORRECTION = 0.99  # the least reduction of the violation that calls for another one
KAPPA_EPSILON = 10.0  # mu decreases when the errors are below this multiple of it
ROUNDING = 10 * np.finfo(float).eps  # of phi, relative to it, which the tests forgive
KAPPA_RESTORATION = 0.9  # the reduction of the violation that ends the restoration
LARGEST_DUAL = 1e3  # of the least-squares estimate of the equalities' multipliers
GIVE_UPS = 5  # of the search of a restoration, after which it fails
SIZE = 200  # the most pairs in the filter, whose room in the C loop is fixed
SMALLEST_POWER = 1e-30  # instead of 0, for a power that underflows
MU_WITHOUT_INEQUALITIES = 1e-6  # for the restoration of a problem without inequalities


class Restoration(enum.Enum):
    """What the last search did when no step was accepted."""

    NONE = enum.auto()  # no restoration: the search chose a step
    FAILED = enum.auto()  # the solver continues from the same point, with the multipliers reset
    ACCEPTED = enum.auto()  # the solver continues from the point found
    INFEASIBLE = enum.auto()  # the violation cannot decrease near the point found


def _power(base: float, exponent: float) -> float:
    """A power of a positive number, infinite (not an exception) when it overflows."""
    try:
        return base**exponent
    except OverflowError:
        return math.inf


def start_dual_equalities(obj: Any) -> None:
    """Set the multipliers of the equalities to their least-squares estimate, or to 0 when it is
    large (Section 3.6 of the paper): where the gradients of the equalities are nearly dependent, the
    estimate can be huge, and so would be the Hessian of the Lagrangian.

    Args:
        obj (Any): the generated computation, built with ``line_search="filter"``.
    """
    obj._init_dual_equalities_least_squares()
    if not float(obj._get_norminf_dual_equalities()) <= LARGEST_DUAL:
        obj._reset_dual_equalities()


class FilterLineSearch:
    """The filter and its line search, for one solve.

    Attributes:
        obj (Any): the generated computation, built with ``line_search="filter"``.
        options (OptimizeOptions): the options.
        n_equalities (int): the number of equality constraints.
        n_inequalities (int): the number of inequality constraints.
        entries (list[tuple[float, float]]): the pairs ``(theta, phi)`` of the filter, with the
            margins that a new iterate must respect already taken.
        theta_min (float): the violation below which a step must reduce ``phi`` when the direction
            promises it.
        theta_max (float): the largest violation of an iterate.
        failures (int): how many times no step was accepted.
        in_restoration (bool): whether the solve is itself that of a restoration.
        restores (bool): whether to start the restoration phase then (until one fails).
        outcome (Restoration): what the last search did when no step was accepted.
        restoration_steps (int): the Newton steps of the last search's restoration.
    """

    obj: Any
    options: OptimizeOptions
    n_equalities: int
    n_inequalities: int
    entries: list[tuple[float, float]]
    theta_min: float
    theta_max: float
    failures: int
    in_restoration: bool
    restores: bool
    outcome: Restoration
    restoration_steps: int

    def __init__(
        self,
        obj: Any,
        options: OptimizeOptions,
        n_equalities: int,
        n_inequalities: int,
        restores: bool = True,
    ) -> None:
        self.obj = obj
        self.options = options
        self.n_equalities = n_equalities
        self.n_inequalities = n_inequalities
        self.entries = []
        self.theta_min = math.nan  # from the violation of the start, at the first step
        self.theta_max = math.nan
        self.failures = 0
        self.in_restoration = not restores
        self.restores = restores and n_equalities > 0
        self.outcome = Restoration.NONE
        self.restoration_steps = 0

    def reset(self) -> None:
        """Empty the filter: ``mu`` changed, and so did ``phi``."""
        self.entries = []

    def _add(self, phi0: float, theta0: float) -> None:
        """Add the pair of an iterate, with its margins, and drop those that it makes useless; when
        the filter is full, drop the oldest one."""
        theta, phi = (1 - GAMMA_THETA) * theta0, phi0 - GAMMA_PHI * theta0
        kept = self.entries[1:] if len(self.entries) == SIZE else self.entries
        self.entries = [e for e in kept if not (e[0] >= theta and e[1] >= phi)] + [(theta, phi)]

    def next_mu(self, mu: float, mu_min: float) -> float:
        """The barrier parameter of the next step: decreased as long as the iterate solves the
        barrier problem of the current one well enough (steps A-2 and A-3), with the filter emptied.

        Args:
            mu (float): the current barrier parameter.
            mu_min (float): the smallest one.

        Returns:
            float: the barrier parameter, also set in the computation.
        """
        first = mu
        while mu > mu_min:
            if not float(self.obj._get_barrier_error()) <= KAPPA_EPSILON * mu:
                break
            mu = max(mu_min, min(self.options.mu_factor_fast * mu, mu**1.5))
            self.obj._set_mu(mu)
        if mu != first:
            self.reset()
        return mu

    def _trial(self, alpha: float) -> tuple[float, float]:
        """``phi`` and ``theta`` after a step ``alpha``; infinite outside the inequalities."""
        self.obj._set_alpha_primal(alpha)
        with np.errstate(all="ignore"):  # the logarithm of a negative inequality
            if self.n_inequalities and not float(self.obj._get_min_inequality()) > 0:
                return math.inf, math.inf
            phi, theta = (float(v) for v in self.obj._get_barrier_trial())
        if not (math.isfinite(phi) and math.isfinite(theta)):
            return math.inf, math.inf
        return phi, theta

    def _acceptable(
        self, alpha: float, trial: tuple[float, float], current: tuple[float, float], slope: float
    ) -> bool:
        """Whether a trial point is accepted (step A-5.4), by the filter and by the current
        iterate.

        Args:
            alpha (float): the step.
            trial (tuple[float, float]): ``phi`` and ``theta`` after it.
            current (tuple[float, float]): ``phi`` and ``theta`` before it.
            slope (float): the derivative of ``phi`` along the direction.

        Returns:
            bool: whether it is accepted.
        """
        phi, theta = trial
        phi0, theta0 = current
        slack = ROUNDING * max(1.0, abs(phi0))
        if self._refuses(phi, theta):
            return False
        if theta0 <= self.theta_min and self._promises(alpha, theta0, slope):
            return phi - slack <= phi0 + ETA_PHI * alpha * slope  # (20), Armijo
        if phi - phi0 > LARGEST_INCREASE * max(10.0, abs(phi0)):
            return False  # not in the paper: Ipopt's option obj_max_inc
        return theta <= (1 - GAMMA_THETA) * theta0 or phi - slack <= phi0 - GAMMA_PHI * theta0

    def _refuses(self, phi: float, theta: float) -> bool:
        """Whether the filter refuses a point, by its ``phi`` and ``theta``."""
        if not (math.isfinite(phi) and theta <= self.theta_max):
            return True
        phi -= ROUNDING * max(1.0, abs(phi))
        return any(theta >= theta_k and phi >= phi_k for theta_k, phi_k in self.entries)

    @staticmethod
    def _promises(alpha: float, theta0: float, slope: float) -> bool:
        """The switching condition (19): the direction promises a decrease of ``phi`` that is large
        next to the violation."""
        return slope < 0 and alpha * _power(-slope, S_PHI) > DELTA * _power(theta0, S_THETA)

    def _smallest_step(self, theta0: float, slope: float) -> float:
        """The step below which the search gives up (23)."""
        bound = GAMMA_THETA
        if slope < 0:
            bound = min(bound, GAMMA_PHI * theta0 / -slope)
            if theta0 <= self.theta_min:
                bound = min(
                    bound,
                    DELTA * _power(theta0, S_THETA) / max(_power(-slope, S_PHI), SMALLEST_POWER),
                )
        return max(GAMMA_ALPHA * bound, self.options.min_step)

    def _largest_steps(self, mu: float) -> tuple[float, float]:
        """The largest primal and dual steps along the current direction (15)."""
        if not self.n_inequalities:
            return self.options.max_step, self.options.max_step
        fraction = max(TAU_MIN, 1 - mu)
        primal, dual = (float(v) for v in self.obj._get_max_alphas())
        return (
            min(fraction * primal, self.options.max_step),
            min(fraction * dual, self.options.max_step),
        )

    def _correct(
        self,
        alpha: float,
        theta: float,
        current: tuple[float, float],
        slope: float,
        mu: float,
        compute_direction: Callable[[], object],
    ) -> tuple[float, float] | None:
        """Try second-order corrections of the direction (steps A-5.5 to A-5.9), for the curvature
        of the equalities, after the longest step was refused.

        Args:
            alpha (float): that step, set in the computation.
            theta (float): the violation after it.
            current (tuple[float, float]): ``phi`` and ``theta`` before it.
            slope (float): the derivative of ``phi`` along the direction.
            mu (float): the barrier parameter.
            compute_direction (Callable[[], object]): computes the direction with the same matrix.

        Returns:
            tuple[float, float] | None: the primal and dual steps along the corrected direction, or
            ``None``, with the direction as it was, when no correction is accepted.
        """
        last = theta
        step = alpha
        for _ in range(CORRECTIONS):
            self.obj._correct_equalities()  # with the step and the direction last tried
            compute_direction()
            step, dual = self._largest_steps(mu)
            trial = self._trial(step)
            # the tests are those of the first direction and its longest step
            if self._acceptable(alpha, trial, current, slope):
                return step, dual
            if not trial[1] <= KAPPA_CORRECTION * last:
                break
            last = trial[1]
        self.obj._reset_equality_shift()
        compute_direction()
        return None

    def search(
        self, mu: float, compute_direction: Callable[[], object], max_iter: int
    ) -> tuple[float, float]:
        """Choose the step along the current direction (step A-5) and update the filter.

        Args:
            mu (float): the barrier parameter.
            compute_direction (Callable[[], object]): computes the direction again, after the
                equalities' right-hand side changed.
            max_iter (int): the largest number of Newton steps of a restoration.

        Returns:
            tuple[float, float]: the primal and dual steps (NaN when the direction is NaN, or
            when a restoration gives up); the
            primal one is set in the computation. They mean nothing after a restoration
            (``outcome``), which changes the variables itself.
        """
        self.outcome = Restoration.NONE
        phi0, theta0, slope = (float(v) for v in self.obj._get_barrier())
        if not (math.isfinite(phi0) and math.isfinite(slope)):
            return math.nan, math.nan
        if math.isnan(self.theta_max):
            self.theta_max = THETA_MAX_FACTOR * max(1.0, theta0)
            self.theta_min = THETA_MIN_FACTOR * max(1.0, theta0)
        current = phi0, theta0
        longest, dual = self._largest_steps(mu)
        smallest = self._smallest_step(theta0, slope)
        alpha = longest
        while alpha >= smallest:
            trial = self._trial(alpha)
            if self._acceptable(alpha, trial, current, slope):
                break
            if alpha == longest and self.n_equalities and theta0 <= trial[1] < math.inf:
                corrected = self._correct(alpha, trial[1], current, slope, mu, compute_direction)
                if corrected is not None:
                    alpha, dual = corrected
                    trial = self._trial(alpha)
                    break
            alpha /= 2
        else:
            self.failures += 1
            if self.in_restoration and self.failures >= GIVE_UPS:
                return math.nan, math.nan
            self.outcome = self._restore(mu, current, max_iter)
            if self.outcome != Restoration.NONE:
                return 0.0, 0.0
            self.reset()
            return self._last_resort(longest), dual
        armijo = trial[0] <= phi0 + ETA_PHI * alpha * slope
        if not (self._promises(alpha, theta0, slope) and armijo):  # step A-7
            self._add(phi0, theta0)
        return alpha, dual

    def _last_resort(self, longest: float) -> float:
        """The longest step inside the inequalities, by halving, whatever its merit."""
        alpha = longest
        while alpha >= self.options.min_step:
            if math.isfinite(self._trial(alpha)[0]):
                return alpha
            alpha /= 2
        self.obj._set_alpha_primal(0.0)
        return 0.0

    def _restore(self, mu: float, current: tuple[float, float], max_iter: int) -> Restoration:
        """The restoration phase (step A-9).

        Args:
            mu (float): the barrier parameter.
            current (tuple[float, float]): ``phi`` and ``theta`` at the current iterate.
            max_iter (int): the largest number of Newton steps.

        Returns:
            Restoration: the outcome; with ``NONE``, there was no restoration.
        """
        if not self.restores or max_iter < 1:
            return Restoration.NONE
        tolerance = self.options.equalities_tolerance
        violation = float(self.obj._get_norminf_equalities())
        if violation <= tolerance:
            return Restoration.NONE
        from .ipm_solver import ADD_EYE_DEFAULT, ADD_EYE_DEFAULT_SINGLE, ipm_solve

        phi0, theta0 = current
        self._add(phi0, theta0)
        solver = RestorationSolver(self.obj)
        solver._set_mu(mu if self.n_inequalities else MU_WITHOUT_INEQUALITIES)
        solver._begin()

        def reduces() -> bool:
            # the violation of the optimization, at the iterate of the restoration
            return float(self.obj._get_merit()[2]) <= KAPPA_RESTORATION * theta0

        def accept() -> bool:
            with np.errstate(all="ignore"):
                cost, logarithms, theta, smallest = (float(v) for v in self.obj._get_merit())
            phi = cost - mu * logarithms if self.n_inequalities else cost
            if not (smallest > 0 and math.isfinite(phi) and math.isfinite(theta)):
                return False
            return theta <= KAPPA_RESTORATION * theta0 and not self._refuses(phi, theta)

        n, n_equalities, n_inequalities = self.obj.sizes
        single = self.options.precision != "double"
        result = ipm_solve(
            solver,
            restoration_options(self.options),
            (n + 2 * n_equalities, n_equalities, n_inequalities + 2 * n_equalities),
            max(mu, violation),
            max_iter,
            ADD_EYE_DEFAULT_SINGLE if single else ADD_EYE_DEFAULT,
            accept=accept,
        )
        self.restoration_steps = result.iterations
        outcome = Restoration.ACCEPTED
        if not accept():
            if result.reason == ExitReason.SUCCESS and reduces():
                self.reset()  # only the filter refuses the point
            elif result.reason == ExitReason.SUCCESS:
                outcome = Restoration.INFEASIBLE
            else:
                outcome = Restoration.FAILED
                self.restores = False
                solver._return_to_reference()
        solver._end()
        if self.n_inequalities:
            self.obj._set_mu(mu)
            self.obj._init_dual_inequalities()
        start_dual_equalities(self.obj)
        return outcome
