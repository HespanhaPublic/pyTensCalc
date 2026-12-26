"""Proof that an optimization is convex, by the rules of disciplined convex programming.

The rules (Grant, Boyd and Ye, 2006; used by CVXPY) give each expression a curvature (constant,
affine, convex or concave in the variables to optimize) and a sign, from those of its operands. An
optimization is convex when its cost is convex, its inequalities ``F >= 0`` concave, and its
equalities and matrix inequalities affine. The rules are sufficient only: a problem that they do not
prove convex may still be. They never take a nonconvex problem for a convex one, as long as the
parameters declared with ``variable(..., nonneg=True)`` are nonnegative (their ``set_<name>``
methods check it). A sum of squares divided by an expression is convex only where the expression is
positive: the inequalities of the problem must say so.

The solver of a convex problem needs no inertia: every stationary point is a global minimum
(:func:`~pytenscalc.solvers.optimize_solver.optimize`, option ``convexity``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..symbolic.evaluate import evaluate
from ..symbolic.node import FACTORIZATION_KINDS, Expression, ExpressionKey

CONSTANT, AFFINE, CONVEX, CONCAVE, UNKNOWN = "constant", "affine", "convex", "concave", "unknown"
_SHAPING = frozenset({"subsref", "reshape", "cat", "ctranspose", "as_dense", "vec2tensor"})
_CONVERSIONS = frozenset({"single", "double"})
# componentwise functions that increase: (curvature, whether they are nonnegative)
_INCREASING = {
    "exp": (CONVEX, True),
    "softplus": (CONVEX, True),
    "relu": (CONVEX, True),
    "log": (CONCAVE, False),
    "sqrt": (CONCAVE, True),
}
_NONNEGATIVE_FUNCTIONS = frozenset({"square", "abs", "exp", "softplus", "relu", "sqrt", "sigmoid"})


@dataclass(frozen=True)
class Curvature:
    """What the rules know of an expression.

    Attributes:
        kind (str): its curvature in the variables.
        sign (int): 1 when every entry is nonnegative, -1 when nonpositive, 0 when unknown.
        squares (bool): whether every entry is a sum of squares of affine expressions with
            nonnegative weights, plus a nonnegative constant, so that its square root is a norm.
    """

    kind: str
    sign: int = 0
    squares: bool = False


@dataclass
class Convexity:
    """The outcome of :func:`prove_convex`.

    Attributes:
        convex (bool): whether the rules prove the problem convex.
        reasons (list[str]): when they do not, what they could not prove, in words.
        proved (bool): ``False`` when the user asserted it (``convexity="assume"``).
    """

    convex: bool
    reasons: list[str] = field(default_factory=list)
    proved: bool = True

    def describe(self) -> str:
        """The outcome, as one line for the user."""
        if self.convex and self.proved:
            return "the problem is convex (proved): the solver needs no second-order conditions"
        if self.convex:
            return 'the problem is taken as convex (convexity="assume")'
        return "the problem was not proved convex: " + "; ".join(self.reasons)


def _flip(kind: str) -> str:
    return {CONVEX: CONCAVE, CONCAVE: CONVEX}.get(kind, kind)


def _common(values: Sequence[int]) -> int:
    """The sign shared by all the values, 0 when they differ."""
    return values[0] if values and all(v == values[0] for v in values) else 0


class _Rules:
    """The curvatures of the expressions of one problem."""

    variables: set[ExpressionKey]
    positive_definite: set[ExpressionKey]
    known: dict[ExpressionKey, Curvature]
    reasons: list[str]
    undeclared: set[str]  # parameters in weights of unknown sign
    kept_nonnegative: Callable[[Expression], bool]  # whether the inequalities say so

    def __init__(
        self,
        variables: Sequence[Expression],
        matrix_inequalities: Sequence[Expression],
        kept_nonnegative: Callable[[Expression], bool],
    ) -> None:
        self.variables = {v.key for v in variables}
        # matrices that a matrix inequality keeps positive definite: log det is concave there only
        self.positive_definite = {m.key for m in matrix_inequalities}
        self.known = {}
        self.reasons = []
        self.undeclared = set()
        self.kept_nonnegative = kept_nonnegative

    def unknown(self, reason: str) -> Curvature:
        if reason not in self.reasons:
            self.reasons.append(reason)
        return Curvature(UNKNOWN)

    def __call__(self, expression: Expression) -> Curvature:
        # without recursion: the expressions can be deep
        stack = [expression]
        while stack:
            node = stack[-1]
            if node.key in self.known:
                stack.pop()
                continue
            missing = [o for o in node.operands if o.key not in self.known]
            if missing:
                stack.extend(missing)
            else:
                self.known[node.key] = self.rule(node)
                stack.pop()
        return self.known[expression.key]

    def rule(self, node: Expression) -> Curvature:
        """The curvature of a node, from those of its operands."""
        kind = node.kind
        operands = [self.known[o.key] for o in node.operands]
        if kind == "variable":
            if node.key in self.variables:
                return Curvature(AFFINE)
            return Curvature(CONSTANT, int(node.nonneg), node.nonneg)
        if any(o.kind == UNKNOWN for o in operands):
            return Curvature(UNKNOWN)
        if all(o.kind == CONSTANT for o in operands):
            sign = self.constant_sign(node, operands)
            return Curvature(CONSTANT, sign, sign > 0)
        if kind == "plus":
            return self.plus(node, operands)
        if kind in _SHAPING or (kind == "componentwise" and node.parameters[0] in _CONVERSIONS):
            kinds = {o.kind for o in operands} - {CONSTANT, AFFINE}
            if len(kinds) > 1:
                return self.unknown("convex and concave expressions joined in one tensor")
            return Curvature(
                kinds.pop() if kinds else AFFINE,
                _common([o.sign for o in operands]),
                all(o.squares for o in operands),
            )
        if kind == "tprod":
            return self.product(node, operands)
        first = operands[0]
        curved = "of an expression that is neither affine nor both convex and nonnegative"
        # nonnegative convex functions of an affine expression, that increase with its size
        grows = first.kind == AFFINE or (first.kind == CONVEX and first.sign > 0)
        if kind in ("sum_squares", "norminf") and grows:
            return Curvature(CONVEX, 1, kind == "sum_squares" and first.kind == AFFINE)
        if kind in ("sum_squares", "norminf"):
            return self.unknown(f"{kind} {curved}")
        if kind in ("max", "max2") and all(o.kind != CONCAVE for o in operands):
            return Curvature(CONVEX, _common([o.sign for o in operands]))
        if kind in ("min", "min2") and all(o.kind != CONVEX for o in operands):
            return Curvature(CONCAVE, _common([o.sign for o in operands]))
        if kind == "componentwise":
            name = node.parameters[0]
            if name in ("square", "abs") and grows:
                return Curvature(CONVEX, 1, name == "square" and first.kind == AFFINE)
            if name in ("square", "abs"):
                return self.unknown(f"{'a square' if name == 'square' else name} {curved}")
            if name == "sqrt" and first.squares:
                return Curvature(CONVEX, 1)  # the norm of a vector of affine expressions
            if name in _INCREASING:
                curvature, nonnegative = _INCREASING[name]
                if first.kind in (AFFINE, curvature):
                    return Curvature(curvature, int(nonnegative))
            return self.unknown(f"the function {name} of an expression of the variables")
        if kind == "where" and first.kind == CONSTANT:  # an expression or 0
            return Curvature(operands[1].kind, operands[1].sign)
        if kind == "rdivide":
            if operands[1].kind != CONSTANT:
                return self.quotient(node, operands)
            return self.scaled(first, operands[1].sign, [node.operands[1]])
        if kind in FACTORIZATION_KINDS and first.kind == AFFINE:
            return Curvature(AFFINE)
        if kind == "logdet" and node.operands[0].operands[0].key in self.positive_definite:
            return Curvature(CONCAVE)
        if kind == "traceinv" and node.operands[0].operands[0].key in self.positive_definite:
            return Curvature(CONVEX, 1)
        if kind in ("logdet", "traceinv"):
            return self.unknown(
                f"{kind} of a matrix that no matrix inequality of the problem keeps positive"
                " definite"
            )
        return self.unknown(f"the operation {kind} on the variables")

    def constant_sign(self, node: Expression, operands: list[Curvature]) -> int:
        """The sign of an expression without variables to optimize."""
        kind = node.kind
        if kind in ("zeros", "ones", "eye", "sum_squares", "norminf", "traceinv"):
            return 1 if kind != "traceinv" else 0
        if kind == "constant":
            value = np.asarray(evaluate(node))
            return 1 if (value >= 0).all() else -1 if (value <= 0).all() else 0
        signs = [o.sign for o in operands]
        if kind == "plus":
            return _common([s * g for s, g in zip(signs, node.op_parameters)])
        if kind in ("tprod", "rdivide"):
            square = kind == "tprod" and self.squared(node, range(len(operands)))
            return 1 if square else int(np.prod(signs))
        if kind == "componentwise":
            if node.parameters[0] in _CONVERSIONS:
                return signs[0]
            return int(node.parameters[0] in _NONNEGATIVE_FUNCTIONS)
        if kind == "where":
            return signs[1]
        if kind in _SHAPING or kind in ("min", "max", "min2", "max2"):
            return _common(signs)
        return 0

    @staticmethod
    def squared(node: Expression, positions: Sequence[int]) -> bool:
        """Whether two factors of a product are the same expression with the same labels."""
        if len(positions) != 2:
            return False
        i, j = positions
        same = node.operands[i].key == node.operands[j].key
        return same and node.op_parameters[i] == node.op_parameters[j]

    def plus(self, node: Expression, operands: list[Curvature]) -> Curvature:
        signs = node.op_parameters
        kinds = {o.kind if s > 0 else _flip(o.kind) for o, s in zip(operands, signs)}
        kinds -= {CONSTANT, AFFINE}
        if len(kinds) > 1:
            return self.unknown("a sum of convex and concave expressions")
        return Curvature(
            kinds.pop() if kinds else AFFINE,
            _common([o.sign * s for o, s in zip(operands, signs)]),
            all(o.squares and s > 0 for o, s in zip(operands, signs)),
        )

    def scaled(self, value: Curvature, sign: int, factors: list[Expression]) -> Curvature:
        """An expression times (or divided by) constants whose product has a sign."""
        if value.kind == AFFINE:
            return Curvature(AFFINE, value.sign * sign)
        if sign == 0:
            # no proof; go on as if it were nonnegative, to report every such weight at once
            self.report_unknown_sign(factors)
            sign = 1
        kind = value.kind if sign > 0 else _flip(value.kind)
        return Curvature(kind, value.sign * sign, value.squares and sign > 0)

    def quotient(self, node: Expression, operands: list[Curvature]) -> Curvature:
        """A division by an expression of the variables: convex for a sum of squares (or a
        nonnegative constant) over an affine or concave expression that stays positive."""
        above, below = operands
        if not above.squares or below.kind not in (AFFINE, CONCAVE):
            return self.unknown("a division by an expression of the variables")
        if not self.kept_nonnegative(node.operands[1]):
            return self.unknown(
                "a division by an expression that the inequalities do not keep positive (add the"
                " constraint that it is >= 0)"
            )
        return Curvature(CONVEX, 1)

    def report_unknown_sign(self, factors: list[Expression]) -> None:
        """Record a weight of unknown sign, by the parameters to declare."""
        names: set[str] = set()
        stack = [f for f in factors if self.known[f.key].sign == 0]
        while stack:
            node = stack.pop()
            if node.kind == "variable":
                names.add(node.name)
            stack.extend(o for o in node.operands if self.known[o.key].sign == 0)
        self.undeclared |= names
        if not names:
            self.unknown("a weight whose sign is not known")

    def product(self, node: Expression, operands: list[Curvature]) -> Curvature:
        varying = [i for i, o in enumerate(operands) if o.kind != CONSTANT]
        fixed = [i for i, o in enumerate(operands) if o.kind == CONSTANT]
        sign = int(np.prod([operands[i].sign for i in fixed], initial=1))
        factors = [node.operands[i] for i in fixed]
        if len(varying) == 1:
            return self.scaled(operands[varying[0]], sign, factors)
        if len(varying) == 2 and all(operands[i].kind == AFFINE for i in varying):
            if self.squared(node, varying):
                return self.scaled(Curvature(CONVEX, 1, True), sign, factors)
            if self.quadratic_form(node, varying):
                return self.scaled(Curvature(CONVEX, 1), sign, factors)
        return self.unknown("a product of expressions of the variables")

    def all_reasons(self) -> list[str]:
        """Everything that the rules could not prove (empty only for a proof)."""
        if not self.undeclared:
            return self.reasons
        names = ", ".join(sorted(self.undeclared))
        weights = f"weights of unknown sign; if nonnegative, declare them with nonneg=True: {names}"
        return [weights, *self.reasons]

    @staticmethod
    def quadratic_form(node: Expression, varying: list[int]) -> bool:
        """Whether the varying factors of a product are ``Q x`` and ``x``, summed over their entries
        (``x' Q x``), with ``Q`` a constant positive semidefinite matrix."""
        labels = [node.op_parameters[i] for i in varying]
        if labels[0] != labels[1] or len(labels[0]) != 1 or labels[0][0] > 0:
            return False
        for i, j in (varying, varying[::-1]):
            product, vector = node.operands[i], node.operands[j]
            if product.kind != "tprod" or len(product.operands) != 2:
                continue
            kinds = [o.kind for o in product.operands]
            if "constant" not in kinds:
                continue
            k = kinds.index("constant")
            matrix, other = product.operands[k], product.operands[1 - k]
            (summed,) = product.op_parameters[1 - k] if other.ndim == 1 else (1,)
            if other.key != vector.key or matrix.ndim != 2 or summed > 0:
                continue
            if set(product.op_parameters[k]) != {summed, 1}:
                continue
            value = np.asarray(evaluate(matrix))
            eigenvalues = np.linalg.eigvalsh((value + value.T) / 2)
            if eigenvalues[0] >= -1e-12 * np.abs(eigenvalues).max():
                return True
        return False


def prove_convex(
    objective: Expression,
    variables: Sequence[Expression],
    equalities: Sequence[Expression],
    inequalities: Sequence[Expression],
    matrix_inequalities: Sequence[Expression],
) -> Convexity:
    """Try to prove that ``min objective`` is convex in the variables.

    Args:
        objective (Expression): the cost, a scalar.
        variables (Sequence[Expression]): the variables to optimize; the others are parameters.
        equalities (Sequence[Expression]): expressions that must be zero.
        inequalities (Sequence[Expression]): expressions that must be nonnegative.
        matrix_inequalities (Sequence[Expression]): matrices that must be positive definite.

    Returns:
        Convexity: whether the rules prove it, and what they could not prove.
    """
    from .domain import NonnegativeExpressions  # which uses the rules of this module

    kept = NonnegativeExpressions(
        [objective, *equalities], variables, inequalities, matrix_inequalities
    )
    rules = _Rules(variables, matrix_inequalities, kept)
    convex = True

    def require(expression: Expression, allowed: tuple[str, ...], what: str) -> None:
        nonlocal convex
        found = rules(expression).kind
        if found in (CONSTANT, AFFINE, *allowed):
            return
        convex = False
        if found != UNKNOWN:  # else the rules have given the reason
            rules.unknown(f"{what} ({found})")

    require(objective, (CONVEX,), "a cost that is not convex")
    for expression in inequalities:
        require(expression, (CONCAVE,), "an inequality whose feasible set may not be convex")
    for expression in equalities:
        require(expression, (), "an equality that is not affine")
    for expression in matrix_inequalities:
        require(expression, (), "a matrix inequality that is not affine")
    reasons = rules.all_reasons()
    return Convexity(convex and not reasons, reasons)
