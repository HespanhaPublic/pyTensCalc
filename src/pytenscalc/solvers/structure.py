"""Checks of a problem's structure at build time: warnings about variables and constraints that
make the Newton matrix singular or hard to order, in terms of the problem as the user wrote it.

The checks look at the sparsity patterns of the costs, of the constraints and of the Newton matrix
(computed with patterns only, :func:`~pytenscalc.codegen.core.scalarization.scalarize`), and at the
Jacobian of the equalities at random values. Each entry of a variable belongs to one or more
*players* (one for :func:`~pytenscalc.solvers.optimize` and
:func:`~pytenscalc.solvers.minmax`, whose Newton matrix is that of a single Lagrangian; two for
:func:`~pytenscalc.solvers.equilibrium`, whose latent variables belong to both): its row of the
Newton matrix is the gradient of its players' Lagrangians, so only their costs and constraints
count for it.

Three kinds of warnings:

- :class:`StructureWarning`, the solve may fail:

  - an entry in neither its player's cost nor any of its constraints (singular Newton matrix);
  - an entry that appears only in one equality, which defines it and which nothing else needs
    (*removable*: its row of the Newton matrix has no diagonal entry, and a pivot order fixed from
    the sparsity pattern, as the C backends' LDL, may meet a zero pivot). The check is repeated
    without the removable entries and their equalities, which finds the entries that only those
    equalities used (not determined: singular);
  - an equality that depends on no variable;
  - a Newton matrix singular for every value (no perfect matching of its pattern);
  - linearly dependent equalities (the rank of their Jacobian at random values).

- :class:`DecoupledWarning`, harmless to the solver but often a modelling slip (a horizon one step
  too long, a missing coupling): an entry whose every cost term and constraint involves no other
  entry (the removable ones left out), so its value is set by its own terms and affects nothing
  else. Not raised when every entry is decoupled (a separable problem).

- :class:`DomainWarning`, a step may leave the domain of a function: the argument of a logarithm, a
  square root or a power that is not an integer, which no inequality keeps positive
  (:mod:`~pytenscalc.solvers.domain`).
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse
import scipy.sparse.csgraph

from ..codegen.core.computation import Computation
from ..codegen.core.scalarization import scalarize
from ..symbolic.arithmetic import tensor_sum
from ..symbolic.constructors import variable
from ..symbolic.evaluate import evaluate
from ..symbolic.gradient import gradient
from ..symbolic.node import Expression
from ..symbolic.shaping import concatenate, reshape
from ..symbolic.structured import entry_position
from .domain import describe, unsafe_arguments
from .problem import pack_variables, variables_in

# entries listed in one message before "and N more"
MAX_LISTED = 8
# largest Jacobian of the equalities (rows times columns) whose rank is computed
MAX_RANK_ENTRIES = 4_000_000
# singular values below this times the largest count as zero
RANK_TOLERANCE = 1e-9
# the functions of :class:`DomainWarning`, in words
_FUNCTIONS = {"log": "logarithm", "sqrt": "square root", "power": "power"}


class StructureWarning(UserWarning):
    """The structure of the problem makes the Newton matrix singular, or hard to order with a
    pivot order fixed from its sparsity pattern: the solve may fail (:func:`check_structure`)."""


class DecoupledWarning(UserWarning):
    """Some entries of the variables are decoupled from the rest of the problem: harmless to the
    solver, but often a modelling slip (:func:`check_structure`)."""


class DomainWarning(UserWarning):
    """No inequality keeps the argument of a logarithm, a square root or a power that is not an
    integer positive: a step of the solver may make it negative, and the solve then stops with the
    exit reason ``NAN`` (:func:`check_structure`)."""


@dataclass
class Player:
    """A player of the problem: the variables whose rows of the Newton matrix are the gradient of
    its Lagrangian.

    Attributes:
        objective (Expression): its cost.
        variables (list[str]): the groups of variables it owns (``"variables1"``, ...).
        constraints (list[str]): the groups of constraints of its Lagrangian.
    """

    objective: Expression
    variables: list[str]
    constraints: list[str]


@dataclass
class _Constraint:
    """One constraint of the user's, flattened."""

    label: str  # "constraints[2]"
    kind: str  # "equality", "inequality" or "matrix"
    expression: Expression
    rows: list[int] = field(default_factory=list)  # its scalar rows (not for "matrix")


def _index_text(index: tuple[int, ...]) -> str:
    return "[" + ", ".join(str(i) for i in index) + "]"


def _entry_name(name: str, shape: tuple[int, ...], k: int) -> str:
    if not shape:
        return name
    return name + _index_text(tuple(int(i) for i in np.unravel_index(k, shape)))


def _listing(names: list[str]) -> str:
    if len(names) <= MAX_LISTED:
        return ", ".join(names)
    return ", ".join(names[:MAX_LISTED]) + f" and {len(names) - MAX_LISTED} more"


class _Names:
    """Names of the entries of the variables and of the scalar constraints."""

    def __init__(self, variables: list[Expression], constraints: list[_Constraint]) -> None:
        self.variables = variables
        self.offsets = np.cumsum([0] + [v.size for v in variables])
        self.constraints = constraints
        self.row_constraint: list[tuple[_Constraint, int]] = []
        for c in constraints:
            if c.kind == "matrix":
                continue
            for k in range(c.expression.size):
                c.rows.append(len(self.row_constraint))
                self.row_constraint.append((c, k))

    def variable_of(self, entry: int) -> int:
        return int(np.searchsorted(self.offsets, entry, side="right")) - 1

    def entry(self, entry: int) -> str:
        v = self.variable_of(entry)
        var = self.variables[v]
        k = entry - int(self.offsets[v])
        if var.structure is not None:
            # a free entry of a structured matrix, named by the entry of the matrix that stands
            # for it (the lower triangle of a symmetric matrix)
            return var.name + _index_text(entry_position(var.structure, k))
        return _entry_name(var.name, var.shape, k)

    def entries(self, entries: Sequence[int]) -> str:
        """The entries, a variable named alone when all its entries are listed."""
        chosen = sorted(set(entries))
        names = []
        by_variable: dict[int, list[int]] = {}
        for e in chosen:
            by_variable.setdefault(self.variable_of(e), []).append(e)
        for v, members in by_variable.items():
            var = self.variables[v]
            if len(members) == var.size and var.size > 1:
                names.append(f"{var.name} (every entry)")
            else:
                names += [self.entry(e) for e in members]
        return _listing(names)

    def row(self, row: int) -> str:
        c, k = self.row_constraint[row]
        if not c.expression.shape:
            return f"the {c.kind} {c.label}"
        index = tuple(int(i) for i in np.unravel_index(k, c.expression.shape))
        return f"the {c.kind} {c.label} at {_index_text(index)}"

    def rows(self, rows: Sequence[int]) -> str:
        return _listing([self.row(r) for r in sorted(set(rows))])


def _pattern(sparsity, shape: tuple[int, int]) -> scipy.sparse.csr_matrix:
    """The pattern of a matrix, as a CSR matrix of ones."""
    subscripts = sparsity.subscripts()
    rows, columns = (subscripts[0], subscripts[1]) if subscripts.size else ([], [])
    data = np.ones(len(rows))
    return scipy.sparse.csr_matrix((data, (rows, columns)), shape=shape)


def check_structure(
    variables: dict[str, Sequence[Expression]],
    constraints: dict[str, Sequence[Expression]],
    players: list[Player],
) -> list[str]:
    """Warn about the structures of a problem that make its Newton matrix singular or hard to
    order (:class:`StructureWarning`), about decoupled entries (:class:`DecoupledWarning`), and
    about functions whose arguments may leave their domain (:class:`DomainWarning`); see the
    module's docstring.

    Args:
        variables (dict[str, Sequence[Expression]]): the variables, by group (``"variables"``,
            ``"variables1"``, ``"latent_variables"``, ...), in an order where each player's groups
            are next to each other.
        constraints (dict[str, Sequence[Expression]]): the constraints, by group, as the user
            gave them (``==``, ``>=``, ``<=``, ``matrix_ge``, ``matrix_le``).
        players (list[Player]): the players.

    Returns:
        list[str]: the messages of the warnings raised.
    """
    groups = list(variables)
    all_variables = [v for g in groups for v in variables[g]]
    if not all_variables:
        return []
    offsets: dict[str, tuple[int, int]] = {}
    start = 0
    for g in groups:
        size = sum(v.size for v in variables[g])
        offsets[g] = (start, start + size)
        start += size
    nz = start
    owned: list[tuple[int, int]] = []
    for p in players:
        spans = sorted(offsets[g] for g in p.variables)
        for a, b in itertools.pairwise(spans):
            if a[1] != b[0]:
                raise ValueError("internal error: a player's variables must be contiguous")
        owned.append((spans[0][0], spans[-1][1]))

    parsed: list[_Constraint] = []
    for group, items in constraints.items():
        for k, c in enumerate(items):
            kind = {"iszero": "equality", "ispositive": "inequality"}.get(
                c.kind, "matrix" if c.kind == "ispositivedefinite" else None
            )
            if kind is None:
                continue
            parsed.append(_Constraint(f"{group}[{k}]", kind, c.operands[0]))
    names = _Names(all_variables, parsed)
    group_of = {id(c): c.label.split("[")[0] for c in parsed}

    messages: list[tuple[str, type]] = []

    def add(category: type, *parts: str) -> None:
        messages.append(("".join(parts), category))

    unsafe = unsafe_arguments(
        [*(p.objective for p in players), *(c.expression for c in parsed)],
        all_variables,
        [c.expression for c in parsed if c.kind == "inequality"],
        [c.expression for c in parsed if c.kind == "matrix"],
    )
    if unsafe:
        listed = []
        for u in unsafe:
            some = len(u.entries) < u.argument.size
            entries = f" (entries {_listing([_index_text(i) for i in u.entries])})" if some else ""
            listed.append(f"{describe(u.argument)}{entries}, of a {_FUNCTIONS[u.function]}")
        add(
            DomainWarning,
            f"no inequality is found that keeps these arguments positive: "
            f"{_listing(list(dict.fromkeys(listed)))}. The solver keeps the inequalities at every "
            "step, but the equalities only at the solution, so a step may make such an argument "
            "negative, where the function has no value: the solve can then stop with the exit "
            "reason NAN. Add the constraint argument >= 0; or, if the argument is positive for "
            "another reason, say so with nonneg=True: tc.log(argument, nonneg=True)",
        )

    # the problem on one vector z
    expressions: list = [[p.objective for p in players], [c.expression for c in parsed]]
    z = pack_variables(all_variables, "z__", expressions)
    objectives, packed = expressions
    for c, e in zip(parsed, packed):
        c.expression = e

    def flat(e: Expression) -> Expression:
        return reshape(e, (e.size,))

    scalar = [c for c in parsed if c.kind != "matrix"]
    equalities = [c for c in scalar if c.kind == "equality"]
    inequalities = [c for c in scalar if c.kind == "inequality"]
    matrices = [c for c in parsed if c.kind == "matrix"]

    # dual variables of each player's constraints, pieces of one vector y
    dual_sizes = [
        sum(c.expression.size for c in scalar if group_of[id(c)] in p.constraints) for p in players
    ]
    y = variable("y__", sum(dual_sizes)) if sum(dual_sizes) else None
    position = 0
    residual: list[Expression] = []
    complementarity: list[Expression] = []
    row_names: list[tuple[str, int]] = []  # ("entry", z index) or ("constraint", row)
    for p, objective, (a, b) in zip(players, objectives, owned):
        lagrangian = objective
        for c in scalar:
            if group_of[id(c)] not in p.constraints:
                continue
            dual = reshape(y[position : position + c.expression.size], c.expression.shape)
            position += c.expression.size
            if c.kind == "equality":
                lagrangian = lagrangian + tensor_sum(dual * c.expression)
            else:
                lagrangian = lagrangian - tensor_sum(dual * c.expression)
                complementarity.append(flat(dual * c.expression))
        for k, c in enumerate(matrices):
            if group_of[id(c)] in p.constraints:
                dual = variable(f"Lambda{k}__", c.expression.shape)
                lagrangian = lagrangian - tensor_sum(dual * c.expression)
        lagrangian_z = gradient(lagrangian, z)
        residual.append(lagrangian_z if (a, b) == (0, nz) else lagrangian_z[a:b])
        row_names += [("entry", e) for e in range(a, b)]
    residual += [flat(c.expression) for c in equalities]
    row_names += [("constraint", r) for c in equalities for r in c.rows]
    residual += complementarity
    row_names += [("constraint", r) for c in inequalities for r in c.rows]
    stacked = residual[0] if len(residual) == 1 else concatenate(residual, axis=0)
    newton = gradient(stacked, z)
    if y is not None:
        newton = concatenate([newton, gradient(stacked, y)], axis=1)

    objective_gradients = [gradient(o, z) for o in objectives]
    objective_hessians = [gradient(g, z) for g in objective_gradients]
    jacobians = [gradient(flat(c.expression), z) for c in scalar]
    matrix_jacobians = [gradient(c.expression, z) for c in matrices]

    code = Computation()
    code.rewrite_rules = ()  # only the patterns matter here, and the rewrites can take minutes
    gets = [newton, *objective_gradients, *objective_hessians, *jacobians, *matrix_jacobians]
    for v in variables_in(gets).values():
        code.declare_set(v)
    code.declare_get(gets, "patterns")
    patterns = scalarize(code, patterns_only=True)

    def entries_of(e: Expression) -> np.ndarray:
        subscripts = patterns.sparsity_of(e).subscripts()
        return np.unique(subscripts[-1]) if subscripts.size else np.zeros(0, dtype=np.int64)

    cost_entries = [set(entries_of(g).tolist()) for g in objective_gradients]
    hessian_patterns = [_pattern(patterns.sparsity_of(h), (nz, nz)) for h in objective_hessians]
    nrows = len(names.row_constraint)
    jacobian = scipy.sparse.lil_matrix((nrows, nz))
    for c, j in zip(scalar, jacobians):
        block = _pattern(patterns.sparsity_of(j), (c.expression.size, nz)).tocoo()
        for r, e in zip(block.row, block.col):
            jacobian[c.rows[r], e] = 1
    row_entries = [set(r) for r in jacobian.tocsr().tolil().rows]
    matrix_entries = [set(entries_of(j).tolist()) for j in matrix_jacobians]

    # players of each entry, and the constraints each one's Lagrangian has
    players_of = [[i for i, (a, b) in enumerate(owned) if a <= e < b] for e in range(nz)]

    def counts_for(e: int, c: _Constraint) -> bool:
        return any(group_of[id(c)] in players[i].constraints for i in players_of[e])

    def in_cost(e: int) -> bool:
        return any(e in cost_entries[i] for i in players_of[e])

    entry_rows: list[set[int]] = [set() for _ in range(nz)]
    for c in scalar:
        for r in c.rows:
            for e in row_entries[r]:
                if counts_for(e, c):
                    entry_rows[e].add(r)
    entry_matrices: list[set[int]] = [set() for _ in range(nz)]
    for k, (c, used) in enumerate(zip(matrices, matrix_entries)):
        for e in used:
            if counts_for(e, c):
                entry_matrices[e].add(k)
    row_kind = [
        "equality" if c.kind == "equality" else "inequality" for c, _ in names.row_constraint
    ]

    # removable entries: in one equality only, repeated without them and their equalities
    active_rows = set(range(nrows))
    removed: dict[int, int] = {}  # entry -> its equality
    pending = list(range(nz))
    while pending:
        e = pending.pop()
        if e in removed or in_cost(e) or entry_matrices[e]:
            continue
        rows = entry_rows[e] & active_rows
        if len(rows) != 1:
            continue
        (r,) = rows
        if row_kind[r] != "equality":
            continue
        removed[e] = r
        active_rows.discard(r)
        pending += [o for o in row_entries[r] if o not in removed]

    unused = [
        e
        for e in range(nz)
        if e not in removed and not in_cost(e) and not entry_matrices[e] and not entry_rows[e]
    ]
    if unused:
        add(
            StructureWarning,
            f"{names.entries(unused)} appear(s) in neither the cost nor any constraint (of its "
            "player): the Newton matrix is singular",
        )
    if removed:
        pairs = sorted(removed.items())
        listed = _listing([f"{names.entry(e)} only in {names.row(r)}" for e, r in pairs])
        add(
            StructureWarning,
            f"variables that appear only in the equality that defines them, which nothing else "
            f"needs: {listed}. The solve may meet a zero pivot (with a pivot order fixed from the "
            "sparsity pattern, as the C backends' LDL); such a variable and its equality can "
            "often be removed from the problem",
        )
    useless = [
        e
        for e in range(nz)
        if e not in removed
        and e not in unused
        and not in_cost(e)
        and not entry_matrices[e]
        and not (entry_rows[e] & active_rows)
    ]
    if useless:
        rows = sorted({r for e in useless for r in entry_rows[e]})
        add(
            StructureWarning,
            f"{names.entries(useless)} appear(s) only in equalities that define removable "
            f"variables ({names.rows(rows)}), so the problem does not determine its value: the "
            "Newton matrix is singular",
        )
    empty = [r for r in range(nrows) if row_kind[r] == "equality" and not row_entries[r]]
    if empty:
        add(
            StructureWarning,
            f"{names.rows(empty)} depend(s) on no variable: the Newton matrix is singular",
        )

    # perfect matching of the Newton matrix's pattern
    matrix = _pattern(patterns.sparsity_of(newton), newton.shape).tolil()
    if len(players) == 1:
        for used in matrix_entries:  # the matrix inequalities' block couples their entries
            for i in used:
                for j in used:
                    matrix[i, j] = 1
    matrix = matrix.tocsr()
    matching = scipy.sparse.csgraph.maximum_bipartite_matching(matrix, perm_type="column")
    unmatched = [k for k in range(matrix.shape[0]) if matching[k] < 0]
    # explained by the warnings above: the useless entries' equalities and the removable entries
    # they define
    explained_rows = {r for e in useless for r in entry_rows[e]} | set(empty)
    reported_entries = set(unused) | set(useless)
    explained_entries = reported_entries | {e for e, r in removed.items() if r in explained_rows}
    unmatched_entries = [row_names[k][1] for k in unmatched if row_names[k][0] == "entry"]
    unmatched_rows = [row_names[k][1] for k in unmatched if row_names[k][0] == "constraint"]
    new_entries = [e for e in unmatched_entries if e not in explained_entries]
    new_rows = [r for r in unmatched_rows if r not in explained_rows]
    if new_entries or new_rows:
        what = []
        if new_entries:
            what.append(f"the conditions of optimality of {names.entries(new_entries)}")
        if new_rows:
            what.append(names.rows(new_rows))
        add(
            StructureWarning,
            f"the Newton matrix is singular for every value of the variables and parameters "
            f"(structural rank {matrix.shape[0] - len(unmatched)} of {matrix.shape[0]}): "
            f"dependent constraints, or variables that the problem does not determine; "
            f"unmatched: {' and '.join(what)}",
        )
    elif equalities and not unmatched_rows:
        dependent = _dependent_equalities(equalities, z, nz, set(empty))
        for rows in dependent:
            add(
                StructureWarning,
                f"{names.rows(rows)} are linearly dependent (at random values of the variables "
                "and parameters): the Newton matrix is singular",
            )

    # decoupled entries
    def coupled(e: int) -> bool:
        for i in players_of[e]:
            if e in cost_entries[i]:
                row = hessian_patterns[i].getrow(e).indices
                if any(o != e and o not in removed for o in row):
                    return True
        if entry_matrices[e]:
            return True
        for r in entry_rows[e] & active_rows:
            if any(o != e and o not in removed for o in row_entries[r]):
                return True
        return False

    candidates = [e for e in range(nz) if e not in removed and e not in reported_entries]
    decoupled = [e for e in candidates if not coupled(e)]
    if decoupled and len(decoupled) < len(candidates):
        add(
            DecoupledWarning,
            f"decoupled variables: {names.entries(decoupled)}: every cost term and constraint "
            "that involves one of them involves no other variable (apart from the removable "
            "ones), so its value is set by its own terms and affects nothing else. "
            "Harmless to the solver, but often a modelling slip (a horizon one step too long, a ",
            "missing coupling)",
        )

    # attributed to the user's call of the solver generator
    import pedigrees

    skip = (str(Path(__file__).parents[1]), str(Path(pedigrees.__file__).parent))
    for text, category in messages:
        warnings.warn(text, category, skip_file_prefixes=skip)
    return [text for text, _ in messages]


def _dependent_equalities(
    equalities: list[_Constraint], z: Expression, nz: int, skip: set[int]
) -> list[list[int]]:
    """Groups of linearly dependent equalities, from the rank of their Jacobian at random values.

    Args:
        equalities (list[_Constraint]): the equalities, functions of ``z``.
        z (Expression): the vector of all variables.
        nz (int): its size.
        skip (set[int]): rows left out (those that depend on no variable).

    Returns:
        list[list[int]]: the rows of each dependent group (empty when the Jacobian is too large
        to check, or when its value at the random point is not finite).
    """
    rows = [r for c in equalities for r in c.rows]
    if len(rows) * nz > MAX_RANK_ENTRIES:
        return []
    stacked = [reshape(c.expression, (c.expression.size,)) for c in equalities]
    vector = stacked[0] if len(stacked) == 1 else concatenate(stacked, axis=0)
    jacobian_expression = gradient(vector, z)
    rng = np.random.default_rng(0)
    values = {
        v.name: rng.uniform(0.5, 1.5, v.shape) for v in variables_in([jacobian_expression]).values()
    }
    with np.errstate(all="ignore"):
        value = np.asarray(evaluate(jacobian_expression, values), dtype=float)
    if not np.all(np.isfinite(value)):
        return []
    keep = [k for k, r in enumerate(rows) if r not in skip]
    value = value[keep]
    if value.size == 0:
        return []
    _, singular, vt = np.linalg.svd(value.T, full_matrices=True)
    largest = singular[0] if singular.size else 0.0
    rank = int(np.sum(singular > RANK_TOLERANCE * max(largest, 1e-300)))
    if rank == value.shape[0]:
        return []
    groups = []
    for null in vt[rank:]:  # combinations of the rows that vanish
        members = np.flatnonzero(np.abs(null) > 1e-6 * np.abs(null).max())
        groups.append([rows[keep[k]] for k in members])
    return groups[:3]


def reaches_latent(
    latent_equalities: Sequence[Expression],
    latent_variables: Sequence[Expression],
    sources: Sequence[Expression],
    others: Sequence[Expression],
    constraints: Sequence[Expression],
) -> bool:
    """Whether some constraint depends on an entry of the latent variables that the source
    variables move through the latent equalities, by the sparsity patterns.

    The latent equalities ``H(z) = 0`` define the latent variables ``x``: with ``H_x`` invertible,
    ``dx = -inv(H_x) H_s ds`` for the sources ``s``. Each equality is matched to an entry of ``x``
    (a perfect matching of the pattern of ``H_x``): the matched entry moves with every source and
    every other latent entry of its equality, transitively, which gives the pattern of
    ``inv(H_x) H_s``.

    Args:
        latent_equalities (Sequence[Expression]): the expressions that must be zero.
        latent_variables (Sequence[Expression]): the latent variables.
        sources (Sequence[Expression]): the variables whose influence is followed.
        others (Sequence[Expression]): the other variables that the expressions use.
        constraints (Sequence[Expression]): the expressions of the constraints checked.

    Returns:
        bool: True when a constraint uses an entry that the sources move, or when the pattern of
        ``H_x`` has no perfect matching (``x`` then is not defined by ``H``).
    """
    if not latent_variables or not constraints:
        return False
    if not latent_equalities:
        return True
    variables = [*sources, *latent_variables, *others]
    n_sources = sum(v.size for v in sources)
    n_latent = sum(v.size for v in latent_variables)

    def flat(items: Sequence[Expression]) -> Expression:
        pieces = [reshape(e, (e.size,)) for e in items]
        return pieces[0] if len(pieces) == 1 else concatenate(pieces, axis=0)

    expressions: list = [flat(latent_equalities), flat(constraints)]
    z = pack_variables(variables, "z__", expressions)
    h, c = expressions
    h_z = gradient(h, z)
    c_z = gradient(c, z)
    code = Computation()
    for v in variables_in([h_z, c_z]).values():
        code.declare_set(v)
    code.declare_get([h_z, c_z], "patterns")
    patterns = scalarize(code, patterns_only=True)
    nz = z.size
    h_pattern = _pattern(patterns.sparsity_of(h_z), (h.size, nz)).tocsr()
    c_pattern = _pattern(patterns.sparsity_of(c_z), (c.size, nz)).tocsc()
    latent = slice(n_sources, n_sources + n_latent)
    h_x = h_pattern[:, latent]
    if h_x.shape[0] != n_latent:
        return True
    matching = scipy.sparse.csgraph.maximum_bipartite_matching(h_x, perm_type="column")
    if np.any(matching < 0):
        return True
    rows_of_latent = h_x.tocsc()  # the equalities of each latent entry
    moved = np.zeros(n_latent, dtype=bool)
    queue = [int(matching[r]) for r in range(h.size) if h_pattern[r, :n_sources].nnz > 0]
    while queue:
        j = queue.pop()
        if moved[j]:
            continue
        moved[j] = True
        column = rows_of_latent.indices[rows_of_latent.indptr[j] : rows_of_latent.indptr[j + 1]]
        queue += [int(matching[r]) for r in column if not moved[matching[r]]]
    used = c_pattern[:, latent].getnnz(axis=0) > 0
    return bool(np.any(used & moved))
