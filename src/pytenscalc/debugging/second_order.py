"""The directions that break the second-order conditions at a solver's last iterate (the guide's
Step 4).

At a local solution, each player's Hessian of the Lagrangian, with the curvature of its
inequalities added (the Schur complement of the inequality block of the Newton matrix) and
restricted to the directions that keep its equality constraints, has a sign: positive for a
minimizer, negative for a maximizer. :func:`second_order_directions` computes, for each player,
the eigenvalues of that reduced Hessian (the curvatures) and their eigenvectors, as directions in
the player's variables, from the Newton matrix ``Hess_`` at the last iterate:

- ``tc.optimize``: the minimizer.
- ``tc.minmax``: the maximizer (its block, with the minimizer's variables fixed), and the
  minimizer with the maximizer's variables and duals eliminated (the maximizer responds).
- ``tc.equilibrium``: each player, with the other player's variables fixed (the latent variables
  belong to both, as do their constraints).

The Newton matrix is that of the scaled problem (``scale_cost``, ``scale_inequalities``); the
curvatures are divided by the cost's scale, which gives those of the problem as written, and the
directions do not depend on the scales. The inequalities add their barrier curvature
``lambda / F`` times their gradients, large along nearly active ones. The eigenvalues are dense:
use it on problems up to a few thousand variables.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import scipy.linalg


@dataclasses.dataclass
class PlayerCurvature:
    """The second-order condition of one player at the last iterate.

    Attributes:
        player (str): ``"minimizer"``, ``"maximizer"``, ``"player 1"`` or ``"player 2"``.
        sign (int): the sign the curvatures must have at a local solution: 1 for a minimizer,
            -1 for a maximizer.
        curvatures (np.ndarray): the eigenvalues of the reduced Hessian, the wrong ones first
            (sorted by ``sign * curvature``, increasing). shape: (k,), with k the number of
            directions that keep the equality constraints.
        directions (np.ndarray): their eigenvectors, as directions in the player's variables
            (unit norm). shape: (n, k), with n the number of the player's variables.
        variables (list[str]): the entry of each row of ``directions``, such as ``"x[2, 0]"``.
        tolerance (float): curvatures with ``sign * curvature`` at most ``tolerance`` times the
            largest absolute curvature count as wrong (flat directions included).
    """

    player: str
    sign: int
    curvatures: np.ndarray
    directions: np.ndarray
    variables: list[str]
    tolerance: float

    @property
    def wrong(self) -> int:
        """The number of directions with the wrong curvature or none (flat)."""
        scale = max(float(np.max(np.abs(self.curvatures), initial=0.0)), 1e-300)
        return int(np.sum(self.sign * self.curvatures <= self.tolerance * scale))

    def describe(self, entries: int = 5, directions: int | None = None) -> str:
        """A text with the wrong curvatures and the variables their directions move most.

        Args:
            entries (int): the largest entries listed for each direction.
            directions (int | None): the most directions listed (default all the wrong ones).

        Returns:
            str: the text.
        """
        wanted = "positive" if self.sign > 0 else "negative"
        count = len(self.curvatures)
        lines = [
            f"{self.player}: {self.wrong} of {count} curvatures not {wanted}"
            + ("" if count else " (no direction keeps the equalities)")
        ]
        shown = self.wrong if directions is None else min(directions, count)
        for k in range(shown):
            vector = self.directions[:, k]
            largest = np.argsort(-np.abs(vector))[:entries]
            moves = ", ".join(f"{self.variables[i]} {vector[i]:+.3f}" for i in largest)
            lines.append(f"  curvature {self.curvatures[k]:+.4e}: {moves}")
        return "\n".join(lines)


def _entries(shapes: dict[str, list[int]]) -> list[str]:
    """The name of each entry of the variables packed in this order (row-major, as
    ``pack_variables``)."""
    names = []
    for name, shape in shapes.items():
        size = int(np.prod(shape, dtype=int))
        if not shape:
            names.append(name)
            continue
        for k in range(size):
            index = np.unravel_index(k, shape)
            names.append(f"{name}[{', '.join(str(int(i)) for i in index)}]")
    return names


def _newton_matrix(solver: Any) -> np.ndarray:
    """The output ``Hess_`` of the solver, at the last iterate, as a dense array."""
    size = sum(solver.sizes) if getattr(solver, "variant", "") != "equilibrium" else None
    found = None
    for name, description in (solver.expressions.get("outputs") or {}).items():
        if str(description.get("text", "")).startswith("Hess_["):
            found = name
            break
    if found is None:
        raise ValueError(
            "the solver has no output Hess_ (the Newton matrix): rebuild it with "
            '"Hess": tc.variable("Hess_", n, n) among its outputs, n its size'
            + (f" ({size})" if size is not None else "")
            + ", or pass newton_matrix"
        )
    value = solver.get_outputs()[found]
    return np.asarray(value.toarray() if hasattr(value, "toarray") else value, dtype=float)


def _without_multiples(solver: Any, matrix: np.ndarray) -> np.ndarray:
    """The Newton matrix without the multiples of the identity that the solver added to the Hessians,
    which hide a wrong curvature (at a saddle, the default ``regularization`` keeps them large)."""
    getter = getattr(solver, "_get_hessian_multiples", None)
    if getter is None:
        return matrix
    multiples = np.atleast_1d(np.asarray(getter(), dtype=float)).ravel()  # shape: (1,) or (2,)
    matrix = matrix.copy()
    if getattr(solver, "variant", "") == "minmax":
        nU, nD = solver.blocks["u"], solver.blocks["d"]
        multiple_u, multiple_d = multiples
        matrix[range(nU), range(nU)] -= multiple_u
        maximizer = range(nU, nU + nD)
        matrix[maximizer, maximizer] += multiple_d
    else:
        nU = solver.sizes[0]
        matrix[range(nU), range(nU)] -= multiples[0]
    return matrix


def _ranges(sizes: list[tuple[str, int]]) -> dict[str, np.ndarray]:
    """The indices of consecutive blocks of the given sizes, by name."""
    ranges, start = {}, 0
    for name, size in sizes:
        ranges[name] = np.arange(start, start + size)
        start += size
    return ranges


def _reduced(
    matrix: np.ndarray,
    keep: tuple[np.ndarray, np.ndarray],
    eliminate: tuple[np.ndarray, np.ndarray],
    equalities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The Schur complement of the ``eliminate`` block of the matrix on the ``keep`` block, and a
    basis of the null space of the equalities' rows on the kept columns.

    Args:
        matrix (np.ndarray): the Newton matrix. shape: (m, m).
        keep (tuple[np.ndarray, np.ndarray]): the rows and columns kept (the player's gradient
            rows and variables), as many of each.
        eliminate (tuple[np.ndarray, np.ndarray]): the rows and columns eliminated, as many of
            each.
        equalities (np.ndarray): the rows of the player's equality constraints.

    Returns:
        tuple[np.ndarray, np.ndarray]: the complement, shape (n, n), and the basis, shape (n, k).
    """
    rows, columns = keep
    eliminated_rows, eliminated_columns = eliminate
    complement = matrix[np.ix_(rows, columns)]
    tiny = np.finfo(float).tiny
    if len(eliminated_rows):
        block = matrix[np.ix_(eliminated_rows, eliminated_columns)]
        coupling = matrix[np.ix_(eliminated_rows, columns)]
        # lstsq, for a singular block, takes as 0 the singular values that are small next to the
        # largest one, which nearly active inequalities make huge: scale the rows and columns first
        row_scale = 1 / np.sqrt(np.maximum(np.abs(block).max(axis=1), tiny))  # shape: (p,)
        column_scale = 1 / np.sqrt(np.maximum(np.abs(block).max(axis=0), tiny))  # shape: (p,)
        scaled = row_scale[:, None] * block * column_scale  # shape: (p, p)
        solved = np.linalg.lstsq(scaled, row_scale[:, None] * coupling, rcond=None)[0]
        solved = column_scale[:, None] * solved  # shape: (p, n)
        complement = complement - matrix[np.ix_(rows, eliminated_columns)] @ solved
    if len(equalities):
        basis = scipy.linalg.null_space(matrix[np.ix_(equalities, columns)])
    else:
        basis = np.eye(len(columns))
    return complement, basis


def second_order_directions(
    solver: Any,
    newton_matrix: np.ndarray | None = None,
    tolerance: float = 1e-8,
) -> list[PlayerCurvature]:
    """The curvatures and directions of each player's reduced Hessian at the solver's last
    iterate, the wrong ones first (see the module's documentation).

    Call it after ``solve``, for instance when the reason is ``WRONG_INERTIA``, or to check that
    a point found without ``check_inertia`` is a local solution.

    Args:
        solver (Any): an instance of a class generated by ``tc.optimize``, ``tc.minmax`` or
            ``tc.equilibrium``, after a solve, with the output ``Hess_`` (declared with
            ``tc.variable("Hess_", n, n)``) unless ``newton_matrix`` is given.
        newton_matrix (np.ndarray | None): the Newton matrix at the last iterate, without multiples
            of the identity (default: the solver's output ``Hess_``, less the multiples that the
            solver added). shape: (n, n).
        tolerance (float): curvatures with the wrong sign, or of the right sign but at most
            ``tolerance`` times the largest absolute one, count as wrong.

    Returns:
        list[PlayerCurvature]: one per player (for a min-max, the maximizer first).

    Raises:
        ValueError: when the solver has no output ``Hess_`` and ``newton_matrix`` is not given,
            or was saved without its block sizes (generated by an older pytenscalc).
    """
    if newton_matrix is None:
        matrix = _without_multiples(solver, _newton_matrix(solver))
    else:
        matrix = np.asarray(newton_matrix)
    variant = getattr(solver, "variant", "optimize")
    blocks = getattr(solver, "blocks", None)
    problem = solver.problem
    scale_getter = getattr(solver, "_get_scale_cost", None)
    scale = float(scale_getter()) if scale_getter is not None else 1.0
    players: list[tuple[str, int, tuple, tuple, np.ndarray, list[str]]] = []
    if variant == "optimize":
        nU, nG, nF = solver.sizes
        index = _ranges([("u", nU), ("G", nG), ("F", nF)])
        players.append(
            (
                "minimizer",
                1,
                (index["u"], index["u"]),
                (index["F"], index["F"]),
                index["G"],
                _entries({**problem["variables"], **getattr(solver, "slacks", {})}),
            )
        )
    else:
        if blocks is None:
            raise ValueError(
                "the solver was saved without its block sizes (an older pytenscalc): rebuild it"
            )
        b = blocks
        if variant == "minmax":
            index = _ranges(
                [("u", b["u"]), ("d", b["d"]), ("Gu", b["Gu"]), ("Gd", b["Gd"]),
                 ("Fu", b["Fu"]), ("Fd", b["Fd"])]
            )  # fmt: skip
            # rows and columns of a block share their indices: the duals' columns are those of
            # their constraints' rows
            players.append(
                (
                    "maximizer",
                    -1,
                    (index["d"], index["d"]),
                    (index["Fd"], index["Fd"]),
                    index["Gd"],
                    _entries(problem["max_variables"]),
                )
            )
            eliminated = np.concatenate([index["d"], index["Gd"], index["Fu"], index["Fd"]])
            players.append(
                (
                    "minimizer",
                    1,
                    (index["u"], index["u"]),
                    (eliminated, eliminated),
                    index["Gu"],
                    _entries(problem["min_variables"]),
                )
            )
        elif variant == "equilibrium":
            nX = b["x"]
            rows = _ranges(
                [("u", b["u"]), ("d", b["d"]), ("fx", nX), ("gx", nX), ("Gu", b["Gu"]),
                 ("Gd", b["Gd"]), ("H", nX), ("Fu", b["Fu"]), ("Fd", b["Fd"])]
            )  # fmt: skip
            columns = _ranges(
                [("u", b["u"]), ("d", b["d"]), ("x", nX), ("P1nu", b["Gu"]), ("P1xnu", nX),
                 ("P2nu", b["Gd"]), ("P2xnu", nX), ("P1lambda", b["Fu"]),
                 ("P2lambda", b["Fd"])]
            )  # fmt: skip
            latent = _entries(problem["latent_variables"])
            for player, own, gradient_x, equality, inequality, multiplier, group in (
                ("player 1", "u", "fx", "Gu", "Fu", "P1lambda", "variables1"),
                ("player 2", "d", "gx", "Gd", "Fd", "P2lambda", "variables2"),
            ):
                players.append(
                    (
                        player,
                        1,
                        (
                            np.concatenate([rows[own], rows[gradient_x]]),
                            np.concatenate([columns[own], columns["x"]]),
                        ),
                        (rows[inequality], columns[multiplier]),
                        np.concatenate([rows[equality], rows["H"]]),
                        _entries(problem[group]) + latent,
                    )
                )
        else:
            raise ValueError(f"unknown solver variant {variant!r}")

    results = []
    for player, sign, keep, eliminate, equalities, names in players:
        complement, basis = _reduced(matrix, keep, eliminate, equalities)
        reduced = basis.T @ complement @ basis
        curvatures, vectors = np.linalg.eigh((reduced + reduced.T) / 2)
        order = np.argsort(sign * curvatures, kind="stable")
        curvatures = curvatures[order] / scale
        directions = basis @ vectors[:, order]  # shape: (n, k)
        results.append(PlayerCurvature(player, sign, curvatures, directions, names, tolerance))
    return results


def describe_second_order(solver: Any, entries: int = 5, **options: Any) -> str:
    """The text of :meth:`PlayerCurvature.describe` for each player.

    Args:
        solver (Any): the solver, after a solve (as :func:`second_order_directions`).
        entries (int): the largest entries listed for each direction.
        **options (Any): ``newton_matrix`` and ``tolerance`` of
            :func:`second_order_directions`.

    Returns:
        str: the text.
    """
    results = second_order_directions(solver, **options)
    return "\n".join(result.describe(entries) for result in results)
