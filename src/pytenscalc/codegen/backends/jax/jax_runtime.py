"""Helpers called by the code that :class:`pytenscalc.codegen.backends.jax.JaxFormat` generates.

Importing this module switches on JAX's float64 (``jax_enable_x64``), a global JAX setting: the
generated classes compute in double precision, as the other backends do.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import jax  # pyright: ignore[reportMissingImports]
import jax.numpy as jnp  # pyright: ignore[reportMissingImports]
import jax.scipy.linalg  # pyright: ignore[reportMissingImports]
import numpy as np

from ....symbolic.componentwise import function

jax.config.update("jax_enable_x64", True)


def componentwise_function(name: str) -> Callable[..., Any]:
    """JAX version of a registered componentwise function.

    Args:
        name (str): its name.

    Returns:
        Callable[..., Any]: ``f(x, *parameters)`` on JAX arrays.

    Raises:
        ValueError: if the function was registered without a JAX version.
    """
    jax_function = function(name).jax_function
    if jax_function is None:
        raise ValueError(
            f"componentwise function {name!r} has no JAX version: give jax_function to register()"
        )
    return jax_function


def ldl(matrix: jax.Array) -> tuple[jax.Array, jax.Array]:
    """LDL factorization without pivoting, ``matrix = L diag(d) L'``, as the reference
    (:func:`pytenscalc.symbolic.evaluate._ldl`), column by column in a ``lax.fori_loop``.

    Args:
        matrix (jax.Array): symmetric matrix with nonzero leading principal minors, shape (n, n).

    Returns:
        tuple[jax.Array, jax.Array]: unit lower-triangular ``L``, shape (n, n), and ``d``, shape
        (n,).
    """
    n = matrix.shape[0]
    positions = jnp.arange(n)  # shape: (n,)

    def column(j: Any, carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        lower, diagonal = carry
        row = jnp.where(positions < j, lower[j], 0.0)  # L[j, :j], shape: (n,)
        pivot = matrix[j, j] - jnp.sum(row**2 * diagonal)
        below = (matrix[:, j] - lower @ (row * diagonal)) / pivot  # shape: (n,)
        lower = lower.at[:, j].set(jnp.where(positions > j, below, lower[:, j]))
        return lower, diagonal.at[j].set(pivot)

    start = (jnp.eye(n, dtype=matrix.dtype), jnp.zeros(n, dtype=matrix.dtype))
    return jax.lax.fori_loop(0, n, column, start)


@functools.cache
def _triangular_solver(lower: bool, unit_diagonal: bool) -> Callable[[jax.Array, jax.Array], Any]:
    """``solve(matrix, right)``: ``jax.scipy.linalg.solve_triangular``, with a rule for ``vmap``.

    On the CPU, JAX 0.4.38 calls LAPACK's ``trsm`` only for one matrix; a batch of matrices goes
    to XLA's expansion of the triangular solve, a loop over the columns whose every pass multiplies
    whole matrices: O(n^3) per problem instead of O(n^2). Under ``vmap`` the rule below solves
    with one matrix at a time instead (``lax.map``), or, when only the right-hand side is
    batched, solves with the batch as more columns. On the Newton matrices of ``sls_box_400_32``
    (96 by 96), a batch of 240 problems was 4 times faster.

    Args:
        lower (bool): whether the matrix is lower triangular (else upper).
        unit_diagonal (bool): whether its diagonal is taken as ones.

    Returns:
        Callable[[jax.Array, jax.Array], Any]: ``solve(matrix, right)``, for ``matrix`` of shape
        (n, n) and ``right`` of shape (n, m).
    """

    @jax.custom_batching.custom_vmap
    def solve(matrix: jax.Array, right: jax.Array) -> jax.Array:
        return jax.scipy.linalg.solve_triangular(
            matrix, right, lower=lower, unit_diagonal=unit_diagonal
        )

    @solve.def_vmap
    def solve_batch(
        size: int, batched: tuple[bool, bool], matrix: jax.Array, right: jax.Array
    ) -> tuple[jax.Array, bool]:
        matrix_batched, right_batched = batched
        if not matrix_batched:
            # one matrix: the problems' right-hand sides as more columns
            batch, n, m = right.shape
            columns = jnp.moveaxis(right, 0, 1).reshape(n, batch * m)  # shape: (n, batch * m)
            solution = solve(matrix, columns).reshape(n, batch, m)
            return jnp.moveaxis(solution, 1, 0), True  # shape: same as right.shape
        if not right_batched:
            right = jnp.broadcast_to(right, (size, *right.shape))  # shape: (size, n, m)
        return jax.lax.map(lambda pair: solve(*pair), (matrix, right)), True

    return solve


def _lu_factors(matrix: jax.Array) -> tuple[jax.Array, jax.Array]:
    """LU factorization with partial pivoting, as in ``jax.scipy.linalg.lu_factor``.

    Returns:
        tuple[jax.Array, jax.Array]: ``L`` and ``U`` packed in one matrix, and the row
        permutation ``perm`` (``matrix[perm] = L U``).
    """
    packed, pivots, _ = jax.lax.linalg.lu(matrix)
    return packed, _permutation(pivots)


def _permutation(pivots: jax.Array) -> jax.Array:
    """The row permutation of LAPACK's row swaps ``pivots``, shape (n,).

    As ``jax.lax.linalg.lu`` computes it, but with gathers and selects instead of the scatters of
    its loop, which under ``vmap`` on the CPU cost 0.4 ms per pass for 240 problems of size 96.
    """
    n = pivots.shape[0]
    positions = jnp.arange(n)  # shape: (n,)

    def swap(k: Any, permutation: jax.Array) -> jax.Array:
        other = pivots[k]
        swapped = jnp.where(positions == other, permutation[k], permutation)
        return jnp.where(positions == k, permutation[other], swapped)

    return jax.lax.fori_loop(0, n, swap, positions.astype(pivots.dtype))


@jax.tree_util.register_pytree_node_class
class JaxFactor:
    """Value of an ``ldl``, ``lu``, ``lu_sym`` or ``chol`` node: the matrix and its factors.

    - ``ldl``, ``lu`` and ``lu_sym``: ``first`` is the packed ``L`` and ``U`` of an LU with
      partial pivoting, ``second`` its row permutation. Solves, determinants and inverses use it,
      also for ``ldl``, as the dense reference (``np.linalg.solve``) does: an LDL without pivoting
      solves the indefinite Newton matrices of the solvers too inaccurately (on the min-max test
      ``5.5`` the direction error grew the multiple of the identity added to the equality block
      to 100). The LDL without pivoting, whose ``d`` gives the inertia, is computed only by
      :meth:`ldl_factors` (``ldl_l``, ``ldl_d``), as in the reference.
    - ``chol``: ``first`` is the lower-triangular Cholesky factor, ``second`` is unused.

    A pytree, so that it can be traced and carried by JAX's loops; its kind is static.

    Attributes:
        kind (str): ``"ldl"``, ``"lu"``, ``"lu_sym"`` or ``"chol"``.
        matrix (jax.Array): the matrix factored (for ``ldl`` and ``lu_sym``, symmetric, from its
            lower triangle), shape (n, n).
        first (jax.Array): the first factor.
        second (jax.Array): the second factor.
    """

    kind: str
    matrix: jax.Array
    first: jax.Array
    second: jax.Array

    def __init__(self, kind: str, matrix: jax.Array, first: jax.Array, second: jax.Array) -> None:
        self.kind = kind
        self.matrix = matrix
        self.first = first
        self.second = second

    def tree_flatten(self) -> tuple[tuple[jax.Array, ...], str]:
        return (self.matrix, self.first, self.second), self.kind

    @classmethod
    def tree_unflatten(cls, kind: str, children: tuple[jax.Array, ...]) -> JaxFactor:
        return cls(kind, *children)

    def solve(self, right: jax.Array) -> jax.Array:
        """Solve ``matrix @ z = right``, for ``right`` with any number of trailing dimensions.

        Args:
            right (jax.Array): right-hand side, shape (n, ...).

        Returns:
            jax.Array: the solution, shape same as right.shape.
        """
        n = self.matrix.shape[0]
        columns = jnp.asarray(right).reshape(n, -1)  # shape: (n, m)
        if self.kind == "chol":
            solution = _triangular_solver(True, False)(self.first, columns)
            solution = _triangular_solver(False, False)(self.first.T, solution)
        else:
            solution = _triangular_solver(True, True)(self.first, columns[self.second])
            solution = _triangular_solver(False, False)(self.first, solution)
        return solution.reshape(right.shape)

    def diagonal(self) -> jax.Array:
        """Diagonal whose product is the determinant, up to its sign for an LU.

        Returns:
            jax.Array: the diagonal of ``U`` of the LU, or the squares of the diagonal of the
            Cholesky factor; shape (n,).
        """
        if self.kind == "chol":
            return jnp.diagonal(self.first) ** 2
        return jnp.diagonal(self.first)

    def det(self) -> jax.Array:
        """Determinant of the matrix (shape ())."""
        product = jnp.prod(self.diagonal())
        if self.kind != "chol":
            # sign of the permutation: (-1) to the number of row swaps
            n = self.matrix.shape[0]
            swaps = jnp.sum(self._pivots() != jnp.arange(n))
            product = jnp.where(swaps % 2 == 0, product, -product)
        return product

    def _pivots(self) -> jax.Array:
        """Row swaps of the LU (LAPACK's ``ipiv``), from its permutation."""
        n = self.matrix.shape[0]

        def step(k: Any, carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            order, pivots = carry  # order: rows in their current positions
            position = jnp.argmax(order == self.second[k])
            row = order[k]
            order = order.at[k].set(order[position]).at[position].set(row)
            return order, pivots.at[k].set(position)

        start = (jnp.arange(n), jnp.zeros(n, dtype=jnp.arange(n).dtype))
        return jax.lax.fori_loop(0, n, step, start)[1]

    def logdet(self) -> jax.Array:
        """Logarithm of the absolute value of the determinant (shape ()), as ``slogdet``."""
        return jnp.sum(jnp.log(jnp.abs(self.diagonal())))

    def inv(self) -> jax.Array:
        """Inverse of the matrix, shape (n, n)."""
        n = self.matrix.shape[0]
        return self.solve(jnp.eye(n, dtype=self.matrix.dtype))

    def ldl_factors(self) -> tuple[jax.Array, jax.Array]:
        """``L`` and ``d`` of an LDL without pivoting of the matrix (``d`` gives its inertia)."""
        return ldl(self.matrix)

    def lu_factors(self) -> tuple[jax.Array, jax.Array]:
        """The row-permuted unit lower-triangular ``P' L`` and the upper-triangular ``U`` of an LU
        with partial pivoting, so that ``matrix = (P' L) U`` (as the reference)."""
        if self.kind != "chol":
            packed, permutation = self.first, self.second
        else:
            packed, permutation = _lu_factors(self.matrix)
        n = self.matrix.shape[0]
        lower = jnp.tril(packed, -1) + jnp.eye(n, dtype=packed.dtype)
        upper = jnp.triu(packed)
        return lower[jnp.argsort(permutation)], upper

    def dense(self) -> Any:
        """The reference value: :class:`pytenscalc.symbolic.evaluate.Factorization` of the matrix,
        as a numpy array."""
        from ....symbolic.evaluate import Factorization

        return Factorization(self.kind, np.asarray(self.matrix))


def factorize(kind: str, matrix: jax.Array) -> JaxFactor:
    """Factor a matrix.

    Args:
        kind (str): ``"ldl"``, ``"lu"``, ``"lu_sym"`` (all three an LU with partial pivoting) or
            ``"chol"``.
        matrix (jax.Array): the matrix, shape (n, n); for ``ldl`` and ``lu_sym`` only its lower
            triangle is read.

    Returns:
        JaxFactor: the factorization.
    """
    if kind in ("ldl", "lu_sym"):
        matrix = jnp.tril(matrix) + jnp.tril(matrix, -1).T
    if kind == "chol":
        lower = jnp.linalg.cholesky(matrix)
        return JaxFactor(kind, matrix, lower, jnp.zeros(0, dtype=matrix.dtype))
    return JaxFactor(kind, matrix, *_lu_factors(matrix))


def largest_step(x: jax.Array, dx: jax.Array) -> jax.Array:
    """Largest step ``a`` with ``x + a dx >= 0``: the minimum of ``-x / dx`` over the negative
    entries of ``dx``, or the largest float when there are none.

    Args:
        x (jax.Array): the point.
        dx (jax.Array): the direction, shape same as x.shape.

    Returns:
        jax.Array: the step, shape ().
    """
    largest = jnp.finfo(jnp.float64).max
    negative = dx < 0
    ratios = jnp.where(negative, -x / jnp.where(negative, dx, -1.0), largest)
    return jnp.min(ratios, initial=largest)
