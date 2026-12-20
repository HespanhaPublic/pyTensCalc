"""Symbolic layer (port of TensCalc's ``@Tcalculus``): tensor-valued expressions as graphs.

- ``node.py``: the :class:`Expression` node, its structural hash and its operators;
- ``constructors.py``: variables, constants, zeros, ones, identity tensors;
- ``structured.py``: structured matrices (symmetric, diagonal, Toeplitz, ...) from dense variables;
- ``shaping.py``: reshaping, indexing, concatenation, permutation of dimensions;
- ``arithmetic.py``: sums, products, divisions, powers, reductions, norms;
- ``tprod.py``: the tensor product ``tprod`` and its simplifications, ``einsum``;
- ``componentwise.py``: registry of entry-by-entry functions;
- ``linalg.py``: linear solves and factorizations (LDL, LU), determinants, inverses;
- ``constraints.py``: ``==``, ``>=``, ``<=`` and matrix inequalities;
- ``gradient.py``, ``substitute.py``: derivatives and substitution;
- ``slices.py``: functions of overlapping slices computed once (before code generation);
- ``evaluate.py``: numpy reference interpreter (the test oracle); ``display.py``: text form.

The public functions are re-exported by :mod:`pytenscalc`.
"""

# node must be imported first: it imports the modules that implement its operators once the
# Expression class exists, and those modules import Expression
from . import node  # noqa: F401
