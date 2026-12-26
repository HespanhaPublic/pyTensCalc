"""Construction, shapes, simplifications and numeric values of expressions."""

from __future__ import annotations

import numpy as np
import pytest
from helpers import check_gradient

import pytenscalc as tc

rng = np.random.default_rng(1)
VA = rng.normal(size=(4, 3))
VB = rng.normal(size=(3, 2))
VX = rng.normal(size=3)
VY = rng.normal(size=4)
VS = rng.normal(size=(3, 3))
VT = rng.normal(size=(2, 3, 4))

A = tc.variable("A", 4, 3)
B = tc.variable("B", 3, 2)
x = tc.variable("x", 3)
y = tc.variable("y", 4)
S = tc.variable("S", 3, 3)
T = tc.variable("T", 2, 3, 4)
s = tc.variable("s")
VALUES = {"A": VA, "B": VB, "x": VX, "y": VY, "S": VS, "T": VT, "s": np.array(0.7)}


def value(expression: tc.Expression) -> np.ndarray:
    return tc.evaluate(expression, VALUES)


# ----------------------------------------------------------------------
# identity, no global state
# ----------------------------------------------------------------------


def test_structural_identity() -> None:
    e1 = tc.sum_squares(A @ x - y)
    e2 = tc.sum_squares(tc.variable("A", 4, 3) @ tc.variable("x", 3) - tc.variable("y", 4))
    assert e1 is not e2
    assert e1.same_as(e2)
    assert e1.key == e2.key
    assert hash(e1) == hash(e2)
    assert not (A @ x).same_as(A @ tc.variable("z", 3))


def _shared_chain(levels: int) -> tc.Expression:
    """``e = sin(e) * e`` repeated: a graph of about ``3 levels`` nodes whose unfolded tree has
    about ``2**levels``."""
    e = tc.variable("x", 3)
    for _ in range(levels):
        e = tc.sin(e) * e
    return e


def test_structural_identity_of_shared_and_deep_graphs() -> None:
    """Two copies of a graph built apart compare in time proportional to their nodes, not to
    their unfolded trees (2**60 here), and without recursion (3000 levels)."""
    assert _shared_chain(60).same_as(_shared_chain(60))
    assert not _shared_chain(60).same_as(_shared_chain(59))
    deep = [tc.variable("x", 3), tc.variable("x", 3)]
    for _ in range(3000):
        deep = [tc.sin(e) + 1 for e in deep]
    assert deep[0] is not deep[1]
    assert deep[0].same_as(deep[1])


def test_variables_differ_by_shape() -> None:
    assert not tc.variable("v", 3).same_as(tc.variable("v", 4))


def test_hash_is_deterministic() -> None:
    # the hash must not depend on Python's randomized string hashing
    import subprocess
    import sys

    code = "import pytenscalc as tc; print(tc.sum_squares(tc.variable('x', 3)).structural_hash)"
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env={"PYTHONHASHSEED": str(seed)},
            check=True,
        ).stdout
        for seed in (1, 2)
    }
    assert len(outputs) == 1


def test_expression_has_no_truth_value() -> None:
    with pytest.raises(TypeError):
        bool(x)


# ----------------------------------------------------------------------
# constructors
# ----------------------------------------------------------------------


def test_constant_simplifies() -> None:
    assert tc.constant(np.zeros((2, 3))).kind == "zeros"
    assert tc.constant(np.ones(3)).kind == "ones"
    assert tc.constant(np.eye(3)).kind == "eye"
    c = tc.constant([[1.0, 2.0], [3.0, 4.0]])
    assert c.kind == "constant" and c.shape == (2, 2)
    np.testing.assert_array_equal(tc.evaluate(c), [[1, 2], [3, 4]])
    assert tc.constant(5).shape == ()


def test_constant_with_zeros_does_not_warn() -> None:
    """Constants with zeros do not warn when made: the block code generation warns, for those it
    takes as dense and that reach a factorization (tests/codegen/test_blocks.py)."""
    import warnings

    import scipy.sparse as sp

    with warnings.catch_warnings():
        warnings.simplefilter("error", tc.ConstantZerosWarning)
        tc.constant([[1.0, 0.0], [3.0, 4.0]])
        tc.constant(sp.csr_array(np.array([[2.0, 0.0], [0.0, 3.0]])))
        tc.constant([[1.0, 2.0], [3.0, 4.0]])
        tc.constant(np.zeros((2, 3)))
        tc.constant(np.eye(3))
        tc.constant(0.0)
        tc.constant(sp.csr_array(np.eye(3)))


def test_sparse_constant() -> None:
    """As TensCalc's ``Tconstant``, a constant keeps the sparse storage it is given."""
    import scipy.sparse

    array = np.array([[1.0, 0.0, 2.0], [0.0, 0.0, 3.0]])  # shape: (2, 3)
    c = tc.constant(scipy.sparse.csr_array(array))
    assert c.kind == "constant" and c.shape == (2, 3)
    assert scipy.sparse.issparse(c.parameters)
    np.testing.assert_array_equal(tc.evaluate(c), array)
    np.testing.assert_allclose(tc.evaluate(c @ x, VALUES), array @ VX)
    # the storage is part of the identity; the format of the sparse input is not
    assert c.same_as(tc.constant(scipy.sparse.csc_matrix(array)))
    assert not c.same_as(tc.constant(array))
    assert tc.constant(scipy.sparse.csr_array((2, 3))).kind == "zeros"
    assert tc.constant(scipy.sparse.eye_array(3)).kind == "eye"
    assert tc.constant(scipy.sparse.csr_array(np.ones((2, 2)))).kind == "ones"
    # another shape makes it dense
    assert not scipy.sparse.issparse(tc.constant(scipy.sparse.csr_array(array), (6,)).parameters)


def test_eye() -> None:
    assert tc.eye(3).shape == (3, 3)
    np.testing.assert_array_equal(tc.evaluate(tc.eye(2, 3, 2, 3)), np.eye(6).reshape(2, 3, 2, 3))
    with pytest.raises(ValueError):
        tc.eye(2, 3)
    assert tc.eye(()).kind == "ones"


def test_variable_name() -> None:
    with pytest.raises(ValueError):
        tc.variable("not valid")
    assert x.name == "x"


# ----------------------------------------------------------------------
# arithmetic
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "build, expected",
    [
        (lambda: A @ x, lambda: VA @ VX),
        (lambda: A @ B, lambda: VA @ VB),
        (lambda: y @ A, lambda: VY @ VA),
        (lambda: x @ x, lambda: VX @ VX),
        (lambda: s * A, lambda: 0.7 * VA),
        (lambda: A * 2, lambda: 2 * VA),
        (lambda: A * A, lambda: VA * VA),
        (lambda: A + 1, lambda: VA + 1),
        (lambda: 1 - A, lambda: 1 - VA),
        (lambda: A - A.T.T, lambda: np.zeros((4, 3))),
        (lambda: -A + 2 * A, lambda: VA),
        (lambda: A / 2, lambda: VA / 2),
        (lambda: 1 / (A * A + 1), lambda: 1 / (VA * VA + 1)),
        (lambda: (A * A + 1) / (A * A + 2), lambda: (VA * VA + 1) / (VA * VA + 2)),
        (lambda: s / x, lambda: 0.7 / VX),
        (lambda: A**2, lambda: VA**2),
        (lambda: (A * A + 1) ** 1.5, lambda: (VA * VA + 1) ** 1.5),
        (lambda: A.T @ A, lambda: VA.T @ VA),
        (lambda: VA @ x, lambda: VA @ VX),
        (lambda: x @ VA.T, lambda: VX @ VA.T),
        (lambda: VA + A, lambda: 2 * VA),
        (lambda: tc.matrix_power(S, 3), lambda: VS @ VS @ VS),
    ],
)
def test_arithmetic(build, expected) -> None:
    np.testing.assert_allclose(value(build()), expected(), atol=1e-12)


def test_no_broadcasting() -> None:
    with pytest.raises(ValueError):
        A + x
    with pytest.raises(ValueError):
        A * B


def test_plus_flattens_and_cancels_zeros() -> None:
    e = (A + 2 * A) - 3 * A + tc.zeros(4, 3)
    assert e.kind == "plus"
    assert all(op.kind != "plus" for op in e.operands)
    assert (A + tc.zeros(4, 3)) is A
    assert (A - A).kind == "zeros"  # (unlike TensCalc)
    assert (A + 2 * A - A).key == (2 * A).key
    assert (A + A - A) is A
    assert (A + A).kind == "plus"  # equal terms of the same sign stay


# ----------------------------------------------------------------------
# tprod
# ----------------------------------------------------------------------


def test_tprod_basic() -> None:
    np.testing.assert_allclose(value(tc.tprod(A, (1, -1), x, (-1,))), VA @ VX)
    np.testing.assert_allclose(value(tc.tprod(A, (2, 1))), VA.T)
    np.testing.assert_allclose(value(tc.tprod(S, (-1, -1))), np.trace(VS))
    np.testing.assert_allclose(value(tc.tprod(S, (1, 1))), np.diag(VS))
    np.testing.assert_allclose(
        value(tc.tprod(T, (-1, 1, -2), A, (-2, 2))), np.einsum("aib,bj->ij", VT, VA)
    )
    np.testing.assert_allclose(value(tc.tprod(x, (1,), y, (2,))), np.outer(VX, VY))


def test_tprod_errors() -> None:
    with pytest.raises(ValueError):
        tc.tprod(A, (1,))
    with pytest.raises(ValueError):
        tc.tprod(A, (1, -1), y, (-1,))  # lengths 3 and 4 for label -1
    with pytest.raises(ValueError):
        tc.tprod(A, (1, 3))  # label 2 missing


def test_einsum() -> None:
    np.testing.assert_allclose(value(tc.einsum("ij,j->i", A, x)), VA @ VX)
    np.testing.assert_allclose(value(tc.einsum("ii->", S)), np.trace(VS))


def test_tprod_simplifies_eye_and_zeros() -> None:
    assert tc.tprod(tc.eye(3), (1, -1), x, (-1,)) is x
    assert tc.tprod(tc.zeros(4, 3), (1, -1), x, (-1,)).kind == "zeros"
    e = tc.tprod(tc.eye(3), (1, 2), x, (2,))
    np.testing.assert_allclose(value(e), np.diag(VX))
    e = tc.tprod(A, (1, -1), tc.eye(3), (-1, -2), x, (-2,))
    np.testing.assert_allclose(value(e), VA @ VX)


def test_tprod_simplifies_ones() -> None:
    e = tc.tprod(tc.ones(3), (-1,), x, (-1,))
    np.testing.assert_allclose(value(e), np.sum(VX))
    e = tc.tprod(tc.ones(4), (1,), x, (2,))  # repmat
    np.testing.assert_allclose(value(e), np.outer(np.ones(4), VX))
    e = tc.tprod(tc.ones(3), (-1,), tc.ones(3), (-1,))  # TensCalc lost the factor 3 here
    np.testing.assert_allclose(value(e), 3.0)
    e = tc.tprod(tc.ones(5), (-1,), A, (1, 2))
    np.testing.assert_allclose(value(e), 5 * VA)


def test_tprod_of_one_tprod_merged() -> None:
    # the sum of a 3-D product is one matrix product (python-scipy built the 3-D tensor densely)
    outer = tc.tprod(A, (1, 3), A, (1, 2))  # shape: (4, 3, 3)
    e = outer.sum(0)  # shape: (3, 3)
    assert e.kind == "tprod"
    assert all(op.kind == "variable" for op in e.operands)
    assert e.parameters == (4,)
    np.testing.assert_allclose(value(e), VA.T @ VA)
    # a transpose and a diagonal of a product
    np.testing.assert_allclose(value(tc.tprod(A @ B, (2, 1))), (VA @ VB).T)
    square = tc.tprod(S, (1, -1), S, (-1, 2))  # shape: (3, 3)
    e = tc.tprod(square, (1, 1))  # shape: (3,)
    assert all(op.kind == "variable" for op in e.operands)
    np.testing.assert_allclose(value(e), np.diag(VS @ VS))
    # gradients through the merged product
    check_gradient(outer.sum(0).sum(), A, VALUES)
    check_gradient(tc.tprod(square, (-1, -1)), S, VALUES)


def test_tprod_transpose_absorbed() -> None:
    e = tc.tprod(A.T, (1, -1), y, (-1,))
    assert all(op.kind != "ctranspose" for op in e.operands)
    np.testing.assert_allclose(value(e), VA.T @ VY)


def test_tprod_unflatten() -> None:
    e = tc.tprod(x, (1,), A, (-1, 1), y, (-1,))
    np.testing.assert_allclose(value(e), VX * (VY @ VA))


def test_tprod_associate() -> None:
    inner = A @ x
    e = tc.tprod(inner, (-1,), y, (-1,), associate=True)
    assert all(op.kind != "tprod" for op in e.operands)
    np.testing.assert_allclose(value(e), VY @ VA @ VX)


# ----------------------------------------------------------------------
# reshaping and indexing
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "build, expected",
    [
        (lambda: A[1:3, :], lambda: VA[1:3, :]),
        (lambda: A[1, :], lambda: VA[1, :]),
        (lambda: A[:, 2], lambda: VA[:, 2]),
        (lambda: A[2, 1], lambda: VA[2, 1]),
        (lambda: A[[0, 0, 3], :], lambda: VA[[0, 0, 3], :]),
        (lambda: A[-1], lambda: VA[-1]),
        (lambda: x[np.array([True, False, True])], lambda: VX[[0, 2]]),
        (lambda: T[..., 1], lambda: VT[..., 1]),
        (lambda: A.reshape(2, 6), lambda: VA.reshape(2, 6)),
        (lambda: A.reshape(12).reshape(3, 4), lambda: VA.reshape(3, 4)),
        (lambda: tc.repmat(A, (2, 1)), lambda: np.tile(VA, (2, 1))),
        (lambda: tc.repmat(x, (1, 2)), lambda: np.tile(VX[:, None], (1, 2))),
        (lambda: tc.concatenate([A, A[:2]], 0), lambda: np.concatenate([VA, VA[:2]], 0)),
        (lambda: tc.hstack([A, y.reshape(4, 1)]), lambda: np.hstack([VA, VY[:, None]])),
        (lambda: tc.vstack([x, x]), lambda: np.vstack([VX, VX])),
        (lambda: tc.vstack([A, x[:4]]), lambda: np.vstack([VA, VX[:4]])),
        (lambda: tc.vstack([x[0], x[1]]), lambda: np.vstack([VX[0], VX[1]])),
        (lambda: tc.hstack([x, x]), lambda: np.hstack([VX, VX])),
        (lambda: tc.hstack([x[0], x]), lambda: np.hstack([VX[0], VX])),
        (lambda: tc.tile(x, (2, 1)), lambda: np.tile(VX, (2, 1))),
        (lambda: tc.tile(x, 2), lambda: np.tile(VX, 2)),
        (lambda: tc.tile(A, 2), lambda: np.tile(VA, 2)),
        (lambda: tc.tile(A, (2, 1, 2)), lambda: np.tile(VA, (2, 1, 2))),
        (lambda: tc.reshape(A, 12), lambda: VA.reshape(12)),
        (lambda: tc.diag(x), lambda: np.diag(VX)),
        (lambda: tc.diag(x, 1), lambda: np.diag(VX, 1)),
        (lambda: tc.diag(x, -2), lambda: np.diag(VX, -2)),
        (lambda: tc.diag(S), lambda: np.diag(VS)),
        (lambda: tc.trace(S), lambda: np.trace(VS)),
        (lambda: tc.transpose(T, (2, 0, 1)), lambda: np.transpose(VT, (2, 0, 1))),
        (lambda: tc.transpose(T, (1, 2, 0)), lambda: np.transpose(VT, (1, 2, 0))),
        (lambda: tc.sum(A), lambda: np.sum(VA)),
        (lambda: tc.sum(A, 0), lambda: np.sum(VA, 0)),
        (lambda: tc.sum(T, (0, 2)), lambda: np.sum(VT, (0, 2))),
        (lambda: tc.subsasgn(A, (1, slice(None)), x), lambda: _assign(VA, (1, slice(None)), VX)),
        (lambda: tc.subsasgn(A, (slice(1, 3), 0), 5.0), lambda: _assign(VA, (slice(1, 3), 0), 5)),
        (
            lambda: tc.vec2tensor(x, (2, 2), [[0, 0], [1, 1], [0, 1]]),
            lambda: np.array([[VX[0], VX[2]], [0, VX[1]]]),
        ),
    ],
)
def test_shapes_and_indexing(build, expected) -> None:
    e = build()
    v = expected()
    assert e.shape == np.shape(v)
    np.testing.assert_allclose(value(e), v, atol=1e-12)


REDUCTIONS = [
    (tc.tensor_sum, np.sum),
    (tc.tensor_max, np.max),
    (tc.tensor_min, np.min),
    (tc.tensor_all, np.all),
    (tc.tensor_any, np.any),
]


@pytest.mark.parametrize("reduction, numpy_reduction", REDUCTIONS)
@pytest.mark.parametrize("axis", [-1, -3, (0, -1), (-1, 0), (2, -2), None])
def test_reduction_axes(reduction, numpy_reduction, axis) -> None:
    """Negative axes count from the end, as in numpy, for every reduction."""
    e = reduction(T, axis)
    v = numpy_reduction(VT, axis=axis)
    assert e.shape == np.shape(v)
    np.testing.assert_allclose(value(e), v, atol=1e-12)


@pytest.mark.parametrize("reduction, numpy_reduction", REDUCTIONS)
@pytest.mark.parametrize("axis", [3, -4, (0, 0), (1, -2)])
def test_reduction_axes_errors(reduction, numpy_reduction, axis) -> None:
    """An axis out of range or repeated is an error (numpy raises one too)."""
    with pytest.raises(ValueError):
        reduction(T, axis)
    with pytest.raises((ValueError, np.exceptions.AxisError)):
        numpy_reduction(VT, axis=axis)


def _assign(array: np.ndarray, index: tuple, new: object) -> np.ndarray:
    result = array.copy()
    result[index] = new
    return result


def test_reshape_simplifications() -> None:
    assert A.reshape(4, 3) is A
    assert tc.zeros(2, 3).reshape(6).kind == "zeros"
    assert A.reshape(12).reshape(2, 6).operands[0] is A


def test_transpose_simplifications() -> None:
    assert A.T.T is A
    assert x.T is x
    assert tc.eye(3).T.kind == "eye"


# ----------------------------------------------------------------------
# componentwise, reductions, norms, linear algebra
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, numpy_function",
    [
        ("exp", np.exp),
        ("sin", np.sin),
        ("cos", np.cos),
        ("tan", np.tan),
        ("atan", np.arctan),
        ("square", np.square),
        ("cube", lambda v: v**3),
        ("abs", np.abs),
        ("sign", np.sign),
        ("round", np.round),
        ("ceil", np.ceil),
        ("floor", np.floor),
        ("relu", lambda v: np.maximum(v, 0)),
        ("softplus", lambda v: np.log1p(np.exp(v))),
        ("heaviside", lambda v: np.heaviside(v, 0.5)),
        ("normpdf", lambda v: np.exp(-(v**2) / 2) / np.sqrt(2 * np.pi)),
    ],
)
def test_componentwise_values(name, numpy_function) -> None:
    f = getattr(tc, name)
    np.testing.assert_allclose(value(f(A)), numpy_function(VA), atol=1e-12)


def test_positive_componentwise_values() -> None:
    P = A * A + 1
    VP = VA * VA + 1
    np.testing.assert_allclose(value(tc.log(P)), np.log(VP))
    np.testing.assert_allclose(value(tc.sqrt(P)), np.sqrt(VP))


def test_where() -> None:
    np.testing.assert_array_equal(value(tc.where(tc.sum(x), A, 2.0)), VA)
    np.testing.assert_array_equal(value(tc.where(0.0, A, 2.0)), np.full(VA.shape, 2.0))
    # the one not chosen counts as 0, also when it is NaN
    with np.errstate(invalid="ignore"):
        np.testing.assert_array_equal(value(tc.where(1.0, x, tc.log(-x * x))), VX)
        np.testing.assert_array_equal(value(tc.where(0.0, tc.log(-x * x))), 0 * VX)
    with pytest.raises(ValueError, match="scalar"):
        tc.where(x, x, x)
    with pytest.raises(ValueError):
        tc.where(1.0, x, A)


def test_reductions_and_norms() -> None:
    np.testing.assert_allclose(value(tc.max(A, 0)), VA.max(0))
    np.testing.assert_allclose(value(tc.min(A)), VA.min())
    np.testing.assert_allclose(value(tc.maximum(A, 0.1)), np.maximum(VA, 0.1))
    np.testing.assert_allclose(value(tc.minimum(A, A.T.T * 2)), np.minimum(VA, 2 * VA))
    np.testing.assert_allclose(value(tc.sum_squares(A)), np.sum(VA**2))
    np.testing.assert_allclose(value(tc.sum_squares(x, S)), VX @ VS @ VX)
    assert tc.sum_squares(A).same_as(tc.sum_squares(A))  # CVXPY's name, the same expression
    np.testing.assert_allclose(value(tc.norm(x)), np.linalg.norm(VX))
    np.testing.assert_allclose(value(tc.norm(x, 1)), np.linalg.norm(VX, 1))
    np.testing.assert_allclose(value(tc.norm(x, np.inf)), np.linalg.norm(VX, np.inf))
    np.testing.assert_allclose(value(tc.norm(A, 1)), np.linalg.norm(VA, 1))
    np.testing.assert_allclose(value(tc.norm(A, np.inf)), np.linalg.norm(VA, np.inf))
    np.testing.assert_allclose(value(tc.norm(A, "fro")), np.linalg.norm(VA))
    np.testing.assert_allclose(value(tc.norm(x, 3)), np.linalg.norm(VX, 3))
    np.testing.assert_allclose(value(tc.norm1(A)), np.abs(VA).sum())
    np.testing.assert_allclose(value(tc.norminf(A)), np.abs(VA).max())


def test_quad_over_lin() -> None:
    np.testing.assert_allclose(value(tc.quad_over_lin(A, x[0])), np.sum(VA**2) / VX[0])
    rows = np.sum(VA**2, axis=1)
    np.testing.assert_allclose(value(tc.quad_over_lin(A, 2.0, axis=1)), rows / 2)
    below = 1 + tc.sum(A, 1) ** 2
    expected = rows / (1 + VA.sum(axis=1) ** 2)
    np.testing.assert_allclose(value(tc.quad_over_lin(A, below, axis=1)), expected)
    with pytest.raises(ValueError, match="scalar or have the shape"):
        tc.quad_over_lin(A, below)


def test_linear_algebra() -> None:
    M = S @ S.T + 3 * tc.eye(3)
    VM = VS @ VS.T + 3 * np.eye(3)
    for factor in (tc.lu(M), tc.ldl(M), tc.lu_sym(M)):
        np.testing.assert_allclose(value(tc.solve(factor, x)), np.linalg.solve(VM, VX))
        np.testing.assert_allclose(value(tc.solve(factor, B)), np.linalg.solve(VM, VB))
        np.testing.assert_allclose(value(tc.inv(factor)), np.linalg.inv(VM))
        np.testing.assert_allclose(value(tc.det(factor)), np.linalg.det(VM))
        np.testing.assert_allclose(value(tc.logdet(factor)), np.log(np.linalg.det(VM)))
        np.testing.assert_allclose(value(tc.traceinv(factor)), np.trace(np.linalg.inv(VM)))
    np.testing.assert_allclose(value(tc.solve(M, x)), np.linalg.solve(VM, VX))
    L = value(tc.ldl_l(tc.ldl(M)))
    D = value(tc.ldl_d(tc.ldl(M)))
    np.testing.assert_allclose(L @ np.diag(D) @ L.T, VM, atol=1e-12)
    Lu = value(tc.lu_l(tc.lu(M)))
    U = value(tc.lu_u(tc.lu(M)))
    np.testing.assert_allclose(Lu @ U, VM, atol=1e-12)
    np.testing.assert_allclose(value(tc.lu_d(tc.lu(M))), np.diag(U))


def test_ldl_uses_lower_triangle() -> None:
    np.testing.assert_allclose(
        value(
            tc.solve(tc.ldl(S @ S.T + 3 * tc.eye(3) + tc.constant(np.triu(np.ones((3, 3)), 1))), x)
        ),
        np.linalg.solve(VS @ VS.T + 3 * np.eye(3), VX),
    )


def test_factorization_required() -> None:
    with pytest.raises(TypeError):
        tc.det(S)


def test_constraints() -> None:
    c = x >= 1
    assert c.kind == "ispositive"
    np.testing.assert_allclose(value(c), VX - 1)
    c = x <= 1
    np.testing.assert_allclose(value(c), 1 - VX)
    c = A @ x == y
    assert c.kind == "iszero"
    np.testing.assert_allclose(value(c), VA @ VX - VY)


def test_clp() -> None:
    xv = np.array([1.0, 2.0, 3.0])
    dx = np.array([-1.0, 1.0, -6.0])
    e = tc.largest_step(tc.constant(xv), tc.constant(dx))
    np.testing.assert_allclose(tc.evaluate(e), 0.5)


def test_display() -> None:
    text = str(tc.sum_squares(A @ x - y))
    assert "sum_squares" in text and "A[4,3]" in text


def test_iteration() -> None:
    """Iterating goes over the first dimension, as numpy; a scalar cannot be iterated."""
    rows = list(A)
    assert len(rows) == 4
    np.testing.assert_array_equal(tc.evaluate(rows[2], VALUES), VA[2])
    with pytest.raises(TypeError):
        list(x[0])


def test_stack_errors() -> None:
    """Stacking tensors with different numbers of dimensions is an error, as in numpy."""
    with pytest.raises(ValueError):
        tc.hstack([x, A])
    with pytest.raises(ValueError):
        tc.vstack([A, T])


def test_register_template_parentheses() -> None:
    """A string template gets its argument in parentheses."""
    tc.register("example_square", np.square, "{x} * {x}")
    assert (
        tc.symbolic.componentwise.function("example_square").c_template("a + b")
        == "(a + b) * (a + b)"
    )


def test_evaluate_full_contraction_of_objects() -> None:
    """A full contraction of arrays of objects (other tools' symbols, here fractions) evaluates
    to a 0-d array, as with numbers, not to the bare object."""
    from fractions import Fraction

    u = tc.variable("u", 3)
    w = tc.variable("w", 3)
    values = {
        "u": np.array([Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)], dtype=object),
        "w": np.array([Fraction(2), Fraction(3), Fraction(6)], dtype=object),
    }
    value = tc.evaluate(u @ w, values)
    assert isinstance(value, np.ndarray)
    assert value.shape == ()
    assert value[()] == Fraction(3)
