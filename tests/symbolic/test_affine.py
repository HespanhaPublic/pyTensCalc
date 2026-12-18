"""Affine blocks in the index lists of ``subsref`` and ``vec2tensor`` (step 1 of
the developer notes, "The backend c-blocks"): normal forms, values, cost independent of the sizes."""

from __future__ import annotations

import time

import numpy as np
import pytest

import pytenscalc as tc
from pytenscalc.symbolic.affine import (
    AffineBlock,
    complement,
    expand_index,
    expand_subscripts,
    find_block,
    index_set,
)

rng = np.random.default_rng(3)
VA = rng.normal(size=(6, 7))
VT = rng.normal(size=(4, 5, 6))
VX = rng.normal(size=9)
A = tc.variable("A", 6, 7)
T = tc.variable("T", 4, 5, 6)
x = tc.variable("x", 9)
VALUES = {"A": VA, "T": VT, "x": VX}


def value(expression: tc.Expression) -> np.ndarray:
    return tc.evaluate(expression, VALUES)


# ----------------------------------------------------------------------
# blocks and their normal form
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "values",
    [
        [],
        [4],
        [2, 5, 8],
        [3, 3, 3, 3],
        [0, 1, 2, 0, 1, 2],  # repmat
        [0, 2, 1, 3],
        [5, 4, 3, 2],
        [0, 1, 4, 5, 8, 9, 12, 13],  # pairs at a stride
        [0, 1, 1, 2],
    ],
)
def test_find_block_lists_its_points(values: list[int]) -> None:
    points = np.array(values, dtype=np.int64).reshape(-1, 1)
    block = find_block(points)
    assert block is not None
    assert block.subscripts()[0].tolist() == values
    assert block == block.normalized()


@pytest.mark.parametrize("values", [[0, 1, 3], [0, 1, 2, 4, 5], [1, 0, 0, 2]])
def test_find_block_rejects_irregular_lists(values: list[int]) -> None:
    assert find_block(np.array(values).reshape(-1, 1)) is None


@pytest.mark.parametrize(
    "block",
    [
        AffineBlock((2,), ((3,), (1,)), (4, 3)),
        AffineBlock((0,), ((1,), (0,), (10,)), (3, 2, 2)),
        AffineBlock((1, 2), ((1, 1), (0, 1)), (3, 4)),
        AffineBlock((0, 0), ((0, 1), (1, 0)), (3, 1)),
        AffineBlock((0,), ((2,), (4,)), (2, 3)),  # one run of 6, as two coordinates
    ],
)
def test_normal_form_matches_the_list(block: AffineBlock) -> None:
    """A block and the explicit list of its entries have the same normal form."""
    found = find_block(block.subscripts().T)
    assert found == block.normalized()
    assert np.array_equal(found.subscripts(), block.subscripts())


def test_product_is_row_major() -> None:
    axes = [AffineBlock.run(1, 2, 3), AffineBlock.run(4, 1, 2)]
    grids = np.meshgrid(*[a.subscripts()[0] for a in axes], indexing="ij")
    expected = np.stack([g.ravel() for g in grids])
    assert np.array_equal(AffineBlock.product(axes).subscripts(), expected)


@pytest.mark.parametrize("block", [AffineBlock.run(2, 3, 4), AffineBlock.run(9, -2, 4)])
def test_complement(block: AffineBlock) -> None:
    n = 12
    pieces = complement(block, n)
    assert pieces is not None
    listed = np.concatenate([p.subscripts()[0] for p in pieces])
    expected = sorted(set(range(n)) - set(block.subscripts()[0].tolist()))
    assert sorted(listed.tolist()) == expected


def test_index_set_checks_the_range() -> None:
    with pytest.raises(IndexError):
        index_set(AffineBlock.run(2, 3, 4), 10)
    with pytest.raises(IndexError):
        index_set([0, 10], 10)
    assert index_set(range(2, 11, 3), 11) == AffineBlock.run(2, 3, 3)


# ----------------------------------------------------------------------
# equal subscripts give the same node
# ----------------------------------------------------------------------


def test_slice_range_and_list_give_the_same_node() -> None:
    by_slice = A[1:5, 2]
    by_range = tc.reshape(tc.subsref(A, [range(1, 5), range(2, 3)]), (4,))
    by_list = A[[1, 2, 3, 4], 2]
    by_block = tc.reshape(tc.subsref(A, [AffineBlock.run(1, 1, 4), [2]]), (4,))
    assert by_slice.same_as(by_range)
    assert by_slice.same_as(by_list)
    assert by_slice.same_as(by_block)
    assert not by_slice.same_as(A[1:5:2, 2])


def test_vec2tensor_list_and_block_give_the_same_node() -> None:
    by_list = tc.vec2tensor(x, (11, 11), [[i + 2, i] for i in range(9)])
    assert by_list.same_as(tc.diag(x, -2))
    stored = by_list.parameters[2]
    assert stored == (AffineBlock((2, 0), ((1, 1),), (9,)),)


def test_irregular_lists_stay_lists() -> None:
    e = A[[0, 1, 3], :]
    assert e.parameters[0] == (0, 1, 3)
    assert isinstance(e.parameters[1], AffineBlock)


# ----------------------------------------------------------------------
# values
# ----------------------------------------------------------------------


def _assign(array: np.ndarray, index, new) -> np.ndarray:
    result = array.copy()
    result[index] = new
    return result


@pytest.mark.parametrize(
    "index",
    [
        (slice(1, 4), slice(2, 7, 2)),
        (slice(None, None, -1), 3),
        (2, slice(None)),
        (slice(5, 0, -2), slice(1, 2)),
        ([0, 2, 3], slice(1, 3)),  # irregular: listed entries
    ],
)
def test_subsasgn_values(index) -> None:
    shape = VA[index].shape
    new = rng.normal(size=shape)
    e = tc.subsasgn(A, index, tc.constant(new))
    expected = _assign(VA, index, new)
    assert np.allclose(value(e), expected)
    # a block of a zero tensor stores no kept entries
    z = tc.subsasgn(tc.zeros(6, 7), index, tc.constant(new))
    assert np.allclose(value(z), _assign(np.zeros((6, 7)), index, new))


def test_subsasgn_three_dimensions() -> None:
    index = (slice(1, 3), slice(0, 5, 2), 4)
    new = rng.normal(size=VT[index].shape)
    e = tc.subsasgn(T, index, tc.constant(new))
    assert np.allclose(value(e), _assign(VT, index, new))
    assert all(isinstance(b, AffineBlock) for b in e.parameters[2])


def test_repmat_and_grow_scalar_values() -> None:
    assert np.allclose(value(tc.repmat(A, (2, 3))), np.tile(VA, (2, 3)))
    assert isinstance(tc.repmat(A, (2, 3)).parameters[0], AffineBlock)
    s = tc.subsasgn(A, (slice(1, 4), slice(None)), 2.5)
    assert np.allclose(value(s), _assign(VA, (slice(1, 4), slice(None)), 2.5))


@pytest.mark.parametrize("k", [-3, 0, 2])
def test_diag_values(k: int) -> None:
    assert np.allclose(value(tc.diag(x, k)), np.diag(VX, k))


def test_expand_helpers() -> None:
    assert expand_index((3, 1, 2)).tolist() == [3, 1, 2]
    assert expand_index(AffineBlock.run(1, 2, 3)).tolist() == [1, 3, 5]
    blocks = (AffineBlock.run(0, 1, 2), AffineBlock.run(5, -1, 2))
    assert expand_subscripts(blocks, 1).ravel().tolist() == [0, 1, 5, 4]


# ----------------------------------------------------------------------
# cost independent of the sizes
# ----------------------------------------------------------------------


def test_building_does_not_grow_with_the_sizes() -> None:
    """The constructors pytenscalc calls itself store blocks: same parameters up to the sizes,
    built in about the same time at 10,000 times the sizes."""
    times = []
    for n in (100, 1_000_000):
        v = tc.variable("v", n)
        M = tc.variable("M", n, 50)
        start = time.perf_counter()
        expressions = [
            tc.diag(v),
            v[1 : n - 1],
            tc.repmat(v, (1, 3)),
            tc.subsasgn(M, (slice(1, n - 1), slice(None)), M[1 : n - 1, :] * 2),
            tc.subsasgn(tc.zeros(n, n), (slice(None), slice(None)), tc.diag(v)),
        ]
        times.append(time.perf_counter() - start)
        for e in expressions:
            assert len(repr(e.parameters)) < 1000
    assert times[1] < 10 * times[0] + 0.05
