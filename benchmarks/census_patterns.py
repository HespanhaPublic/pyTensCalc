"""Census of the sparsity patterns of the computation graphs (for the patterned
sparsification of ``c-blocks``).

For each problem it captures the solver's computation (``Computation``), scalarizes it as
``scalarize`` does, recording which node creates each instruction, and splits each node's
structural nonzeros into affine blocks: a block maps an integer box ``0 <= k_i < n_i`` to
subscripts ``start + sum_i k_i step_i``. The split is greedy, on the nonzeros sorted in row-major
order: first runs of entries whose subscripts advance by a constant step, then runs of consecutive
blocks of equal counts and steps whose starts advance by a constant step, and so on until nothing
merges. Each block of the pattern is therefore a contiguous range of the node's sorted nonzeros.

Each block gets a class from its steps (``step`` is a vector of subscripts):

- ``single``: one entry;
- ``dense``: every step is a unit step along one axis (a sub-box);
- ``strided``: steps along one axis each, some longer than 1;
- ``diagonal``: one step that moves two or more subscripts (diagonals, offset diagonals);
- ``band``: two steps, one of which moves two or more subscripts, all by at most 1 (a band, as
  rows or as parallel diagonals);
- ``repeated``: other blocks with a step that moves two or more subscripts (block-diagonal or
  block-banded repetitions of smaller blocks, among others).

and the block's instructions *could form a loop* when the node creates all of them (they are not
its operands' instructions, which the node only aliases), they have the same type and parameters,
and each operand is either the same instruction for the whole block or, for the whole block, an
entry of one node at subscripts affine in the block's coordinates. The reasons of the other blocks
are counted. Instructions that a node creates but that are not among its nonzeros (the inner
updates of a factorization, the zeros loaded by ``largest_step``) are ``internal``: they belong to no block.

It also measures the sum-of-blocks representation (:func:`sum_census`): each node's pattern as a
list of affine terms that may overlap, carried through the linear nodes and split into disjoint
blocks where a node is not linear, with three policies (``SUM_POLICIES``).

The problems: the benchmarks of ``bench_pytenscalc.py``, the examples (on ``python-scipy`` instead
of ``c``, so that nothing is compiled; ``slseq.py`` reduced to sizes that can be scalarized, and
``mpc_unicycle.py`` as the benchmark), and the problems of the solver tests (their
``python-scipy`` variants; the same computation is counted once).

Run from the repository root::

    uv run python benchmarks/census_patterns.py OUTPUT_FOLDER [--quick]

It prints a summary and writes ``OUTPUT_FOLDER/census_patterns.json``, with the totals of each
computation by node kind and by block class, and the nodes with their blocks. ``--quick`` leaves out
the examples, the solver tests and ``l1l2_1000``.
"""

from __future__ import annotations

import contextlib
import heapq
import importlib
import itertools
import json
import math
import os
import runpy
import sys
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

import pytenscalc as tc
from pytenscalc.codegen.core.computation import Computation
from pytenscalc.codegen.core.scalarization import (
    _ALIAS_KINDS,
    Scalarization,
    Sparsity,
    _scalarize_node,
)
from pytenscalc.symbolic.node import ExpressionKey

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import bench_pytenscalc as bench

# the module (the package's attribute ``optimize`` is the function)
optimize_module = importlib.import_module("pytenscalc.solvers.optimize_solver")

# the loop threshold of the C backend (c_min_instructions_for_loop)
MIN_LOOP = 8
# the kinds that the first milestone leaves scalar (the scalar LDL is kept)
FACTORIZATION_KINDS = frozenset(
    {"ldl", "lu", "lu_sym", "solve", "mrdivide", "inv", "det", "logdet", "traceinv"}
)
CLASSES = ("single", "dense", "strided", "diagonal", "band", "repeated")
# the sum of blocks: the kinds whose terms are carried to the node (linear in every operand, or in
# the first for rdivide); a node whose list would pass SUM_CAP terms is split into disjoint blocks
LINEAR_UNARY_KINDS = frozenset({"reshape", "ctranspose", "subsref", "vec2tensor"}) | _ALIAS_KINDS
SUM_KINDS = LINEAR_UNARY_KINDS | {"plus", "cat", "tprod", "rdivide"}
SUM_CAP = 4096
# lazy: split only at nonlinear nodes; coalesced: also merge parallel terms (same steps) at each
# node; hybrid: coalesced, and a node takes its disjoint blocks when they are fewer
SUM_POLICIES = ("lazy", "coalesced", "hybrid")
# the examples run under the capture (mpc_unicycle.py is the benchmark; slseq.py is declared below)
EXAMPLES = (
    "dist2convex.py",
    "l1l2estimationCS.py",
    "minmaxTest.py",
    "mls.py",
    "robustRegressL1.py",
    "sls.py",
    "TCgames.py",
)
SOLVER_TESTS = (
    "tests/solvers/test_optimize.py",
    "tests/solvers/test_equilibrium.py",
    "tests/solvers/test_minmax.py",
    "tests/solvers/test_examples.py",
    "tests/solvers/test_parameters.py",
)


@dataclass
class Captured:
    """A computation captured from a solver generator.

    Attributes:
        source (str): where it comes from (benchmark, example or test).
        classname (str): the solver's class name.
        variant (str): ``optimize``, ``equilibrium`` or ``minmax``.
        code (Computation): the computation.
    """

    source: str
    classname: str
    variant: str
    code: Computation


@dataclass
class Block:
    """An affine block of a node's nonzeros: the nonzeros at the given positions (of the sorted
    nonzeros), at subscripts ``start + sum_i k_i steps[i]``, ``0 <= k_i < counts[i]``, listed in
    box order (the first coordinate the fastest).

    Attributes:
        positions (np.ndarray): positions of the nonzeros, in box order; shape: (prod(counts),).
        start (tuple[int, ...]): subscripts of the first entry.
        steps (tuple[tuple[int, ...], ...]): step of each coordinate, innermost first.
        counts (tuple[int, ...]): count of each coordinate, innermost first.
    """

    positions: np.ndarray
    start: tuple[int, ...]
    steps: tuple[tuple[int, ...], ...] = ()
    counts: tuple[int, ...] = ()

    @property
    def size(self) -> int:
        """int: number of entries."""
        return len(self.positions)


@dataclass
class Totals:
    """Counts of one group of nodes (a node kind) or of blocks (a class).

    Attributes:
        nodes (int): nodes.
        nonzeros (int): structural nonzeros.
        blocks (int): blocks.
        blocks_8 (int): blocks of at least ``MIN_LOOP`` entries.
        instructions (int): instructions the nodes create, ``internal`` ones included.
        internal (int): instructions the nodes create that are not among their nonzeros.
        operands (int): operands of those instructions.
        instruction_blocks (int): instruction blocks.
        repeats (int): nonzeros that repeat an instruction already listed for the node.
        loop (int): instructions in instruction blocks of at least 2 entries that could form a
            loop.
        refined (int): of ``loop_8``, the instructions in pieces of blocks whose operands were not
            affine (:func:`refine`).
        pieces (int): those pieces.
        loop_8 (int): same, in blocks of at least ``MIN_LOOP`` entries.
        loop_operands_8 (int): operands of the instructions of ``loop_8``.
    """

    nodes: int = 0
    nonzeros: int = 0
    blocks: int = 0
    blocks_8: int = 0
    instruction_blocks: int = 0
    repeats: int = 0
    instructions: int = 0
    internal: int = 0
    operands: int = 0
    loop: int = 0
    loop_8: int = 0
    refined: int = 0
    pieces: int = 0
    loop_operands_8: int = 0


@dataclass
class SumTotals:
    """Counts of the sum-of-blocks representation for one node kind (:func:`sum_terms`).

    Attributes:
        nodes (int): nodes with nonzeros.
        nonzeros (int): their structural nonzeros.
        blocks (int): their disjoint pattern blocks (:func:`split`).
        terms (int): their terms in the sum of blocks.
        stored (int): entries of those terms (``nonzeros`` plus the overlap).
        fewer (int): nodes with fewer terms than disjoint blocks.
        more (int): nodes with more terms than disjoint blocks.
        absorbed (int): terms added into a larger term that contains them.
        capped (int): nodes whose list would pass ``SUM_CAP`` terms (split into disjoint blocks).
        switched (int): with the hybrid policy, linear nodes split into disjoint blocks because
            their sums had more terms.
        coalesced (int): terms merged with parallel terms (coalesced and hybrid policies).
        coalesced_overlap (int): overlapping entries of those terms (additions done there), and of
            the nodes switched by the hybrid policy.
        flattened (int): nodes that use an operand with overlapping terms in a nonlinear way, so
            that the operand must first be split into disjoint blocks.
        flattened_overlap (int): overlapping entries of those operands (additions done there).
    """

    nodes: int = 0
    nonzeros: int = 0
    blocks: int = 0
    terms: int = 0
    stored: int = 0
    fewer: int = 0
    more: int = 0
    absorbed: int = 0
    capped: int = 0
    switched: int = 0
    coalesced: int = 0
    coalesced_overlap: int = 0
    flattened: int = 0
    flattened_overlap: int = 0


@dataclass
class Census:
    """The census of one computation.

    Attributes:
        source (str): where it comes from.
        classname (str): the solver's class name.
        variant (str): the solver variant.
        nodes (int): nodes of the graph.
        instructions (int): instructions.
        operands (int): operands of all instructions.
        seconds (float): time of the census.
        by_kind (dict[str, Totals]): totals by node kind.
        by_class (dict[str, Totals]): totals of the pattern blocks by class (nodes count the
            nodes with such blocks; instructions are those the nodes create in such blocks).
        by_instruction_class (dict[str, Totals]): totals of the instruction blocks by class.
        failures (Counter): why blocks of at least 2 created instructions cannot form a loop, in
            instructions, by node kind and reason.
        sums (dict[str, dict[str, SumTotals]]): the sum-of-blocks representation, by policy
            (``SUM_POLICIES``) and node kind.
        node_list (list[dict[str, Any]]): each node with nonzeros: kind, shape, nonzeros,
            instructions it creates, and its blocks of at least 2 entries.
    """

    source: str
    classname: str
    variant: str
    nodes: int = 0
    instructions: int = 0
    operands: int = 0
    seconds: float = 0.0
    by_kind: dict[str, Totals] = field(default_factory=lambda: defaultdict(Totals))
    by_class: dict[str, Totals] = field(default_factory=lambda: defaultdict(Totals))
    by_instruction_class: dict[str, Totals] = field(default_factory=lambda: defaultdict(Totals))
    failures: Counter = field(default_factory=Counter)
    sums: dict[str, dict[str, SumTotals]] = field(
        default_factory=lambda: {policy: defaultdict(SumTotals) for policy in SUM_POLICIES}
    )
    node_list: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------------------------
# Capture of the computations
# ---------------------------------------------------------------------------------------------


@contextlib.contextmanager
def capture(
    captured: list[Captured], source: Callable[[], str], replace_c: bool, stop: bool
) -> Iterator[None]:
    """Record the computation of every solver generated inside the block.

    Generation goes through ``optimize.write_code``, whatever the variant; a fresh cache folder
    makes sure it runs.

    Args:
        captured (list[Captured]): where the computations go.
        source (Callable[[], str]): the source to record, read at each capture.
        replace_c (bool): generate ``python-scipy`` code instead of C code, so that nothing is
            compiled (the solver then runs in the Python loop).
        stop (bool): raise :class:`_Stop` after the capture, instead of generating the code.
    """
    write_code = optimize_module.write_code
    load_code = optimize_module.load_code

    def recording_write_code(code, backend, classname, folder, variant, *args, **kwargs):
        captured.append(Captured(source(), classname, variant, code))
        if stop:
            raise _Stop()
        if replace_c and backend == "c":
            backend = "python-scipy"
        return write_code(code, backend, classname, folder, variant, *args, **kwargs)

    def replacing_load_code(folder, backend, classname, variant, options):
        if replace_c and backend == "c":
            backend = "python-scipy"
        return load_code(folder, backend, classname, variant, options)

    previous_cache = os.environ.get("PYTENSCALC_CACHE")
    with tempfile.TemporaryDirectory() as cache:
        os.environ["PYTENSCALC_CACHE"] = cache
        optimize_module.write_code = recording_write_code
        optimize_module.load_code = replacing_load_code
        try:
            yield
        finally:
            optimize_module.write_code = write_code
            optimize_module.load_code = load_code
            if previous_cache is None:
                os.environ.pop("PYTENSCALC_CACHE", None)
            else:
                os.environ["PYTENSCALC_CACHE"] = previous_cache


class _Stop(Exception):
    """Raised by the capture instead of generating code."""


def capture_benchmarks(quick: bool) -> list[Captured]:
    """The computations of the benchmarks.

    Args:
        quick (bool): leave out ``l1l2_1000``.

    Returns:
        list[Captured]: the computations.
    """
    problems = [
        bench.sls_box(400, 32),
        bench.l2_smoothing(200),
        bench.l1l2_smoothing(200),
        bench.mpc_unicycle_problem(200),
    ]
    if not quick:
        problems.append(bench.l1l2_smoothing(1000))
    captured: list[Captured] = []
    with tempfile.TemporaryDirectory() as folder:
        for problem in problems:
            with (
                capture(captured, lambda: "benchmark", replace_c=False, stop=True),
                contextlib.suppress(_Stop),
            ):
                problem.build("python", Path(folder))
    return captured


def slseq_reduced(N: int = 400, n: int = 32, m: int = 8) -> list[Captured]:
    """The four solvers of ``examples/slseq.py``, with ``A`` of size ``N`` by ``n`` and ``m``
    equalities (10000, 800 and 40 in the example, which cannot be scalarized).

    Args:
        N (int): rows of ``A``.
        n (int): size of ``x``.
        m (int): number of equalities.

    Returns:
        list[Captured]: the computations.
    """
    A = tc.variable("A", N, n)
    b = tc.variable("b", N)
    C = tc.variable("C", m, n)
    d = tc.variable("d", m)
    x = tc.variable("x", n)
    eq = C @ x - d
    J = tc.sum_squares(A @ x - b)
    cases = {
        "slseq_unconstrained": ([], [A, b]),
        "slseq_equalities": ([eq == 0], [A, b, C, d]),
        "slseq_inequalities": ([x >= -0.02, x <= 0.02], [A, b, C, d]),
        "slseq_both": ([eq == 0, x >= -0.02, x <= 0.02], [A, b, C, d]),
    }
    captured: list[Captured] = []
    with tempfile.TemporaryDirectory() as folder:
        for name, (constraints, parameters) in cases.items():
            with (
                capture(captured, lambda: f"slseq.py ({N}, {n}, {m})", False, True),
                contextlib.suppress(_Stop),
            ):
                tc.optimize(
                    objective=J, variables=[x], constraints=constraints,
                    parameters=parameters, outputs={"J": J, "x": x},
                    options=tc.OptimizeOptions(verbose_level=0), backend="python",
                    classname=name, folder=folder,
                )  # fmt: skip
    return captured


def capture_examples() -> list[Captured]:
    """The computations of the examples, run on ``python-scipy`` instead of ``c``.

    Returns:
        list[Captured]: the computations.
    """
    captured: list[Captured] = []
    for name in EXAMPLES:
        print(f"  running examples/{name}", flush=True)
        with (
            capture(captured, lambda name=name: f"examples/{name}", replace_c=True, stop=False),
            open(os.devnull, "w") as silent,
            contextlib.redirect_stdout(silent),
        ):
            arguments = sys.argv
            sys.argv = [str(ROOT / "examples" / name)]  # the examples' own defaults
            try:
                runpy.run_path(str(ROOT / "examples" / name), run_name="__main__")
            except (Exception, SystemExit) as error:  # noqa: BLE001 (keep what was captured)
                print(f"    stopped: {type(error).__name__}: {error}", file=sys.stderr)
            finally:
                sys.argv = arguments
    return captured + slseq_reduced()


def capture_solver_tests() -> list[Captured]:
    """The computations of the solver tests, from their ``python-scipy`` variants (and the
    tests without a backend).

    Returns:
        list[Captured]: the computations.
    """
    import pytest

    captured: list[Captured] = []
    current = {"test": ""}

    class Plugin:
        def pytest_collection_modifyitems(self, items):
            def keep(item) -> bool:
                callspec = getattr(item, "callspec", None)
                backend = callspec.params.get("backend") if callspec else None
                return backend in (None, "python-scipy")

            items[:] = [item for item in items if keep(item)]

        def pytest_runtest_setup(self, item):
            current["test"] = item.nodeid

    with capture(captured, lambda: current["test"], replace_c=True, stop=False):
        pytest.main([*SOLVER_TESTS, "-q", "-p", "no:cacheprovider", "-x"], plugins=[Plugin()])
    return captured


def unique(captured: list[Captured]) -> list[Captured]:
    """The computations, each once (compared by their graphs' nodes).

    Args:
        captured (list[Captured]): the computations.

    Returns:
        list[Captured]: the first of each.
    """
    seen: set[int] = set()
    result = []
    for each in captured:
        graph = each.code.graph()
        fingerprint = hash(tuple(ExpressionKey(node) for node in graph.nodes))
        if fingerprint not in seen:
            seen.add(fingerprint)
            result.append(each)
    return result


# ---------------------------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------------------------


def _difference(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(y - x for x, y in zip(a, b))


def _merge(items: list[Block]) -> list[Block]:
    """One pass of the greedy split: runs of consecutive blocks with the same counts and steps
    whose starts advance by a constant step become blocks with one more coordinate."""
    result = []
    i = 0
    while i < len(items):
        first = items[i]
        j = i + 1
        if j < len(items) and items[j].counts == first.counts and items[j].steps == first.steps:
            step = _difference(first.start, items[j].start)
            j += 1
            while (
                j < len(items)
                and items[j].counts == first.counts
                and items[j].steps == first.steps
                and _difference(items[j - 1].start, items[j].start) == step
            ):
                j += 1
            result.append(
                Block(
                    np.concatenate([item.positions for item in items[i:j]]),
                    first.start,
                    first.steps + (step,),
                    first.counts + (j - i,),
                )
            )
        else:
            result.append(first)
        i = j
    return result


def _directions(subscripts: np.ndarray) -> list[tuple[int, ...]]:
    """The steps along which runs are looked for: the unit step of each axis, the two most
    frequent longer steps along each axis (strides), and the diagonals and anti-diagonals of each
    pair of axes.

    Args:
        subscripts (np.ndarray): subscripts of the nonzeros; shape: (ndim, nnz).

    Returns:
        list[tuple[int, ...]]: the steps, the preferred ones first (the last axis, contiguous in
        memory, first).
    """
    ndim = subscripts.shape[0]
    directions = []
    for axis in reversed(range(ndim)):
        unit = [0] * ndim
        unit[axis] = 1
        directions.append(tuple(unit))
    for axis in reversed(range(ndim)):
        others = [a for a in range(ndim) if a != axis]
        order = np.lexsort([subscripts[axis]] + [subscripts[a] for a in others])
        line = subscripts[others][:, order]
        same_line = np.all(line[:, 1:] == line[:, :-1], axis=0)
        gaps = np.diff(subscripts[axis][order])[same_line]
        values, counts = np.unique(gaps[gaps > 1], return_counts=True)
        for gap in values[np.argsort(-counts)][:2]:
            step = [0] * ndim
            step[axis] = int(gap)
            directions.append(tuple(step))
    for a in range(ndim):
        for b in range(a + 1, ndim):
            for sign in (1, -1):
                step = [0] * ndim
                step[a] = 1
                step[b] = sign
                directions.append(tuple(step))
    return directions


def _line_runs(
    subscripts: np.ndarray, groups: np.ndarray, step: tuple[int, ...]
) -> list[np.ndarray]:
    """The maximal runs of nonzeros along a step (``p, p + step, p + 2 step, ...``, all nonzeros
    of the same group), of at least 2 entries.

    Args:
        subscripts (np.ndarray): subscripts of the nonzeros; shape: (ndim, nnz).
        groups (np.ndarray): group of each nonzero (its signature); shape: (nnz,).
        step (tuple[int, ...]): the step.

    Returns:
        list[np.ndarray]: the positions of each run, in order along the step.
    """
    axis = next(a for a, v in enumerate(step) if v)
    t = subscripts[axis] // step[axis]  # coordinate along the step; shape: (nnz,)
    line = subscripts - np.outer(step, t)  # the same for the entries of one line
    order = np.lexsort([t, *line[::-1], groups])
    sorted_line = line[:, order]
    same = np.all(sorted_line[:, 1:] == sorted_line[:, :-1], axis=0) & (
        groups[order][1:] == groups[order][:-1]
    )
    follows = same & (np.diff(t[order]) == 1)  # entry i + 1 continues the run of entry i
    runs = np.split(order, np.flatnonzero(~follows) + 1)
    return [run for run in runs if len(run) >= 2]


def _first_pass(subscripts: np.ndarray, groups: np.ndarray) -> list[Block]:
    """Runs of nonzeros along the steps of :func:`_directions`, the longest first; a run that
    meets nonzeros already taken is cut into its free pieces, which go back to the queue. The
    nonzeros left are single entries.

    Args:
        subscripts (np.ndarray): subscripts of the nonzeros; shape: (ndim, nnz).
        groups (np.ndarray): group of each nonzero (its signature); shape: (nnz,).

    Returns:
        list[Block]: the runs and the single entries.
    """
    nnz = subscripts.shape[1]
    queue: list[tuple[int, int, int, tuple[int, ...], np.ndarray]] = []
    for rank, step in enumerate(_directions(subscripts)):
        for run in _line_runs(subscripts, groups, step):
            queue.append((-len(run), rank, int(run[0]), step, run))
    heapq.heapify(queue)
    taken = np.zeros(nnz, dtype=bool)
    blocks = []
    while queue:
        _, rank, _, step, run = heapq.heappop(queue)
        free = ~taken[run]
        if free.all():
            taken[run] = True
            start = tuple(int(v) for v in subscripts[:, run[0]])
            blocks.append(Block(run, start, (step,), (len(run),)))
            continue
        # the free pieces, consecutive along the step
        edges = np.flatnonzero(np.diff(np.concatenate([[0], free.astype(np.int8), [0]])))
        for lo, hi in zip(edges[0::2], edges[1::2]):
            if hi - lo >= 2:
                piece = run[lo:hi]
                heapq.heappush(queue, (-len(piece), rank, int(piece[0]), step, piece))
    for p in np.flatnonzero(~taken):
        blocks.append(Block(np.array([p]), tuple(int(v) for v in subscripts[:, p])))
    return blocks


def split(sparsity: Sparsity, signature: list[Any] | None = None) -> list[Block]:
    """The greedy split of a node's nonzeros into affine blocks: runs along the best steps
    (:func:`_first_pass`), then repeated passes of :func:`_merge` on the blocks of equal
    signature, steps and counts, sorted by their starts.

    Args:
        sparsity (Sparsity): the node's nonzeros.
        signature (list[Any] | None): what each nonzero computes (:func:`signatures`), for
            instruction blocks: a block then holds nonzeros of one signature. ``None`` for the
            pattern alone.

    Returns:
        list[Block]: the blocks.
    """
    if not sparsity.nnz:
        return []
    if not sparsity.shape:
        return [Block(np.arange(sparsity.nnz), ())]
    subscripts = sparsity.subscripts()
    if signature is None:
        groups = np.zeros(sparsity.nnz, dtype=np.int64)
    else:
        ids: dict[Any, int] = {}
        groups = np.array([ids.setdefault(sig, len(ids)) for sig in signature], dtype=np.int64)
    items = _first_pass(subscripts, groups)
    while True:
        by_shape: dict[Any, list[Block]] = defaultdict(list)
        for item in items:
            by_shape[(int(groups[item.positions[0]]), item.steps, item.counts)].append(item)
        merged = []
        for group in by_shape.values():
            group.sort(key=lambda item: item.start)
            merged += _merge(group)
        if len(merged) == len(items):
            return merged
        items = merged


def block_class(block: Block) -> str:
    """The class of a block (see the module's docstring).

    Args:
        block (Block): the block.

    Returns:
        str: one of ``CLASSES``.
    """
    if not block.steps:
        return "single"
    kinds = []
    for step in block.steps:
        moved = [abs(v) for v in step if v != 0]
        if len(moved) >= 2:
            kinds.append("diagonal")
        elif moved[0] == 1:
            kinds.append("axis")
        else:
            kinds.append("stride")
    if "diagonal" not in kinds:
        return "dense" if all(k == "axis" for k in kinds) else "strided"
    if len(kinds) == 1:
        return "diagonal"
    if len(kinds) == 2 and all(abs(v) <= 1 for step in block.steps for v in step):
        return "band"
    return "repeated"


# ---------------------------------------------------------------------------------------------
# Census
# ---------------------------------------------------------------------------------------------


def scalarize_with_owners(code: Computation) -> tuple[Scalarization, np.ndarray]:
    """``scalarize``, recording the node that creates each instruction.

    Args:
        code (Computation): the computation.

    Returns:
        tuple[Scalarization, np.ndarray]: the scalarization and the node of each instruction;
        shape: (instructions,).
    """
    graph = code.graph()
    result = Scalarization(graph)
    ranges = []
    for k, node in enumerate(graph.nodes):
        operands = [result.sparsities[i] for i in graph.operands[k]]
        start = len(result.table)
        result.sparsities.append(_scalarize_node(node, operands, result.table))
        ranges.append((start, len(result.table)))
    owner = np.empty(len(result.table), dtype=np.int64)  # shape: (instructions,)
    for k, (start, end) in enumerate(ranges):
        owner[start:end] = k
    return result, owner


def _locations(result: Scalarization, owner: np.ndarray) -> np.ndarray:
    """Linear index of each instruction among the nonzeros of the node that creates it, -1 for
    internal instructions; shape: (instructions,)."""
    location = np.full(len(owner), -1, dtype=np.int64)  # shape: (instructions,)
    for k, sparsity in enumerate(result.sparsities):
        mine = owner[sparsity.instructions] == k
        ids, first = np.unique(sparsity.instructions[mine], return_index=True)
        location[ids] = sparsity.indices[mine][first]
    return location


def _affine(values: np.ndarray, counts: tuple[int, ...]) -> bool:
    """Whether values listed in box order (first coordinate fastest) are affine in the box's
    coordinates.

    Args:
        values (np.ndarray): one value per entry of the box; shape: (prod(counts),).
        counts (tuple[int, ...]): the box's counts, innermost first.

    Returns:
        bool: whether ``values[k] == values[0] + sum_i k_i (values[e_i] - values[0])``.
    """
    box = values.reshape(counts[::-1])  # outermost axis first
    predicted = np.full(box.shape, box.flat[0], dtype=np.int64)
    for axis in range(box.ndim):
        unit = [0] * box.ndim
        unit[axis] = 1
        slope = box[tuple(unit)] - box.flat[0]
        shape = [1] * box.ndim
        shape[axis] = box.shape[axis]
        predicted = predicted + slope * np.arange(box.shape[axis]).reshape(shape)
    return bool(np.array_equal(predicted, box))


# instructions whose operands may be listed in any order, and those made of pairs
_SYMMETRIC = frozenset({"plus_sqr", "min", "max", "min0", "max0", "max_abs", "all", "any"})
_DOT_HEADS = {"plus_minus_dot": 1, "minus_dot": 0, "plus_minus_dot_div": 2, "minus_dot_div": 1}


def canonical(
    k: int, result: Scalarization, owner: np.ndarray, location: np.ndarray, texts: dict[int, str]
) -> tuple[str, tuple[int, ...]]:
    """The parameters (as text) and the operands of an instruction, with the operands of
    commutative instructions ordered by the node that creates them and their place in it, as a
    block rule would list them (the table orders them by id, ``scalarize._normalize``).

    Args:
        k (int): the instruction.
        result (Scalarization): the scalarization.
        owner (np.ndarray): the node that creates each instruction.
        location (np.ndarray): the linear index of each instruction in that node.
        texts (dict[int, str]): cache of the text of the parameters, by object id.

    Returns:
        tuple[str, tuple[int, ...]]: the parameters and the operands.
    """
    table = result.table
    type_ = table.types[k]
    parameters = table.parameters[k]
    operands = table.operands[k]

    def key(i: int) -> tuple[int, int]:
        return int(owner[i]), int(location[i])

    if type_ == "set":  # a copy: the variable's name, not the index
        return repr(parameters[0]), ()
    if type_ == "sum":
        pairs = sorted(zip(operands, parameters), key=lambda pair: key(pair[0]))
        return repr(tuple(sign for _, sign in pairs)), tuple(i for i, _ in pairs)
    if type_ == "sumprod":
        factors, terms = parameters
        products = [
            sorted(operands[t * factors : (t + 1) * factors], key=key) for t in range(terms)
        ]
        products.sort(key=lambda product: [key(i) for i in product])
        return repr(parameters), tuple(i for product in products for i in product)
    if type_ in _SYMMETRIC:
        ordered = tuple(sorted(operands, key=key))
    elif type_ == "largest_step":
        pairs = sorted(zip(operands[0::2], operands[1::2]), key=lambda pair: key(pair[0]))
        ordered = tuple(i for pair in pairs for i in pair)
    elif type_ in _DOT_HEADS:
        head = _DOT_HEADS[type_]
        rest = operands[head:]
        pairs = sorted(
            (sorted(pair, key=key) for pair in zip(rest[0::2], rest[1::2])),
            key=lambda pair: [key(i) for i in pair],
        )
        ordered = operands[:head] + tuple(i for pair in pairs for i in pair)
    else:
        ordered = operands
    identity = id(parameters)
    if identity not in texts:
        texts[identity] = repr(parameters)
    return texts[identity], ordered


def loop_failure(
    block: Block,
    instructions: np.ndarray,
    node_index: int,
    result: Scalarization,
    owner: np.ndarray,
    location: np.ndarray,
    texts: dict[int, str],
) -> str | None:
    """Why the instructions of a block cannot form a loop, ``None`` when they can.

    Operands are compared position by position, after :func:`canonical`; an operand position
    passes when it is the same instruction for the whole block, or an entry of one node at
    subscripts affine in the block's coordinates. For a reduction (a ``sumprod`` of many terms)
    this asks only that each term be affine in the block's coordinates, not in the term's index.

    Args:
        block (Block): the block.
        instructions (np.ndarray): the instructions of the block, in box order.
        node_index (int): the node.
        result (Scalarization): the scalarization.
        owner (np.ndarray): the node that creates each instruction.
        location (np.ndarray): the linear index of each instruction in that node.
        texts (dict[int, str]): cache of the text of the parameters, by object id.

    Returns:
        str | None: the reason.
    """
    table = result.table
    if np.any(owner[instructions] != node_index):
        return "aliases operands"
    first = int(instructions[0])
    first_parameters, first_operands = canonical(first, result, owner, location, texts)
    rows = [first_operands]
    for k in instructions[1:]:
        k = int(k)
        parameters, operands = canonical(k, result, owner, location, texts)
        if table.types[k] != table.types[first] or parameters != first_parameters:
            return "different types or parameters"
        if len(operands) != len(first_operands):
            return "different numbers of operands"
        rows.append(operands)
    operands = np.array(rows, dtype=np.int64)  # shape: (block entries, operands)
    counts = block.counts or (1,)
    for j in range(operands.shape[1]):
        column = operands[:, j]  # shape: (block entries,)
        if np.all(column == column[0]):
            continue
        sources = owner[column]
        if np.any(sources != sources[0]):
            return "operand from several nodes"
        if np.any(location[column] < 0):
            return "operand internal to a node"
        shape = result.sparsities[int(sources[0])].shape
        subscripts = np.unravel_index(location[column], shape) if shape else []
        if not all(_affine(np.asarray(s, dtype=np.int64), counts) for s in subscripts):
            return "operand not affine"
    return None


def signatures(
    k: int,
    sparsity: Sparsity,
    result: Scalarization,
    owner: np.ndarray,
    location: np.ndarray,
    source_block: np.ndarray,
    texts: dict[int, str],
) -> list[tuple]:
    """What each nonzero of a node computes, for the instruction blocks: ``("alias",)`` for an
    instruction of another node, ``("repeat",)`` for one already listed for this node (symmetry,
    de-duplication), else the type, the parameters and, for each operand (after
    :func:`canonical`), the node and the pattern block of that node it comes from (a rule on
    blocks joins blocks with blocks, so a block of the result never spans two blocks of an
    operand).

    Args:
        k (int): the node.
        sparsity (Sparsity): its nonzeros.
        result (Scalarization): the scalarization.
        owner (np.ndarray): the node that creates each instruction.
        location (np.ndarray): the linear index of each instruction in that node.
        source_block (np.ndarray): the pattern block of each instruction in that node, -1 for
            internal instructions.
        texts (dict[int, str]): cache of the text of the parameters, by object id.

    Returns:
        list[tuple]: one signature per nonzero.
    """
    seen: set[int] = set()
    output = []
    for instruction in sparsity.instructions.tolist():
        if owner[instruction] != k:
            output.append(("alias",))
        elif instruction in seen:
            output.append(("repeat",))
        else:
            seen.add(instruction)
            parameters, operands = canonical(instruction, result, owner, location, texts)
            sources = tuple(
                zip(owner[list(operands)].tolist(), source_block[list(operands)].tolist())
            )
            output.append((result.table.types[instruction], parameters, sources))
    return output


def refine(
    block: Block,
    subscripts: np.ndarray,
    instructions: np.ndarray,
    result: Scalarization,
    owner: np.ndarray,
    location: np.ndarray,
    texts: dict[int, str],
) -> list[Block] | None:
    """The pieces of a block whose operands are not affine: runs, in box order, along which the
    node's subscripts and the subscripts of every operand advance by constant steps, merged by
    :func:`_merge` on all of those subscripts (as a rule would split a block where it meets a
    boundary of an operand's blocks, a ``reshape`` among them). Every piece can form a loop.

    Args:
        block (Block): the block.
        subscripts (np.ndarray): subscripts of the node's nonzeros; shape: (ndim, nnz).
        instructions (np.ndarray): the instructions of the block, in box order.
        result (Scalarization): the scalarization.
        owner (np.ndarray): the node that creates each instruction.
        location (np.ndarray): the linear index of each instruction in that node.
        texts (dict[int, str]): cache of the text of the parameters, by object id.

    Returns:
        list[Block] | None: the pieces (their steps and starts on the node's subscripts), or
        ``None`` when an operand is internal to a node.
    """
    rows = np.array(
        [canonical(int(k), result, owner, location, texts)[1] for k in instructions],
        dtype=np.int64,
    )  # shape: (block entries, operands)
    ndim = subscripts.shape[0]
    features = [subscripts[:, block.positions]]
    for j in range(rows.shape[1]):
        column = rows[:, j]
        if np.all(column == column[0]):
            continue
        if np.any(location[column] < 0):
            return None
        shape = result.sparsities[int(owner[column[0]])].shape
        if shape:
            features.append(np.array(np.unravel_index(location[column], shape), dtype=np.int64))
    feature = np.concatenate(features, axis=0)  # shape: (ndim + operand axes, block entries)
    count = feature.shape[1]
    items = []
    i = 0
    while i < count:
        j = i
        if i + 1 < count:
            step = feature[:, i + 1] - feature[:, i]
            j = i + 1
            while j + 1 < count and np.array_equal(feature[:, j + 1] - feature[:, j], step):
                j += 1
            items.append(
                Block(
                    block.positions[i : j + 1],
                    tuple(feature[:, i].tolist()),
                    (tuple(step.tolist()),),
                    (j - i + 1,),
                )
            )
        else:
            items.append(Block(block.positions[i : i + 1], tuple(feature[:, i].tolist())))
        i = j + 1
    while True:
        by_shape: dict[Any, list[Block]] = defaultdict(list)
        for item in items:
            by_shape[(item.steps, item.counts)].append(item)
        merged = []
        for group in by_shape.values():
            group.sort(key=lambda item: item.start)
            merged += _merge(group)
        if len(merged) == len(items):
            break
        items = merged
    return [
        Block(b.positions, b.start[:ndim], tuple(step[:ndim] for step in b.steps), b.counts)
        for b in items
    ]


# ---------------------------------------------------------------------------------------------
# Sum of blocks
# ---------------------------------------------------------------------------------------------


class _NoTable:
    """Stands for an ``InstructionTable`` where only the patterns matter."""

    def add(self, *args: Any, **kwargs: Any) -> int:
        return 0


def _pattern(shape: tuple[int, ...], indices: np.ndarray) -> Sparsity:
    """A pattern as a ``Sparsity`` with dummy instructions.

    Args:
        shape (tuple[int, ...]): shape of the tensor.
        indices (np.ndarray): sorted row-major linear indices; shape: (n,).

    Returns:
        Sparsity: the pattern.
    """
    return Sparsity(shape, indices, np.zeros(len(indices), dtype=np.int64))


def _affine_pieces(shape: tuple[int, ...], indices: np.ndarray) -> list[np.ndarray]:
    """The affine blocks of a set of entries (:func:`split`).

    Args:
        shape (tuple[int, ...]): shape of the tensor.
        indices (np.ndarray): linear indices of the entries, distinct; shape: (n,).

    Returns:
        list[np.ndarray]: the sorted linear indices of each block.
    """
    pattern = _pattern(shape, np.sort(indices))
    return [np.sort(pattern.indices[block.positions]) for block in split(pattern)]


def _image(node: Any, args: list[Sparsity], terms: tuple[np.ndarray | None, ...]) -> np.ndarray:
    """The pattern of a linear node when each operand is replaced by one of its terms.

    Args:
        node (Any): the node (an ``Expression``).
        args (list[Sparsity]): the operands' patterns.
        terms (tuple[np.ndarray | None, ...]): one term per operand (its linear indices), or
            None to keep the operand's whole pattern.

    Returns:
        np.ndarray: linear indices of the image; shape: (n,).
    """
    operands = [x if term is None else _pattern(x.shape, term) for x, term in zip(args, terms)]
    return _scalarize_node(node, operands, _NoTable()).indices  # type: ignore[arg-type]


def _absorb(terms: list[np.ndarray]) -> tuple[list[np.ndarray], int]:
    """Merge equal terms and add each term into a larger one that contains it, when there are few
    enough terms to compare them in pairs.

    Args:
        terms (list[np.ndarray]): sorted linear indices of each term.

    Returns:
        tuple[list[np.ndarray], int]: the terms left, and how many were absorbed.
    """
    distinct = list({term.tobytes(): term for term in terms}.values())
    if len(distinct) > 512:
        return distinct, len(terms) - len(distinct)
    distinct.sort(key=len, reverse=True)
    kept: list[np.ndarray] = []
    for term in distinct:
        if not any(
            len(term) <= len(big)
            and big[0] <= term[0]
            and term[-1] <= big[-1]
            and np.isin(term, big, assume_unique=True).all()
            for big in kept
        ):
            kept.append(term)
    return kept, len(terms) - len(kept)


def _coalesce(shape: tuple[int, ...], terms: list[np.ndarray]) -> tuple[list[np.ndarray], int, int]:
    """Merge parallel terms: the terms with the same steps are replaced by the affine blocks of
    their union when these are fewer (the overlapping entries are then added).

    Args:
        shape (tuple[int, ...]): shape of the tensor.
        terms (list[np.ndarray]): sorted linear indices of each term.

    Returns:
        tuple[list[np.ndarray], int, int]: the terms, how many were merged away, and the
        overlapping entries added.
    """
    groups: dict[Any, list[np.ndarray]] = defaultdict(list)
    for term in terms:
        blocks = split(_pattern(shape, term))
        steps = blocks[0].steps if len(blocks) == 1 else ("several", len(groups))
        groups[steps].append(term)
    result: list[np.ndarray] = []
    merged = 0
    added = 0
    for group in groups.values():
        if len(group) > 1:
            union = np.unique(np.concatenate(group))
            pieces = _affine_pieces(shape, union)
            if len(pieces) < len(group):
                merged += len(group) - len(pieces)
                added += sum(len(term) for term in group) - len(union)
                result += pieces
                continue
        result += group
    return result, merged, added


def sum_terms(
    node: Any, args: list[Sparsity], operand_terms: list[list[np.ndarray]]
) -> tuple[list[np.ndarray], int] | None:
    """The node's pattern as a sum of affine terms, from the terms of its operands: ``plus``
    keeps all of them, ``tprod`` takes the product of each combination of one term per operand
    (it distributes over the sums), ``rdivide`` maps the numerator's terms, and the other linear
    nodes (``cat``, ``subsref``, reshapes, transposes) map each term. Each image is split into
    affine blocks, then equal terms merge and terms contained in another are added into it
    (:func:`_absorb`).

    Args:
        node (Any): the node (an ``Expression``).
        args (list[Sparsity]): the operands' patterns.
        operand_terms (list[list[np.ndarray]]): the terms of each operand.

    Returns:
        tuple[list[np.ndarray], int] | None: the terms and the number absorbed, or None when the
        node is not linear (its pattern is then split into disjoint blocks) or its list would pass
        ``SUM_CAP`` terms.
    """
    kind = node.kind
    n = len(args)
    if kind == "plus":
        images = [term for terms in operand_terms for term in terms]
    elif kind in LINEAR_UNARY_KINDS or kind == "cat":
        images = []
        for i, terms in enumerate(operand_terms):
            empty = [np.zeros(0, dtype=np.int64)] * n
            for term in terms:
                images.append(_image(node, args, tuple(empty[:i] + [term] + empty[i + 1 :])))
    elif kind == "rdivide":
        images = [_image(node, args, (term, None)) for term in operand_terms[0]]
    elif kind == "tprod":
        if math.prod(len(terms) for terms in operand_terms) > SUM_CAP:
            return None
        images = [_image(node, args, combo) for combo in itertools.product(*operand_terms)]
    else:
        return None
    pieces = [
        piece for image in images if len(image) for piece in _affine_pieces(node.shape, image)
    ]
    if len(pieces) > SUM_CAP:
        return None
    return _absorb(pieces)


def sum_census(
    result: Scalarization,
    pattern_blocks: list[list[Block]],
    sums: dict[str, SumTotals],
    policy: str,
) -> None:
    """Carry the sum-of-blocks representation through the graph and count it. Each node's terms
    are checked to cover exactly its nonzeros.

    Args:
        result (Scalarization): the scalarization.
        pattern_blocks (list[list[Block]]): the disjoint blocks of each node.
        sums (dict[str, SumTotals]): where the counts go, by node kind.
        policy (str): one of ``SUM_POLICIES``: ``lazy`` splits only the nonlinear nodes into
            disjoint blocks, ``coalesced`` also merges parallel terms (:func:`_coalesce`), and
            ``hybrid`` also splits a linear node into disjoint blocks when they are fewer than its
            terms (its overlap is then added there).
    """
    graph = result.graph
    all_terms: list[list[np.ndarray]] = []
    overlap: list[int] = []  # entries covered more than once, per node
    for k, (node, sparsity) in enumerate(zip(graph.nodes, result.sparsities)):
        args = [result.sparsities[i] for i in graph.operands[k]]
        operand_terms = [all_terms[i] for i in graph.operands[k]]
        totals = sums[node.kind]
        linear = node.kind in SUM_KINDS
        found = sum_terms(node, args, operand_terms) if linear else None
        # operands used in a nonlinear way (rdivide's denominator too) must be disjoint
        if not linear:
            used = list(graph.operands[k])
        elif node.kind == "rdivide":
            used = list(graph.operands[k][1:])
        else:
            used = []
        extra = sum(overlap[i] for i in used)
        totals.flattened += extra > 0
        totals.flattened_overlap += extra
        if found is None:
            terms = [np.sort(sparsity.indices[b.positions]) for b in pattern_blocks[k]]
            totals.capped += linear and sparsity.nnz > 0
        else:
            terms, absorbed = found
            totals.absorbed += absorbed
            if policy != "lazy":
                terms, merged, added = _coalesce(node.shape, terms)
                totals.coalesced += merged
                totals.coalesced_overlap += added
            if policy == "hybrid" and len(terms) > len(pattern_blocks[k]):
                totals.switched += 1
                totals.coalesced_overlap += sum(len(term) for term in terms) - sparsity.nnz
                terms = [np.sort(sparsity.indices[b.positions]) for b in pattern_blocks[k]]
        all_terms.append(terms)
        stored = sum(len(term) for term in terms)
        overlap.append(stored - sparsity.nnz)
        if terms and not np.array_equal(np.unique(np.concatenate(terms)), sparsity.indices):
            raise RuntimeError(f"internal error: the terms of a {node.kind} miss its nonzeros")
        if not sparsity.nnz:
            continue
        blocks = len(pattern_blocks[k])
        totals.nodes += 1
        totals.nonzeros += sparsity.nnz
        totals.blocks += blocks
        totals.terms += len(terms)
        totals.stored += stored
        totals.fewer += len(terms) < blocks
        totals.more += len(terms) > blocks


def census(each: Captured) -> Census:
    """The census of one computation.

    Args:
        each (Captured): the computation.

    Returns:
        Census: its census.
    """
    start_time = time.perf_counter()
    result, owner = scalarize_with_owners(each.code)
    location = _locations(result, owner)
    table = result.table
    operand_counts = np.array([len(ops) for ops in table.operands], dtype=np.int64)
    created = np.bincount(owner, minlength=len(result.graph.nodes))
    created_operands = np.bincount(owner, weights=operand_counts, minlength=len(created))
    output = Census(each.source, each.classname, each.variant)
    output.nodes = len(result.graph.nodes)
    output.instructions = len(table)
    output.operands = int(operand_counts.sum())
    texts: dict[int, str] = {}
    # the pattern blocks of every node, and the block of each instruction in its node
    pattern_blocks = [split(sparsity) for sparsity in result.sparsities]
    source_block = np.full(len(table), -1, dtype=np.int64)  # shape: (instructions,)
    for k, (sparsity, blocks) in enumerate(zip(result.sparsities, pattern_blocks)):
        block_of_position = np.empty(sparsity.nnz, dtype=np.int64)  # shape: (nnz,)
        for b, block in enumerate(blocks):
            block_of_position[block.positions] = b
        ids = np.flatnonzero((owner == k) & (location >= 0))
        source_block[ids] = block_of_position[np.searchsorted(sparsity.indices, location[ids])]
    for policy in SUM_POLICIES:
        sum_census(result, pattern_blocks, output.sums[policy], policy)
    for k, (node, sparsity) in enumerate(zip(result.graph.nodes, result.sparsities)):
        kind = node.kind
        totals = output.by_kind[kind]
        totals.nodes += 1
        totals.nonzeros += sparsity.nnz
        totals.instructions += int(created[k])
        totals.operands += int(created_operands[k])
        mine = owner[sparsity.instructions] == k
        totals.internal += int(created[k]) - len(np.unique(sparsity.instructions[mine]))
        blocks = pattern_blocks[k]
        totals.blocks += len(blocks)
        totals.blocks_8 += sum(b.size >= MIN_LOOP for b in blocks)
        classes_here: set[str] = set()
        for block in blocks:
            name = block_class(block)
            size = block.size
            instructions = sparsity.instructions[block.positions]
            by_class = output.by_class[name]
            by_class.blocks += 1
            by_class.blocks_8 += size >= MIN_LOOP
            by_class.nonzeros += size
            by_class.instructions += len(np.unique(instructions[owner[instructions] == k]))
            classes_here.add(name)
        # instruction blocks: runs of equal signatures, each split into affine blocks
        signature = signatures(k, sparsity, result, owner, location, source_block, texts)
        subscripts = sparsity.subscripts() if sparsity.shape else np.zeros((0, sparsity.nnz))
        instruction_blocks = split(sparsity, signature) if sparsity.nnz else []
        totals.instruction_blocks += len(instruction_blocks)
        listed = []
        for block in instruction_blocks:
            name = block_class(block)
            size = block.size
            instructions = sparsity.instructions[block.positions]
            kind_of_entries = signature[int(block.positions[0])][0]
            new = 0 if kind_of_entries in ("alias", "repeat") else size
            by_instruction_class = output.by_instruction_class[name]
            by_instruction_class.blocks += 1
            by_instruction_class.blocks_8 += size >= MIN_LOOP
            by_instruction_class.nonzeros += size
            by_instruction_class.instructions += new
            if kind_of_entries == "repeat":
                totals.repeats += size
            failure = None
            if size >= 2 and new:
                failure = loop_failure(block, instructions, k, result, owner, location, texts)
                if failure is None:
                    block_operands = int(operand_counts[instructions].sum())
                    totals.loop += new
                    by_instruction_class.loop += new
                    if size >= MIN_LOOP:
                        totals.loop_8 += new
                        by_instruction_class.loop_8 += new
                        totals.loop_operands_8 += block_operands
                        by_instruction_class.loop_operands_8 += block_operands
                elif failure == "operand not affine" and (
                    pieces := refine(
                        block, subscripts, instructions, result, owner, location, texts
                    )
                ):
                    for piece in pieces:
                        if piece.size >= MIN_LOOP:
                            totals.loop += piece.size
                            totals.loop_8 += piece.size
                            totals.refined += piece.size
                            totals.loop_operands_8 += int(
                                operand_counts[sparsity.instructions[piece.positions]].sum()
                            )
                        else:
                            output.failures[f"{kind}: pieces of fewer than 8"] += piece.size
                    totals.pieces += len(pieces)
                else:
                    output.failures[f"{kind}: {failure}"] += new
            if size >= MIN_LOOP:
                listed.append(
                    {
                        "class": name,
                        "computes": kind_of_entries,
                        "start": list(block.start),
                        "steps": [list(step) for step in block.steps],
                        "counts": list(block.counts),
                        "loop": None if not new else failure or "yes",
                    }
                )
        for name in classes_here:
            output.by_class[name].nodes += 1
        if sparsity.nnz:
            output.node_list.append(
                {
                    "kind": kind,
                    "shape": list(node.shape),
                    "nonzeros": sparsity.nnz,
                    "creates": int(created[k]),
                    "pattern_blocks": [
                        [block_class(b), list(b.start), [list(t) for t in b.steps], list(b.counts)]
                        for b in blocks
                        if b.size >= MIN_LOOP
                    ],
                    "pattern_single_entries": sum(b.size == 1 for b in blocks),
                    "instruction_blocks": len(instruction_blocks),
                    "large_instruction_blocks": listed,
                }
            )
    output.seconds = time.perf_counter() - start_time
    return output


# ---------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------


def _percent(part: float, whole: float) -> str:
    return f"{100 * part / whole:.0f}%" if whole else "-"


def summary_line(c: Census) -> str:
    """A row of the summary table: a computation's totals."""
    kinds = c.by_kind.values()
    nonzeros = sum(t.nonzeros for t in kinds)
    blocks = sum(t.blocks for t in kinds)
    single = c.by_class["single"].blocks if "single" in c.by_class else 0
    instruction_blocks = sum(t.instruction_blocks for t in kinds)
    instructions = sum(t.instructions for t in kinds)
    internal = sum(t.internal for t in kinds)
    loop_8 = sum(t.loop_8 for t in kinds)
    loop_operands_8 = sum(t.loop_operands_8 for t in kinds)
    others = [t for kind, t in c.by_kind.items() if kind not in FACTORIZATION_KINDS]
    other_loop_8 = sum(t.loop_8 for t in others)
    other_instructions = sum(t.instructions for t in others)
    refined = sum(t.refined for t in kinds)
    pieces = sum(t.pieces for t in kinds)
    return (
        f"| `{c.classname}` | {c.source} | {c.nodes} | {nonzeros} | {blocks} | {single} | "
        f"{instruction_blocks} | {instructions} | {_percent(internal, instructions)} | "
        f"{_percent(loop_8, instructions)} | {_percent(loop_operands_8, c.operands)} | "
        f"{_percent(other_loop_8, other_instructions)} | "
        f"{_percent(refined, instructions)} ({pieces}) |"
    )


SUMMARY_HEADER = (
    "| Computation | Source | Nodes | Nonzeros | Pattern blocks | Single entries | "
    "Instruction blocks | Instructions | Internal | In loops (instructions) | "
    "In loops (operands) | In loops, factorizations left out | Of which after splitting (pieces) |\n"
    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
)


SUM_HEADER = (
    "| Computation | Policy | Disjoint blocks | Terms | Linear nodes: blocks | "
    "Linear nodes: terms | Nodes with fewer / more terms | Stored / nonzeros | "
    "Overlap added at nonlinear nodes | Overlap added when merging | Capped |\n"
    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
)


def sum_line(c: Census, policy: str) -> str:
    """A row of the sum-of-blocks table: a computation's totals under one policy."""
    kinds = c.sums[policy].values()
    linear = [t for kind, t in c.sums[policy].items() if kind in SUM_KINDS]
    nonzeros = sum(t.nonzeros for t in kinds)
    stored = sum(t.stored for t in kinds)
    return (
        f"| `{c.classname}` | {policy} | {sum(t.blocks for t in kinds)} | "
        f"{sum(t.terms for t in kinds)} | {sum(t.blocks for t in linear)} | "
        f"{sum(t.terms for t in linear)} | "
        f"{sum(t.fewer for t in kinds)} / {sum(t.more for t in kinds)} | "
        f"{stored / nonzeros if nonzeros else 0:.3f} | "
        f"{sum(t.flattened_overlap for t in kinds)} | "
        f"{sum(t.coalesced_overlap for t in kinds)} | {sum(t.capped for t in kinds)} |"
    )


def print_report(censuses: list[Census]) -> None:
    """Print the summary tables, in Markdown."""
    print("\n" + SUMMARY_HEADER)
    for c in censuses:
        print(summary_line(c))
    print("\nSum of blocks\n\n" + SUM_HEADER)
    for c in censuses:
        for policy in SUM_POLICIES:
            print(sum_line(c, policy))
    for c in censuses:
        print(f"\n### `{c.classname}` ({c.source}, {c.seconds:.1f} s)\n")
        print(
            "| Kind | Nodes | Nonzeros | Pattern blocks | Of >= 8 | Instruction blocks | "
            "Instructions | Internal | Repeats | Operands | Loop (>= 2) | Loop (>= 8) | "
            "After splitting |"
        )
        print(
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for kind, t in sorted(c.by_kind.items(), key=lambda kv: -kv[1].instructions):
            print(
                f"| `{kind}` | {t.nodes} | {t.nonzeros} | {t.blocks} | {t.blocks_8} | "
                f"{t.instruction_blocks} | "
                f"{t.instructions} ({_percent(t.instructions, c.instructions)}) | {t.internal} | "
                f"{t.repeats} | {t.operands} ({_percent(t.operands, c.operands)}) | "
                f"{_percent(t.loop, t.instructions)} | {_percent(t.loop_8, t.instructions)} | "
                f"{_percent(t.refined, t.instructions)} |"
            )
        print(
            "\n| Class | Pattern blocks | Of >= 8 | Nonzeros | Instruction blocks | Of >= 8 | "
            "Instructions | Loop (>= 8) |"
        )
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for name in CLASSES:
            pattern = c.by_class.get(name, Totals())
            blocks = c.by_instruction_class.get(name, Totals())
            print(
                f"| {name} | {pattern.blocks} | {pattern.blocks_8} | {pattern.nonzeros} | "
                f"{blocks.blocks} | {blocks.blocks_8} | {blocks.instructions} | "
                f"{_percent(blocks.loop_8, blocks.instructions)} |"
            )
        print(
            "\n| Kind (sum of blocks) | Policy | Nodes | Nonzeros | Disjoint blocks | Terms | "
            "Stored | Fewer | More | Absorbed | Merged | Overlap added (nonlinear, merging) | "
            "Capped |"
        )
        print(
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: "
            "| ---: |"
        )
        for kind, lazy in sorted(c.sums["lazy"].items(), key=lambda kv: -kv[1].terms):
            if not (lazy.more or lazy.fewer or lazy.flattened_overlap):
                continue
            for policy in SUM_POLICIES:
                t = c.sums[policy][kind]
                print(
                    f"| `{kind}` | {policy} | {t.nodes} | {t.nonzeros} | {t.blocks} | {t.terms} | "
                    f"{t.stored} | {t.fewer} | {t.more} | {t.absorbed} | {t.coalesced} | "
                    f"{t.flattened_overlap}, {t.coalesced_overlap} | {t.capped} |"
                )
        if c.failures:
            print(
                "\nNot loops (instructions): "
                + ", ".join(f"{reason} {count}" for reason, count in c.failures.most_common())
            )


def to_json(c: Census) -> dict[str, Any]:
    """The census as plain data."""
    return {
        "source": c.source,
        "classname": c.classname,
        "variant": c.variant,
        "nodes": c.nodes,
        "instructions": c.instructions,
        "operands": c.operands,
        "seconds": c.seconds,
        "by_kind": {k: vars(t) for k, t in c.by_kind.items()},
        "by_class": {k: vars(t) for k, t in c.by_class.items()},
        "by_instruction_class": {k: vars(t) for k, t in c.by_instruction_class.items()},
        "failures": dict(c.failures),
        "sums": {
            policy: {k: vars(t) for k, t in by_kind.items()} for policy, by_kind in c.sums.items()
        },
        "nodes_list": c.node_list,
    }


def main(output: Path, quick: bool) -> None:
    """Capture the computations, take their census, print and save it.

    Args:
        output (Path): output folder.
        quick (bool): only the benchmarks, without ``l1l2_1000``.
    """
    output.mkdir(parents=True, exist_ok=True)
    print("capturing the benchmarks", flush=True)
    captured = capture_benchmarks(quick)
    if not quick:
        print("capturing the examples", flush=True)
        captured += capture_examples()
        print("capturing the solver tests", flush=True)
        captured += capture_solver_tests()
    captured = unique(captured)
    censuses = []
    for each in captured:
        print(f"census of {each.classname} ({each.source})", flush=True)
        try:
            censuses.append(census(each))
        except Exception as error:  # noqa: BLE001 (e.g. chol has no scalar instructions)
            print(f"  skipped: {type(error).__name__}: {error}", flush=True)
    print_report(censuses)
    path = output / "census_patterns.json"
    path.write_text(json.dumps([to_json(c) for c in censuses], indent=1))
    print(f"\nwritten to {path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--quick" in sys.argv[2:])
