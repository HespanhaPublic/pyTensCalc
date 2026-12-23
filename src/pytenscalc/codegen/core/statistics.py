"""Statistics of generated code: what the code generation did, as plain data (numbers, strings,
lists and dictionaries, so that they go into JSON files).

:meth:`Computation.graph <pytenscalc.codegen.core.computation.Computation.graph>` records the statistics of
the graph (:func:`graph_statistics`) in ``Computation.statistics``; the C backend adds those of its
instructions, sparsity patterns, block program, files and build (:func:`scalar_statistics`,
:func:`sparsity_statistics`, :func:`block_statistics`, :func:`file_statistics`). Solvers keep
them in their class attribute ``code_statistics``, computations compiled by
:func:`~pytenscalc.codegen.backends.c.c_backend.compile_c` and
:func:`~pytenscalc.codegen.backends.python.python_backend.compile_python` in theirs.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .block_instructions import BlockProgram
    from .computation import Graph
    from .scalarization import InstructionTable, Sparsity


def _summary(values: list[int]) -> dict[str, Any]:
    """Count, total, smallest, mean and largest of a list of numbers.

    Args:
        values (list[int]): the numbers.

    Returns:
        dict[str, Any]: ``count``, ``total``, ``min``, ``mean`` and ``max`` (the last three
        ``None`` for no numbers).
    """
    if not values:
        return {"count": 0, "total": 0, "min": None, "mean": None, "max": None}
    return {
        "count": len(values),
        "total": int(sum(values)),
        "min": int(min(values)),
        "mean": float(sum(values) / len(values)),
        "max": int(max(values)),
    }


def graph_statistics(
    graph: Graph, rewrite_report: dict[str, Any], seconds: float
) -> dict[str, Any]:
    """Statistics of the graph of a computation.

    Args:
        graph (Graph): the graph.
        rewrite_report (dict[str, Any]): what the rules of the e-graph did
            (:func:`~pytenscalc.codegen.core.rewrites.rewrite`'s ``report``; empty without rules).
        seconds (float): time to build the graph, the rules included.

    Returns:
        dict[str, Any]: ``nodes`` (their number), ``nodes_by_kind`` (by operation), ``entries``
        (the entries of all the nodes' values, zeros included), ``groups`` (the dependency
        groups: ``count``, and their numbers of nodes as :func:`_summary`), ``outputs`` (the
        number of groups each get and copy needs), ``rewrites`` (``rewrite_report``) and
        ``seconds``.
    """
    kinds = Counter(node.kind for node in graph.nodes)
    return {
        "nodes": len(graph.nodes),
        "nodes_by_kind": dict(sorted(kinds.items())),
        "entries": int(sum(math.prod(node.shape) for node in graph.nodes)),
        "groups": _summary([len(group) for group in graph.groups]),
        "outputs": {name: len(groups) for name, groups in graph.output_groups.items()},
        "rewrites": dict(rewrite_report),
        "seconds": seconds,
    }


def sparsity_statistics(sparsities: list[Sparsity]) -> dict[str, Any]:
    """Statistics of the sparsity patterns of the nodes of a computation.

    Args:
        sparsities (list[Sparsity]): the sparsity of each node.

    Returns:
        dict[str, Any]: the numbers of nodes whose value is ``zero`` (no structural nonzero),
        ``dense`` (all entries nonzero), ``diagonal`` (a square matrix, nonzero on its diagonal
        only) and ``sparse`` (the others); ``patterns`` (the number of distinct patterns, shape
        included), ``nonzeros`` and ``entries`` (of all the nodes).
    """
    kinds: Counter[str] = Counter()
    patterns: set[bytes] = set()
    nonzeros = entries = 0
    for sparsity in sparsities:
        size = math.prod(sparsity.shape)
        count = len(sparsity.indices)
        nonzeros += count
        entries += size
        shape = sparsity.shape
        if count == 0:
            kinds["zero"] += 1
        elif count == size:
            kinds["dense"] += 1
        elif (
            len(shape) == 2
            and shape[0] == shape[1]
            and count <= shape[0]
            and all(int(i) % (shape[0] + 1) == 0 for i in sparsity.indices)
        ):
            kinds["diagonal"] += 1
        else:
            kinds["sparse"] += 1
        digest = hashlib.sha256(repr(shape).encode() + sparsity.indices.tobytes()).digest()
        patterns.add(digest)
    return {
        **{kind: kinds[kind] for kind in ("zero", "dense", "diagonal", "sparse")},
        "patterns": len(patterns),
        "nonzeros": nonzeros,
        "entries": entries,
    }


def scalar_statistics(table: InstructionTable, groups: list[list[int]]) -> dict[str, Any]:
    """Statistics of the scalar instructions of a computation.

    Args:
        table (InstructionTable): the instructions.
        groups (list[list[int]]): the instructions of each dependency group.

    Returns:
        dict[str, Any]: ``instructions`` (their number), ``by_type`` (by instruction type),
        ``operands`` (read by the instructions of the groups) and ``groups`` (their numbers of
        instructions as :func:`_summary`).
    """
    kinds = Counter(table.types)
    return {
        "instructions": len(table),
        "by_type": dict(sorted(kinds.items())),
        "operands": sum(len(table.operands[k]) for group in groups for k in group),
        "groups": _summary([len(group) for group in groups]),
    }


def block_statistics(program: BlockProgram, groups: list[list[int]]) -> dict[str, Any]:
    """Statistics of the block instructions of a computation.

    Args:
        program (BlockProgram): the block instructions.
        groups (list[list[int]]): the block instructions of each dependency group.

    Returns:
        dict[str, Any]: ``instructions`` (their number) and ``by_type`` (by type), ``storages``
        (their number and the doubles they hold), ``scalar_nodes`` (nodes computed by scalar
        instructions, by ``"kind: reason"``), the counts of the program's savings
        (``shared_blocks``, ``mirrored_blocks``, ...) and ``groups`` (their numbers of block
        instructions as :func:`_summary`).
    """
    kinds = Counter(instruction.type for instruction in program.instructions)
    return {
        "instructions": len(program.instructions),
        "by_type": dict(sorted(kinds.items())),
        "storages": {
            "count": len(program.storages),
            "doubles": int(sum(storage.size for storage in program.storages)),
        },
        "scalar_nodes": dict(sorted(program.reasons.items())),
        **{
            name: getattr(program, name)
            for name in (
                "shared_blocks",
                "mirrored_blocks",
                "triangular_blocks",
                "equal_nodes",
                "transposed_nodes",
                "uniform_blocks",
                "in_place_copies",
                "dead_fills",
            )
        },
        "groups": _summary([len(group) for group in groups]),
    }


def file_statistics(paths: list[Path]) -> dict[str, Any]:
    """Sizes of files: bytes, and lines of the text files.

    Args:
        paths (list[Path]): the files (those that do not exist are left out).

    Returns:
        dict[str, Any]: for each file name, ``bytes``, and ``lines`` for the files with suffix
        ``.py``, ``.c`` or ``.h``.
    """
    files: dict[str, Any] = {}
    for path in paths:
        if not path.exists():
            continue
        entry: dict[str, Any] = {"bytes": path.stat().st_size}
        if path.suffix in (".py", ".c", ".h"):
            entry["lines"] = path.read_text().count("\n")
        files[path.name] = entry
    return files
