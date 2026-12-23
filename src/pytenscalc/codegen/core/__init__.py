"""Backend-independent code generation: declarations and dependency groups (``computation.py``),
alternative forms of the expressions (``egraph.py``, ``rewrites.py``),
sparsity and scalar instructions (``scalarization.py``, ``factorizations.py``), their reference
interpreter (``interpreter.py``) and their dependency groups (``scalar_grouping.py``)."""

from .computation import Computation, Graph
from .interpreter import run_instructions
from .scalar_grouping import ScalarGroups, scalar_groups
from .scalarization import InstructionTable, Scalarization, Sparsity, scalarize

__all__ = [
    "Computation",
    "Graph",
    "InstructionTable",
    "ScalarGroups",
    "Scalarization",
    "Sparsity",
    "run_instructions",
    "scalar_groups",
    "scalarize",
]
