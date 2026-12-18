"""Backend-independent code generation: declarations and dependency groups (``csparse.py``),
sparsity and scalar instructions (``scalarize.py``, ``factorizations.py``), their reference
interpreter (``interpreter.py``) and their dependency groups (``scalar_groups.py``)."""

from .csparse import CSparse, Graph
from .interpreter import run_instructions
from .scalar_groups import ScalarGroups, scalar_groups
from .scalarize import InstructionTable, Scalarization, Sparsity, scalarize

__all__ = [
    "CSparse",
    "Graph",
    "InstructionTable",
    "ScalarGroups",
    "Scalarization",
    "Sparsity",
    "run_instructions",
    "scalar_groups",
    "scalarize",
]
